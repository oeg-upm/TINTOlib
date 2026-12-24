"""DI-FT-RELOCATE-FIX-01: relevance relocation of DeepInsight / Fotomics (DIFT-C01..C18, G01, G02).

Contract under test:
- ``RelevanceAssigner`` minimizes ``w_i * (|dr| + |dc|)`` over injective moves of the
  displaced features; one winner per occupied pixel (highest relevance, ties to the
  lowest index) and singletons never move. Since RELOCATE-TIE the encoder route binds a
  canonical feature order, so there any one feature of maximal relevance may keep the pixel;
  the lowest-index rule still applies to direct, unbound assigner calls and to the base tree.
- Active relocation with more features than pixels raises ``ValueError``
  (``CAPACITY_EXCEEDED``) before any solver.
- Saved states are never recomputed.

All data is artificial. The oracles below (winners, true cost, exhaustive minimum,
raster scatter) do not call the functions under test.

Two ways to run it:

- Ordinary discovery: C01-C06 and C10-C12 run; they need neither fixtures, the base tree
  nor the greedy backend. C07-C09, C13-C18, G01 and G02 are skipped with their reason, and
  no DIFT01_* path is read or written.
- Isolated campaign (``DIFT01_STRICT_CAMPAIGN=1``, set by the pinned driver): the 20 cases
  run, none can skip, and a missing input or backend is an error. The variable selects a
  mode; it is not an authorization.

Environment of the campaign (set by the pinned driver):
  DIFT01_FIXTURES_DIR  CSV fixtures (C07-C09, C13-C18, G02)
  DIFT01_BASE_REPO     staged base tree b1bb4f56 (C09, C14, C15, C16)
  DIFT01_EVIDENCE_OUT  per-case evidence JSON (required)
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from PIL import Image

import TINTOlib.utils.assigner as assigner_module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_support import without_size_notices  # noqa: E402
from TINTOlib.abstractImageMethod import AbstractImageMethod
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.fotomics import Fotomics
from TINTOlib.mappingMethod import MappingMethod

PNG_RANGE = (-4.0, 4.0)
# Set only by base_worker: the base tree takes the earlier two PNG arguments.
_BASE_PNG_API = False
DI_WEIGHTS = [2.0, 1.5, 1.25, 1.0, 2.0, 1.5, 1.25, 1.0, 2.0, 2.0]
_W34, _W45, _W80 = math.sqrt(34) + 1, math.sqrt(45) + 1, math.sqrt(80) + 1
FT_WEIGHTS = [_W34, _W45, _W80, _W80, 1.0, _W80, _W80, _W45, _W34]
DI_MINIMUM_COST = 9.5
FT_MINIMUM_COST = 2 * _W45 + 4 * _W34
C16_FIXTURE_SHA256 = {
    "synth_di_ft_10f_train.csv": "10d1d6f08cd5a655ebf1368d67d8ac6dc47e6229128528e1cffe0cd18c62f11f",
    "synth_di_ft_10f_probe.csv": "5de4f8cb56e92c4edcc7106d666d0bcae40a8d0e7eeace6ab50ec4b3aaeb3a2e",
    "synth_mapping_train_6x6.csv": "def0a4d1660f252dcd47dc004d71ee39ae6388edfbbe3c6f319dea4c14d33473",
    "synth_mapping_probe_4x6.csv": "5de66b5f3a5654b7917aef1138d3c38e1671b11ef9cde7fb515f2e94f9dac08e",
}
COUNTER_KEYS = (
    "relevance_created", "relevance_assign", "lsa_relevance", "lsa_initial", "patched_solver",
    "bisecting_kmeans", "asg_optimize", "optional_import_attempts", "fit_ok", "fit_error",
    "fit_transform_ok", "fit_transform_error", "transform_ok", "transform_error", "save", "load",
    "images_saved", "base_subprocesses", "comparisons",
)
# images_saved counts calls to _save_image (one per observation); with format="both" each
# call writes one PNG and one NPY, and each transform adds its CSV files.

STRICT_CAMPAIGN = os.environ.get("DIFT01_STRICT_CAMPAIGN") == "1"
_campaign_only = unittest.skipUnless(
    STRICT_CAMPAIGN, "isolated DI-FT-RELOCATE-FIX-01 campaign only: needs pinned fixtures and the base tree")
_optional_greedy = unittest.skipUnless(
    STRICT_CAMPAIGN, "optional greedy backend: runs only in the isolated DI-FT-RELOCATE-FIX-01 campaign")
C16_SAMPLES = 4
C16_NPY_FILE_BYTES = ("fotomics_avg",)  # COORD-T12 also compares NPY file bytes; RELOC-R02 does not


# ----------------------------------------------------------------------------------------
# Call counting
# ----------------------------------------------------------------------------------------
class _Probe:
    """Count the calls that matter, by wrapping product entry points without changing them."""

    def __init__(self):
        self.c = dict.fromkeys(COUNTER_KEYS, 0)
        self.asg_calls = []  # Kept for non-greedy historical receipt shape.
        self.native_calls = []
        self._inside_relevance = 0
        self._patchers = []

    def _patch(self, owner, name, value):
        patcher = patch.object(owner, name, value)
        patcher.start()
        self._patchers.append(patcher)

    def _outcome(self, owner, name, key):
        original = getattr(owner, name)

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            try:
                result = original(*args, **kwargs)
            except BaseException:
                self.c[f"{key}_error"] += 1
                raise
            self.c[f"{key}_ok"] += 1
            return result

        self._patch(owner, name, wrapper)

    def _count(self, owner, name, key):
        original = getattr(owner, name)

        def wrapper(*args, **kwargs):  # no functools.wraps: the target may be a class
            self.c[key] += 1
            return original(*args, **kwargs)

        self._patch(owner, name, wrapper)

    def find_spec(self, name, path=None, target=None):
        if name in ("asymmetric_greedy_search", "numba"):
            self.c["optional_import_attempts"] += 1
        return None

    def __enter__(self):
        probe = self
        relevance_assign = assigner_module.RelevanceAssigner.assign
        lsa = assigner_module.linear_sum_assignment
        factory = assigner_module.AssignerFactory.get_assigner

        def counted_relevance(instance, features_data, dim):
            probe.c["relevance_assign"] += 1
            probe._inside_relevance += 1
            try:
                return relevance_assign(instance, features_data, dim)
            finally:
                probe._inside_relevance -= 1

        def counted_lsa(*args, **kwargs):
            probe.c["lsa_relevance" if probe._inside_relevance else "lsa_initial"] += 1
            return lsa(*args, **kwargs)

        def counted_factory(name, *args, **kwargs):
            if name == "relevance_assigner":
                probe.c["relevance_created"] += 1
            return factory(name, *args, **kwargs)

        self._patch(assigner_module.RelevanceAssigner, "assign", counted_relevance)
        self._patch(assigner_module, "linear_sum_assignment", counted_lsa)
        self._patch(assigner_module.AssignerFactory, "get_assigner", staticmethod(counted_factory))
        self._count(assigner_module, "BisectingKMeans", "bisecting_kmeans")
        self._outcome(AbstractImageMethod, "fit", "fit")
        self._outcome(AbstractImageMethod, "fit_transform", "fit_transform")
        self._outcome(AbstractImageMethod, "transform", "transform")
        self._count(AbstractImageMethod, "saveHyperparameters", "save")
        self._count(MappingMethod, "loadHyperparameters", "load")
        self._count(AbstractImageMethod, "_save_image", "images_saved")
        native = getattr(assigner_module, "_greedy_minimize", None)
        if native is not None:
            def counted_native(cost, **kwargs):
                probe.native_calls.append({"shape": list(cost.shape), "kwargs": dict(kwargs)})
                return native(cost, **kwargs)

            self._patch(assigner_module, "_greedy_minimize", counted_native)
        sys.meta_path.insert(0, self)
        return self

    def __exit__(self, *exc):
        sys.meta_path.remove(self)
        while self._patchers:
            self._patchers.pop().stop()
        return False


# ----------------------------------------------------------------------------------------
# Independent oracles
# ----------------------------------------------------------------------------------------
def _pixels(positions):
    return [(int(r), int(c)) for r, c in np.asarray(positions)]


def _winners(initial, weights):
    best = {}
    for i, pixel in enumerate(_pixels(initial)):
        if pixel not in best or weights[i] > weights[best[pixel]]:
            best[pixel] = i
    return best


def _true_cost(initial, final, weights):
    return float(sum(w * (abs(a[0] - b[0]) + abs(a[1] - b[1]))
                     for w, a, b in zip(weights, _pixels(initial), _pixels(final))))


def _exhaustive_minimum(initial, weights, dim):
    pixels = _pixels(initial)
    kept = _winners(initial, weights)
    losers = [i for i in range(len(pixels)) if i not in kept.values()]
    empty = [(r, c) for r in range(dim) for c in range(dim) if (r, c) not in kept]
    table = [[weights[i] * (abs(r - pixels[i][0]) + abs(c - pixels[i][1])) for r, c in empty]
             for i in losers]
    return float(min(sum(row[j] for row, j in zip(table, chosen))
                     for chosen in itertools.permutations(range(len(empty)), len(losers))))


def _paired(first, second):
    """zip() with an explicit cardinality check (zip(strict=True) needs Python 3.10)."""
    first, second = list(first), list(second)
    if len(first) != len(second):
        raise AssertionError(f"cardinality mismatch: {len(first)} != {len(second)}")
    return list(zip(first, second))


def _infeasibility(initial, final, weights, dim):
    """Reasons why ``final`` is not a complete relocation of ``initial`` (empty list if it is)."""
    array = np.asarray(final, dtype=np.float64)
    if array.shape != (len(weights), 2):
        return [f"shape {array.shape}"]
    if not np.isfinite(array).all():
        return ["non-finite position"]
    reasons = []
    if not np.array_equal(array, np.floor(array)):
        reasons.append("non-integer position")
    if not ((array >= 0) & (array < dim)).all():
        reasons.append("position out of range")
    pixels = _pixels(array)
    if len(set(pixels)) != len(pixels):
        reasons.append("shared pixel")
    kept = _winners(initial, weights)
    if any(pixels[index] != pixel for pixel, index in kept.items()):
        reasons.append("winner or singleton moved")
    if any(pixels[index] in kept for index in set(range(len(pixels))) - set(kept.values())):
        reasons.append("displaced feature on an initially occupied pixel")
    return reasons


_KEEPER_REASONS = ("winner or singleton moved", "displaced feature on an initially occupied pixel")


def _bound_infeasibility(initial, final, weights, dim):
    """``_infeasibility`` for the encoder route, which binds a canonical feature order (RELOCATE-TIE).

    Exactly one feature of maximal relevance stays on each initially occupied pixel; which one of several
    maximal features stays is not fixed by the input index. Direct, unbound assigner calls keep the
    lowest-index rule checked by ``_infeasibility``.
    """
    structural = [r for r in _infeasibility(initial, final, weights, dim) if r not in _KEEPER_REASONS]
    if structural:
        return structural
    start, pixels = _pixels(initial), _pixels(final)
    groups = {}
    for index, pixel in enumerate(start):
        groups.setdefault(pixel, []).append(index)
    reasons = []
    for pixel, members in groups.items():
        stayed = [i for i in members if pixels[i] == pixel]
        if len(stayed) != 1 or weights[stayed[0]] != max(weights[i] for i in members):
            reasons.append(_KEEPER_REASONS[0])
            break
    if any(after != before and after in groups for before, after in zip(start, pixels)):
        reasons.append(_KEEPER_REASONS[1])
    return reasons


def _tie_diagnosis(initial, weights, dim):
    """Exhaustive optimum of one collision problem and why it may have more than one solution."""
    groups = {}
    for index, pixel in enumerate(_pixels(initial)):
        groups.setdefault(pixel, []).append(index)
    tied = [[i for i in members if weights[i] == max(weights[j] for j in members)] for members in groups.values()]
    tied = [members for members in tied if len(members) > 1]
    kept = _winners(initial, weights)
    pixels = _pixels(initial)
    losers = [i for i in range(len(pixels)) if i not in kept.values()]
    empty = [(r, c) for r in range(dim) for c in range(dim) if (r, c) not in kept]
    table = [[weights[i] * (abs(r - pixels[i][0]) + abs(c - pixels[i][1])) for r, c in empty] for i in losers]
    costs = [sum(row[j] for row, j in zip(table, chosen))
             for chosen in itertools.permutations(range(len(empty)), len(losers))]
    minimum = float(min(costs))
    optima = sum(math.isclose(c, minimum, rel_tol=1e-12, abs_tol=1e-12) for c in costs)
    return {"minimum": minimum, "tied_keeper_groups": tied, "loser_assignments_at_minimum": optima,
            "optimum_unique": not tied and optima == 1}


def _env_dir(name):
    raw = os.environ.get(name, "").strip()
    if not raw:
        raise RuntimeError(f"Missing required environment variable {name}; run via the pinned driver.")
    return Path(raw).resolve(strict=True)


def _fixture(name):
    return pd.read_csv(_env_dir("DIFT01_FIXTURES_DIR") / name)


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha256_array(array):
    array = np.ascontiguousarray(array)
    head = f"{array.dtype}|{array.shape}|".encode("ascii")
    return hashlib.sha256(head + array.tobytes()).hexdigest()


def _decode_png(path):
    with Image.open(path) as image:
        return np.asarray(image).copy()


def _exports(folder):
    manifest = pd.read_csv(Path(folder) / "image_exports.csv")
    npy = [np.load(Path(folder) / row) for row in manifest["npy"]]
    png = [_decode_png(Path(folder) / row) for row in manifest["png"]]
    return npy, png


# ----------------------------------------------------------------------------------------
# Encoder factories (shared by the candidate process and the base worker)
# ----------------------------------------------------------------------------------------
def _png_args():
    if _BASE_PNG_API:
        return {"png_clip": True, "png_range": PNG_RANGE}
    return {"png_clip": PNG_RANGE}


def _di(dim, relocate=None, **extra):
    kwargs = dict(image_dim=dim, problem="unsupervised", transformer=None, assignment_method="bin",
                  relocate=relocate, format="both", random_seed=1, **_png_args())
    kwargs.update(extra)
    return DeepInsight(**kwargs)


def _ft(dim, relocate=None, **extra):
    kwargs = dict(image_dim=dim, problem="unsupervised", transformer=None, outliers=False,
                  assignment_method="bin", relocate=relocate, format="both", random_seed=1,
                  **_png_args())
    kwargs.update(extra)
    return Fotomics(**kwargs)


_CENTROIDS = "pixel_centroids_assigner"
C09_SPECS = (
    ("di_centroids", lambda: _di(2, assignment_method=_CENTROIDS), "di_rect_5f"),
    ("ft_centroids", lambda: _ft(2, assignment_method=_CENTROIDS), "ft_spectrum_5f"),
)
C14_SPECS = (
    ("di_bin_none_avg", lambda: _di(4), "di_collide_10f"),
    ("di_bin_none_rev", lambda: _di(4, group_method="rev"), "di_collide_10f"),
    ("ft_bindig_none_avg", lambda: _ft(3, assignment_method="bin_digitize"), "ft_spectrum_9f"),
    ("di_lsa_no_collision", lambda: _di(2, "lsa"), "di_corners_4f"),
    ("ft_lsa_no_collision", lambda: _ft(3, "lsa"), "ft_spectrum_5f"),
)
C15_SPECS = (
    ("collisions_f_le_p", lambda relocate: _di(4, relocate), "di_collide_10f"),
    ("partial_f_gt_p", lambda relocate: _di(2, relocate), "di_rect_5f"),
)


def _historical(kind, relocate_args, dim=4):
    cls = DeepInsight if kind == "di" else Fotomics
    return cls(image_dim=dim, problem="classification",
               assignment_method="bin" if kind == "di" else "bin_digitize",
               format="both", random_seed=1, **relocate_args)


def _fotomics_avg(relocate_args):
    return Fotomics(image_dim=3, problem="regression", group_method="avg", zoom=1,
                    format="both", random_seed=1, **relocate_args)


# Roots: exactly the configurations of RELOC-R02 (two rows) and COORD-T12 (fotomics_avg).
C16_ROOTS = (
    ("di_bin_true_lsa", lambda args: _historical("di", args),
     {"relocate": True, "algorithm_opt": "lsa"}, "synth_di_ft_10f_train.csv",
     "synth_di_ft_10f_probe.csv", "classification.csv"),
    ("ft_bindig_true_lsa", lambda args: _historical("ft", args),
     {"relocate": True, "algorithm_opt": "lsa"}, "synth_di_ft_10f_train.csv",
     "synth_di_ft_10f_probe.csv", "classification.csv"),
    ("fotomics_avg", _fotomics_avg, {"relocate": True}, "synth_mapping_train_6x6.csv",
     "synth_mapping_probe_4x6.csv", "regression.csv"),
)
C16_ALIASES = (
    ("di_bin_canonical_lsa", "di_bin_true_lsa", {"relocate": "lsa"}),
    ("di_bin_legacy_true", "di_bin_true_lsa", {"relocate": True}),
    ("ft_bindig_canonical_lsa", "ft_bindig_true_lsa", {"relocate": "lsa"}),
)


# ----------------------------------------------------------------------------------------
# C16: description and comparison of one historical root or alias
# ----------------------------------------------------------------------------------------
def _canonical(obj):
    """JSON-safe form that keeps tuples apart from lists, as the RELOC-R02 test does."""
    if isinstance(obj, tuple):
        return {"__type__": "tuple", "items": [_canonical(x) for x in obj]}
    if isinstance(obj, list):
        return [_canonical(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def _effective_config(model):
    return _canonical({
        "class": type(model).__name__, "relocate": model._relocate, "algorithm_opt": model._algorithm_opt,
        "assignment_method": model._assignment_method, "group_method": model._group_method,
        "image_dim": model._image_dim, "random_seed": model._random_seed, "problem": model.problem,
        "zoom": model.zoom, "format": model.format, "cmap": model.cmap, "png_clip": False if model.png_clip is None else model.png_clip,  # None is the former False
        "transformer": type(model.transformer).__name__,
    })


def _transform_and_describe(model, probe_frame, folder):
    """Run the single transform of a C16 step and describe its state and every file it wrote."""
    seen = []
    original = model._transformAlg

    def capture(x, y):  # the preprocessed values that this very transform rasterises
        seen.append(np.asarray(x, dtype=np.float64).copy())
        return original(x, y)

    with patch.object(model, "_transformAlg", capture):
        model.transform(probe_frame, str(folder))
    files = {}
    for path in sorted(Path(folder).rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(folder).as_posix()
        entry = {"bytes": path.stat().st_size, "file_sha256": _sha256_file(path)}
        if rel.endswith((".npy", ".png")):
            array = np.load(path) if rel.endswith(".npy") else _decode_png(path)
            entry.update(dtype=str(array.dtype), shape=list(array.shape), content_sha256=_sha256_array(array))
        files[rel] = entry
    positions = np.asarray(model._features_positions)
    coords = model.coordinates_
    return json.loads(json.dumps({
        "config": _effective_config(model),
        "positions": positions.tolist(), "positions_dtype": str(positions.dtype),
        "positions_shape": list(positions.shape),
        "coordinates": {"columns": list(coords.columns), "dtypes": [str(t) for t in coords.dtypes],
                        "values": _canonical(coords.to_dict(orient="list"))},
        "spatial_metadata": _canonical(model.spatial_metadata_),
        "inputs": {"shape": list(seen[0].shape), "values": seen[0].tolist()},
        "files": files,
    }))


def _initial_problem(record):
    side = record["config"]["image_dim"]
    occupied = set(_pixels(record["initial"]))
    return {
        "positions": record["initial"], "relevance": record["relevance"],
        "features": len(record["relevance"]), "pixels": side * side,
        "winners": sorted(_winners(record["initial"], record["relevance"]).values()),
        "empty": [[r, c] for r in range(side) for c in range(side) if (r, c) not in occupied],
    }


def _compare_files(first, second):
    result = {}
    for name in sorted(set(first) | set(second)):
        a, b = first.get(name), second.get(name)
        if a is None or b is None:
            result[name] = {"present_in_both": False, "file_equal": False, "content_equal": False}
            continue
        result[name] = {
            "present_in_both": True, "file_equal": a["file_sha256"] == b["file_sha256"],
            "content_equal": a.get("content_sha256", a["file_sha256"]) == b.get("content_sha256", b["file_sha256"]),
        }
    return result


def _output_problems(record, folder, problem_csv):
    """Check one side's outputs against its own mapping (feasible mappings only)."""
    names = set(record["files"])
    if (len(names) != 2 * C16_SAMPLES + 3
            or {n for n in names if n.endswith(".csv")} != {"features_positions.csv", "image_exports.csv", problem_csv}
            or sum(n.endswith(".png") for n in names) != C16_SAMPLES
            or sum(n.endswith(".npy") for n in names) != C16_SAMPLES):
        return [f"unexpected output files: {sorted(names)}"]
    problems = []
    pixels = _pixels(record["positions"])
    values = record["coordinates"]["values"]
    if list(zip(values["row"], values["column"])) != pixels:
        problems.append("coordinates_ disagrees with the mapping")
    saved = pd.read_csv(Path(folder) / "features_positions.csv")
    if saved["feature"].tolist() != values["feature"] or _pixels(saved[["row", "column"]].to_numpy()) != pixels:
        problems.append("features_positions.csv disagrees with the mapping")
    side, zoom = record["config"]["image_dim"], record["config"]["zoom"]
    inputs = np.array(record["inputs"]["values"], dtype=np.float64)
    routes = pd.read_csv(Path(folder) / "image_exports.csv")["npy"].tolist()
    for rel, sample in _paired(routes, inputs):
        expected = np.zeros((side, side))
        for (row, col), value in _paired(pixels, sample):
            expected[row, col] = value
        expected = np.repeat(np.repeat(expected, zoom, axis=0), zoom, axis=1)
        raster = np.load(Path(folder) / rel)
        if raster.shape != expected.shape or not np.allclose(raster, expected, atol=1e-12, rtol=0.0):
            problems.append(f"{rel} is not the scatter of the preprocessed values")
    return problems


def _png_move_problems(mine, theirs, my_folder, base_folder):
    """When the mapping changed, every PNG cell must have moved together with its feature."""
    side, zoom = mine["config"]["image_dim"], mine["config"]["zoom"]
    new_pixels, old_pixels = _pixels(mine["positions"]), _pixels(theirs["positions"])
    cells = list(itertools.product(range(side), range(side)))
    free_old = [cell for cell in cells if cell not in set(old_pixels)]
    free_new = [cell for cell in cells if cell not in set(new_pixels)]

    def block(image, cell):
        return image[cell[0] * zoom:(cell[0] + 1) * zoom, cell[1] * zoom:(cell[1] + 1) * zoom]

    problems = []
    for rel in sorted(n for n in mine["files"] if n.endswith(".png")):
        new, old = _decode_png(Path(my_folder) / rel), _decode_png(Path(base_folder) / rel)
        explained = new.shape == old.shape and all(
            np.array_equal(block(new, a), block(old, b)) for a, b in _paired(new_pixels, old_pixels))
        if explained and free_old:
            background = block(old, free_old[0])
            explained = all(np.array_equal(block(old, c), background) for c in free_old) and all(
                np.array_equal(block(new, c), background) for c in free_new)
        if not explained:
            problems.append(f"{rel}: PNG difference is not explained by the moved features")
    return problems


def _diagnose_root(name, mine, theirs, my_folder, base_folder, problem_csv):
    """Compare one historical root with base; problems are listed, nothing is raised here."""
    problems = []
    start, base_start = _initial_problem(mine), _initial_problem(theirs)
    differing = [key for key in start if start[key] != base_start[key]]
    if differing:
        problems.append(f"initial problem differs from base: {differing}")
    if start["features"] > start["pixels"]:
        problems.append("HOLD: precondition F <= P not met")
    # The candidate binds canonical content order in this route; the base tree keeps the lowest-index rule.
    infeasible = {
        side: check(r["initial"], r["positions"], r["relevance"], r["config"]["image_dim"])
        for side, r, check in (("candidate", mine, _bound_infeasibility), ("base", theirs, _infeasibility))
    }
    for side, reasons in infeasible.items():
        if reasons:
            prefix = "HOLD: " if side == "base" else ""
            problems.append(f"{prefix}{side} layout is not feasible: {reasons}")
    collisions = start["features"] - len(set(_pixels(mine["initial"])))
    same = mine["positions"] == theirs["positions"]
    files = _compare_files(mine["files"], theirs["files"])
    row = {"name": name, "collisions": collisions, "initial_problem": start, "layout_diverged": not same,
           "infeasibility": infeasible, "files": files, "candidate": mine, "base": theirs, "problems": problems}
    # Costs are compared only for the same initial problem and complete feasible solutions.
    if not differing and not any(infeasible.values()):
        row["candidate_cost"] = _true_cost(mine["initial"], mine["positions"], mine["relevance"])
        row["base_cost"] = _true_cost(mine["initial"], theirs["positions"], mine["relevance"])
        if row["candidate_cost"] > row["base_cost"] + 1e-9:
            problems.append("candidate cost is higher than base cost")
        row["tie_diagnosis"] = _tie_diagnosis(mine["initial"], mine["relevance"], mine["config"]["image_dim"])
        if not math.isclose(row["candidate_cost"], row["tie_diagnosis"]["minimum"], rel_tol=1e-9, abs_tol=1e-9):
            problems.append("candidate cost is not the independent optimum")
    for side, record, folder in (("candidate", mine, my_folder), ("base", theirs, base_folder)):
        if not infeasible[side]:
            problems.extend(f"{side}: {p}" for p in _output_problems(record, folder, problem_csv))
    # Independent of where the features go.
    for key in ("config", "inputs", "spatial_metadata", "positions_dtype", "positions_shape"):
        if mine[key] != theirs[key]:
            problems.append(f"{key} differs from base")
    schema = [(r["coordinates"]["columns"], r["coordinates"]["dtypes"], r["coordinates"]["values"]["feature"])
              for r in (mine, theirs)]
    if schema[0] != schema[1]:
        problems.append("coordinate columns, dtypes or feature order differ from base")
    for csv_name in ("image_exports.csv", problem_csv):
        if not files.get(csv_name, {}).get("file_equal"):
            problems.append(f"{csv_name} differs although it does not depend on the layout")
    if same:
        if any(not f["content_equal"] for f in files.values()):
            problems.append("same mapping but different output content")
        if mine["coordinates"] != theirs["coordinates"]:
            problems.append("same mapping but different coordinates_")
        if name in C16_NPY_FILE_BYTES and any(
                not f["file_equal"] for rel, f in files.items() if rel.endswith(".npy")):
            problems.append("same mapping but different NPY file bytes (COORD-T12 contract)")
    else:
        if collisions == 0:
            problems.append("layout diverged without initial collisions")
        if not any(infeasible.values()) and set(mine["files"]) == set(theirs["files"]):
            problems.extend(_png_move_problems(mine, theirs, my_folder, base_folder))
    return row


def _diagnose_alias(alias, root_name, mine, root):
    files = _compare_files(mine["files"], root["files"])
    problems = [f"{key} differs from its root" for key in
                ("config", "positions", "positions_dtype", "positions_shape", "coordinates",
                 "spatial_metadata", "inputs") if mine[key] != root[key]]
    if len(mine["files"]) != 2 * C16_SAMPLES + 3 or not all(f["content_equal"] for f in files.values()):
        problems.append("outputs differ from its root")
    return {"name": alias, "root": root_name, "files": files, "candidate": mine, "problems": problems}


class _PastGuard(Exception):
    """Raised in place of feature extraction: the capacity guard let the fit continue."""


# ----------------------------------------------------------------------------------------
# Base worker (runs in a separate interpreter whose TINTOlib is the base tree)
# ----------------------------------------------------------------------------------------
def _run_specs(specs, out):
    result = {}
    for name, factory, stem in specs:
        model = factory()
        model.fit(_fixture(f"{stem}_train.csv"))
        model.transform(_fixture(f"{stem}_probe.csv"), str(out / name))
        result[name] = {"positions": np.asarray(model._features_positions).tolist()}
    return result


def _base_c15(out):
    result = {}
    for name, factory, stem in C15_SPECS:
        model = factory("lsa")
        model.fit(_fixture(f"{stem}_train.csv"))
        model.saveHyperparameters(str(out / f"{name}.pkl"))
        model.transform(_fixture(f"{stem}_probe.csv"), str(out / name))
        result[name] = {"positions": np.asarray(model._features_positions).tolist()}
    return result


def _base_c16(out):
    result = {}
    for name, factory, args, train, probe, _csv in C16_ROOTS:
        initial = factory({})
        initial.fit(_fixture(train))
        model = factory(args)
        model.fit(_fixture(train))
        record = _transform_and_describe(model, _fixture(probe), out / name)
        record["initial"] = np.asarray(initial._features_positions).tolist()
        record["relevance"] = np.asarray(model._features_relevance, dtype=float).reshape(-1).tolist()
        result[name] = record
    return result


_BASE_TASKS = {
    "c09": lambda out: _run_specs(C09_SPECS, out),
    "c14": lambda out: _run_specs(C14_SPECS, out),
    "c15": _base_c15,
    "c16": _base_c16,
}


def base_worker(task, out_dir):
    global _BASE_PNG_API
    _BASE_PNG_API = True
    out = Path(out_dir)
    with _Probe() as probe:
        data = _BASE_TASKS[task](out)
    root = Path(sys.modules["TINTOlib"].__file__).resolve(strict=True).parent.parent
    modules = {}
    for name, module in sorted(sys.modules.items()):
        if (name == "TINTOlib" or name.startswith("TINTOlib.")) and getattr(module, "__file__", None):
            path = Path(module.__file__).resolve(strict=True)
            modules[path.relative_to(root).as_posix()] = _sha256_file(path)
    payload = {"data": data, "counters": probe.c, "base_repo": str(root), "modules": modules}
    (out / "base_result.json").write_text(json.dumps(payload), encoding="utf-8")


_BOOTSTRAP = (
    "import importlib.util, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "spec = importlib.util.spec_from_file_location('_dift_base_worker', sys.argv[2])\n"
    "module = importlib.util.module_from_spec(spec)\n"
    "sys.modules[spec.name] = module\n"
    "spec.loader.exec_module(module)\n"
    "module.base_worker(sys.argv[3], sys.argv[4])\n"
)


# ----------------------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------------------
class TestDiFtRelocateFix01(unittest.TestCase):

    def setUp(self):
        if STRICT_CAMPAIGN and not os.environ.get("DIFT01_EVIDENCE_OUT", "").strip():
            raise RuntimeError("Strict campaign without DIFT01_EVIDENCE_OUT; run via the pinned driver.")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.sections = {}
        if self._testMethodName.startswith("test_dift_g"):
            # Imported before counting starts; a missing backend is an error (HOLD), never a skip.
            import numba  # noqa: F401
        self.probe = _Probe()
        self.probe.__enter__()
        self.addCleanup(self._finish)

    def _finish(self):
        self.probe.__exit__(None, None, None)
        if not STRICT_CAMPAIGN:  # ordinary discovery writes nothing, whatever the environment holds
            return
        label = "DIFT-" + self._testMethodName.split("_")[2].upper()
        payload = {"schema": "DIFT_FIX_01_EVIDENCE_V1", "case_label": label, "counters": self.probe.c,
                   "asg_calls": self.probe.asg_calls, "sections": self.sections, "strict_campaign": True}
        if self._testMethodName.startswith("test_dift_g"):
            payload["schema"] = "DIFT_FIX_01_NATIVE_GREEDY_EVIDENCE_V1"
            payload["native_calls"] = self.probe.native_calls
        path = Path(os.environ["DIFT01_EVIDENCE_OUT"].strip())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # -- helpers --------------------------------------------------------------------------
    def _relevance(self, algorithm="lsa"):
        return assigner_module.AssignerFactory.get_assigner("relevance_assigner", algorithm=algorithm)

    def _check_layout(self, initial, final, weights, dim):
        final_array = np.asarray(final)
        self.assertEqual(final_array.shape, (len(weights), 2))
        self.assertTrue(np.array_equal(final_array, np.floor(final_array)))
        self.assertTrue(((final_array >= 0) & (final_array < dim)).all())
        pixels = _pixels(final_array)
        self.assertEqual(len(set(pixels)), len(weights), "every feature needs its own pixel")
        kept = _winners(initial, weights)
        for pixel, index in kept.items():
            self.assertEqual(pixels[index], pixel, f"winner/singleton {index} moved")
        for index in set(range(len(weights))) - set(kept.values()):
            self.assertNotIn(pixels[index], kept, f"loser {index} sent to an occupied pixel")
        return _true_cost(initial, final_array, weights)

    def _check_layout_encoder_bound(self, initial, final, weights, dim):
        """``_check_layout`` for an encoder route: any one maximal-relevance feature may keep each pixel."""
        self.assertEqual(_bound_infeasibility(initial, final, weights, dim), [])
        return _true_cost(initial, np.asarray(final), weights)

    def _solve_direct(self, rows, dim, algorithm="lsa"):
        data = np.array(rows, dtype=np.float64)
        initial, weights = data[:, :2].copy(), data[:, 2].tolist()
        out = self._relevance(algorithm).assign(data, dim)
        self.assertEqual(out.dtype, np.float64)
        self.assertTrue(np.shares_memory(out, data))
        return initial, out, weights, self._check_layout(initial, out, weights, dim)

    def _check_exports(self, model, probe_frame, folder):
        dim = model._image_dim
        coords = model.coordinates_
        positions = np.asarray(model._features_positions).astype(np.int64)
        self.assertEqual(coords["feature"].tolist(), probe_frame.columns.tolist())
        self.assertTrue(np.array_equal(coords[["row", "column"]].to_numpy(), positions))
        saved = pd.read_csv(Path(folder) / "features_positions.csv")
        self.assertEqual(saved["feature"].tolist(), probe_frame.columns.tolist())
        self.assertTrue(np.array_equal(saved[["row", "column"]].to_numpy(), positions))
        npy, png = _exports(folder)
        self.assertEqual(len(npy), len(probe_frame))
        for sample, (raster, image) in enumerate(zip(npy, png)):
            expected = np.zeros((dim, dim), dtype=np.float64)
            for index, (row, col) in enumerate(positions):
                expected[row, col] = float(probe_frame.iat[sample, index])
            self.assertEqual((raster.dtype, raster.shape), (np.float64, (dim, dim)))
            np.testing.assert_allclose(raster, expected, atol=1e-12, rtol=0.0)
            colours = matplotlib.colormaps["gray"](
                Normalize(*PNG_RANGE)(np.clip(expected, *PNG_RANGE)), bytes=True)
            self.assertTrue(np.array_equal(image, colours), "PNG differs from the fixed-range rendering")

    def _base(self, task):
        base_repo = _env_dir("DIFT01_BASE_REPO")
        out = self.root / f"base_{task}"
        out.mkdir()
        self.probe.c["base_subprocesses"] += 1
        run = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _BOOTSTRAP, str(base_repo), str(Path(__file__).resolve()),
             task, str(out)], capture_output=True, text=True, check=False, timeout=150)
        self.assertEqual(run.returncode, 0, f"base worker failed:\n{run.stdout}\n{run.stderr}")
        payload = json.loads((out / "base_result.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["base_repo"], str(base_repo))
        self.sections["base_provenance"] = {"base_repo": payload["base_repo"], "modules": payload["modules"]}
        self.sections["base_counters"] = payload["counters"]
        return payload["data"], out

    def _compare_with_base(self, specs, task):
        base, base_out = self._base(task)
        for name, factory, stem in specs:
            model = factory()
            model.fit(_fixture(f"{stem}_train.csv"))
            folder = self.root / name
            model.transform(_fixture(f"{stem}_probe.csv"), str(folder))
            self.assertTrue(np.array_equal(np.asarray(model._features_positions),
                                           np.asarray(base[name]["positions"])), f"{name}: positions")
            for mine, theirs in _paired(_exports(folder)[0], _exports(base_out / name)[0]):
                self.assertEqual(mine.dtype, theirs.dtype)
                self.assertTrue(np.array_equal(mine, theirs), f"{name}: NPY")
            self.probe.c["comparisons"] += 1
            yield name, model

    # -- direct assigner: cost, winners, boundaries ----------------------------------------
    def test_dift_c01_cost_columns_are_not_confused(self):
        _, out, _, cost = self._solve_direct(
            [[3, 3, 1], [0, 2, 9], [0, 2, 4], [0, 1, 1], [1, 2, 1]], 4)
        self.assertEqual(_pixels(out), [(3, 3), (0, 2), (0, 3), (0, 1), (1, 2)])
        self.assertEqual(cost, 4.0)

    def test_dift_c02_weights_decide_the_contested_pixel(self):
        _, out, _, cost = self._solve_direct([[0, 0, 10], [0, 0, 5], [0, 0, 1], [1, 0, 1]], 3)
        self.assertEqual(cost, 7.0)
        self.assertEqual(_pixels(out)[1], (0, 1))
        self.assertIn(_pixels(out)[2], {(0, 2), (1, 1), (2, 0)})

    def test_dift_c03_tie_keeps_lowest_index_and_index_zero_carries_weight(self):
        _, out, _, cost = self._solve_direct([[1, 1, 2], [1, 1, 2]], 3)
        self.assertEqual((_pixels(out)[0], cost), ((1, 1), 2.0))
        _, out, _, cost = self._solve_direct([[0, 2, 2], [0, 2, 5], [1, 2, 1]], 3)
        self.assertEqual(_pixels(out), [(0, 1), (0, 2), (1, 2)])
        self.assertEqual(cost, 2.0)

    def test_dift_c04_lsa_matches_exhaustive_minimum_on_fixed_cases(self):
        cases = (
            (2, [[0, 0, 3], [0, 0, 7], [1, 1, 2]]),
            (3, [[1, 1, 1], [1, 1, 5], [1, 1, 2.5], [0, 0, 4]]),
            (3, [[0, 0, 0.5], [0, 0, 2], [2, 2, 1.5], [2, 2, 3], [1, 1, 1]]),
            (3, [[0, 1, 6], [0, 1, 1], [0, 1, 2], [0, 0, 1], [0, 2, 1]]),
            (3, [[0, 0, 1], [0, 0, 9], [0, 0, 4], [0, 1, 2], [0, 1, 8], [1, 0, 3]]),
            (4, [[1, 1, 2], [1, 1, 3], [1, 1, 5], [1, 1, 7], [2, 2, 1], [2, 2, 4]]),
        )
        for number, (dim, rows) in enumerate(cases):
            with self.subTest(case=number):
                initial, _, weights, cost = self._solve_direct(rows, dim)
                minimum = _exhaustive_minimum(initial, weights, dim)
                self.assertTrue(math.isclose(cost, minimum, rel_tol=1e-9), (number, cost, minimum))
                self.sections.setdefault("cases", []).append({"dim": dim, "cost": cost, "minimum": minimum})
        # Integer input: weights near 2**62 must not wrap around while the cost is computed.
        big = 2 ** 62
        data = np.array([[0, 0, big + 1], [0, 0, big]], dtype=np.int64)
        tables, solver = [], assigner_module.linear_sum_assignment

        def recording_solver(cost_table):
            tables.append(cost_table.tolist())
            return solver(cost_table)

        with patch.object(assigner_module, "linear_sum_assignment", recording_solver):
            out = self._relevance().assign(data, 2)
        self.assertEqual(tables, [[[float(big), float(big), float(2 * big)]]])
        self.assertEqual(out.dtype, np.int64)
        self.assertTrue(np.shares_memory(out, data))
        winner, loser = [tuple(pixel) for pixel in out.tolist()]
        self.assertEqual(winner, (0, 0))
        self.assertIn(loser, {(0, 1), (1, 0)})  # distance 1; the diagonal costs twice as much
        self.assertEqual(big * (loser[0] + loser[1]), big)  # exact Python integers
        self.assertEqual(data[:, 2].tolist(), [big + 1, big])

    def test_dift_c05_features_equal_pixels(self):
        _, out, _, cost = self._solve_direct([[0, 0, 4], [0, 0, 3], [0, 0, 2], [0, 0, 1]], 2)
        self.assertEqual(cost, 7.0)
        self.assertEqual(_pixels(out)[0], (0, 0))
        self.assertEqual(_pixels(out)[3], (1, 1))
        self.assertEqual(set(_pixels(out)[1:3]), {(0, 1), (1, 0)})

    def test_dift_c06_assigner_rejects_more_features_than_pixels(self):
        for algorithm in ("lsa", "greedy"):
            data = np.array([[0, 0, w] for w in (5, 4, 3, 2, 1)], dtype=np.float64)
            before = data.copy()
            with self.assertRaisesRegex(ValueError, r"CAPACITY_EXCEEDED: F=5 .*P=4"):
                self._relevance(algorithm).assign(data, 2)
            np.testing.assert_array_equal(data, before)

    # -- encoders: capacity ------------------------------------------------------------
    @_campaign_only
    def test_dift_c07_encoders_reject_capacity_before_any_solver_or_output(self):
        combos = (("di", _di, "di_rect_5f", ("bin", _CENTROIDS)),
                  ("ft", _ft, "ft_spectrum_5f", ("bin_digitize", _CENTROIDS)))
        for label, build, stem, assigners in combos:
            frame = _fixture(f"{stem}_train.csv")
            for relocate, assigner, method in itertools.product(
                    ("lsa", "greedy"), assigners, ("fit", "fit_transform")):
                with self.subTest(encoder=label, relocate=relocate, assigner=assigner, method=method):
                    model = build(2, relocate, assignment_method=assigner)
                    folder = self.root / f"{label}_{relocate}_{assigner}_{method}"
                    args = (frame,) if method == "fit" else (frame, str(folder))
                    with self.assertRaisesRegex(ValueError, r"CAPACITY_EXCEEDED: F=5 .*P=4"):
                        getattr(model, method)(*args)
                    self.assertFalse(model._fitted)
                    self.assertFalse(folder.exists())
                    with self.assertRaises(RuntimeError):
                        _ = model.coordinates_
        # NumPy integer dimensions: only the capacity guard is exercised. Feature extraction is
        # replaced by a sentinel, so these four are not end-to-end fits.
        for label, build, stem, _ in combos:
            frame = _fixture(f"{stem}_train.csv")
            for value in (12, 16):  # 144 and 256 wrap around in int8
                with self.subTest(encoder=label, dim=f"int8({value})"):
                    model = build(np.int8(value), "lsa")
                    with patch.object(model, "_get_features_coords", side_effect=_PastGuard) as extraction:
                        with self.assertRaises(_PastGuard):
                            model.fit(frame)
                    extraction.assert_called_once()
        with self.assertRaisesRegex(ValueError, r"CAPACITY_EXCEEDED: F=5 .*P=4 pixels \(dim=2\)"):
            _di(np.int8(2), "lsa").fit(_fixture("di_rect_5f_train.csv"))

    @_campaign_only
    def test_dift_c08_failed_refit_leaves_no_usable_layout(self):
        for build, dim, good, bad in ((_di, 4, "di_collide_10f", "over_17f"),
                                      (_ft, 3, "ft_spectrum_9f", "over_10f")):
            model = build(dim, "lsa")
            model.fit(_fixture(f"{good}_train.csv"))
            self.assertEqual(len(model.coordinates_), model._features_positions.shape[0])
            with self.assertRaisesRegex(ValueError, "CAPACITY_EXCEEDED"):
                model.fit(_fixture(f"{bad}_train.csv"))
            self.assertFalse(model._fitted)
            with self.assertRaises(RuntimeError):
                model.transform(_fixture(f"{good}_probe.csv"), str(self.root / f"stale_{dim}"))
            with self.assertRaises(RuntimeError):
                _ = model.coordinates_
            self.assertFalse((self.root / f"stale_{dim}").exists())

    @_campaign_only
    def test_dift_c09_centroid_grouping_without_relocation_is_unchanged(self):
        for name, model in self._compare_with_base(C09_SPECS, "c09"):
            self.assertTrue(model.spatial_metadata_["has_anchor_collisions"], name)

    # -- direct assigner: edges --------------------------------------------------------
    def test_dift_c10_no_losers_needs_no_backend_and_keeps_view_and_dtype(self):
        rows = [[0, 0, 1], [0, 1, 2], [1, 0, 3], [2, 2, 4]]
        for algorithm, dtype in (("lsa", np.float64), ("lsa", np.int64), ("greedy", np.float64)):
            data = np.array(rows, dtype=dtype)
            before = data.copy()
            out = self._relevance(algorithm).assign(data, 3)
            self.assertEqual(out.dtype, dtype)
            self.assertTrue(np.shares_memory(out, data))
            np.testing.assert_array_equal(out, before[:, :2])
            np.testing.assert_array_equal(data, before)

    def test_dift_c11_invalid_input_raises_without_solver_or_mutation(self):
        def rows(**changes):
            data = np.array([[0, 0, 2], [0, 0, 1], [1, 1, 1]], dtype=np.float64)
            for key, value in changes.items():
                row, col = (int(x) for x in key[1:].split("_"))
                data[row, col] = value
            return data

        invalid = {
            "nan_weight": (rows(e1_2=np.nan), 3),
            "posinf_weight": (rows(e1_2=np.inf), 3),
            "neginf_weight": (rows(e1_2=-np.inf), 3),
            "nan_row": (rows(e0_0=np.nan), 3),
            "inf_column": (rows(e0_1=np.inf), 3),
            "fractional_row": (rows(e1_0=0.5), 3),
            "negative_column": (rows(e1_1=-1), 3),
            "row_equal_to_dim": (rows(e2_0=3), 3),
            "two_columns": (rows()[:, :2], 3),
            "one_dimension": (rows()[0], 3),
            "boolean_dtype": (np.zeros((3, 3), dtype=bool), 3),
            "list_input": (rows().tolist(), 3),
            "object_dtype": (rows().astype(object), 3),
            "complex_dtype": (rows().astype(np.complex128), 3),
            "dim_zero": (rows(), 0),
            "dim_float": (rows(), 3.0),
            "cost_overflow": (np.array([[0, 0, 1.7e308], [0, 0, 1.7e308]], dtype=np.float64), 3),
        }
        for name, (data, dim) in invalid.items():
            with self.subTest(case=name):
                before = np.array(data, copy=True)
                with np.errstate(over="ignore"), self.assertRaisesRegex(ValueError, "RelevanceAssigner"):
                    self._relevance().assign(data, dim)
                np.testing.assert_array_equal(np.asarray(data), before)
        for weight in (0.0, -1.0):  # direct callers keep these valid
            with self.subTest(valid_weight=weight):
                data = np.array([[0, 0, 2], [0, 0, weight]], dtype=np.float64)
                out = self._relevance().assign(data, 2)
                self.assertEqual(len(set(_pixels(out))), 2)
                self.assertEqual(_pixels(out)[0], (0, 0))

    def test_dift_c12_invalid_solver_output_is_rejected_before_writing(self):
        fixture = [[0, 0, 4], [0, 0, 3], [0, 0, 2], [0, 0, 1]]
        invalid = {
            "too_few": ([0, 1], [0, 1]),
            "repeated_rows": ([0, 0, 2], [0, 1, 2]),
            "repeated_columns": ([0, 1, 2], [0, 0, 2]),
            "negative_row": ([-1, 1, 2], [0, 1, 2]),
            "negative_column": ([0, 1, 2], [-1, 1, 2]),
            "row_out_of_range": ([0, 1, 3], [0, 1, 2]),
            "column_out_of_range": ([0, 1, 2], [0, 1, 3]),
            "two_dimensional": ([[0, 1, 2]], [[0, 1, 2]]),
            "float_rows": ([0.0, 1.0, 2.0], [0, 1, 2]),
            "fractional_columns": ([0, 1, 2], [0.5, 1, 2]),
            "boolean_rows": ([False, True, True], [0, 1, 2]),
            "length_mismatch": ([0, 1, 2], [0, 1]),
        }
        returned = {}

        def fake_solver(cost_table):
            self.probe.c["patched_solver"] += 1
            return tuple(np.array(values) for values in returned["value"])

        with patch.object(assigner_module, "linear_sum_assignment", fake_solver):
            for name, value in invalid.items():
                with self.subTest(case=name):
                    returned["value"] = value
                    data = np.array(fixture, dtype=np.float64)
                    with self.assertRaisesRegex(RuntimeError, "invalid"):
                        self._relevance().assign(data, 2)
                    np.testing.assert_array_equal(data, np.array(fixture, dtype=np.float64))
            returned["value"] = ([2, 0, 1], [0, 2, 1])  # any row order is acceptable
            out = self._relevance().assign(np.array(fixture, dtype=np.float64), 2)
            self.assertEqual(_pixels(out), [(0, 0), (1, 1), (1, 0), (0, 1)])

        # Destinations the input dtype cannot hold, ragged output and a failing backend.
        shapes = []

        def raw_solver(cost_table):
            self.probe.c["patched_solver"] += 1
            shapes.append(cost_table.shape)
            outcome = returned["value"]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        empty = [(r, c) for r in range(129) for c in range(129) if (r, c) != (127, 127)]
        with patch.object(assigner_module, "linear_sum_assignment", raw_solver):
            data = np.array([[127, 127, 2], [127, 127, 1]], dtype=np.int8)
            before = data.tobytes()
            returned["value"] = (np.array([0]), np.array([empty.index((128, 127))]))  # int8 cannot hold 128
            with self.assertRaisesRegex(RuntimeError, "cannot be represented"):
                self._relevance().assign(data, 129)
            self.assertEqual(data.tobytes(), before)
            returned["value"] = (np.array([0]), np.array([empty.index((126, 127))]))
            out = self._relevance().assign(data, 129)
            self.assertEqual(out.dtype, np.int8)
            self.assertTrue(np.shares_memory(out, data))
            self.assertEqual(out.tolist(), [[127, 127], [126, 127]])
            self.assertEqual(shapes, [(1, len(empty))] * 2)
            for name, value in (("ragged_rows", ([[0], [1, 2]], [0, 1, 2])),
                                ("ragged_columns", ([0, 1, 2], [[0], [1, 2]]))):
                with self.subTest(case=name):
                    returned["value"] = value
                    data = np.array(fixture, dtype=np.float64)
                    with self.assertRaisesRegex(RuntimeError, "invalid"):
                        self._relevance().assign(data, 2)
                    np.testing.assert_array_equal(data, np.array(fixture, dtype=np.float64))
            returned["value"] = ValueError("backend failure sentinel")  # must not be re-labelled
            data = np.array(fixture, dtype=np.float64)
            with self.assertRaisesRegex(ValueError, "backend failure sentinel"):
                self._relevance().assign(data, 2)
            np.testing.assert_array_equal(data, np.array(fixture, dtype=np.float64))

    # -- encoders end to end -----------------------------------------------------------
    def _fit_pair(self, build, dim, stem, relocate, expected_weights, losers):
        train = _fixture(f"{stem}_train.csv")
        initial_model = build(dim)
        initial_model.fit(train)
        model = build(dim, relocate)
        model.fit(train)
        self.assertTrue(np.array_equal(initial_model._features_coord, model._features_coord))
        initial = np.asarray(initial_model._features_positions)
        weights = np.asarray(model._features_relevance, dtype=np.float64).reshape(-1)
        self.assertTrue(np.isfinite(weights).all())
        np.testing.assert_allclose(weights, expected_weights, atol=1e-9, rtol=0.0,
                                   err_msg="HOLD: fixture precondition (relevance)")
        self.assertEqual(len(weights) - len(set(_pixels(initial))), losers,
                         "HOLD: fixture precondition (initial collisions)")
        cost = self._check_layout_encoder_bound(initial, model._features_positions, weights.tolist(), dim)
        self.sections.setdefault("layouts", []).append({
            "stem": stem, "relocate": relocate, "initial": _pixels(initial),
            "final": _pixels(model._features_positions), "relevance": weights.tolist(), "cost": cost})
        return model, initial, weights.tolist(), cost

    @_campaign_only
    def test_dift_c13_di_and_ft_relocation_is_optimal_end_to_end(self):
        for build, dim, stem, weights, losers, analytic in (
                (_di, 4, "di_collide_10f", DI_WEIGHTS, 6, DI_MINIMUM_COST),
                (_ft, 3, "ft_spectrum_9f", FT_WEIGHTS, 4, FT_MINIMUM_COST)):
            _, initial, observed, cost = self._fit_pair(build, dim, stem, "lsa", weights, losers)
            minimum = _exhaustive_minimum(initial, observed, dim)
            self.assertTrue(math.isclose(cost, minimum, rel_tol=1e-9), (stem, cost, minimum))
            self.assertTrue(math.isclose(cost, analytic, rel_tol=1e-9), (stem, cost, analytic))

    @_campaign_only
    def test_dift_c14_unaffected_routes_equal_the_base_tree(self):
        for name, model in self._compare_with_base(C14_SPECS, "c14"):
            if name.endswith("no_collision"):
                self.assertEqual(len(set(_pixels(model._features_positions))),
                                 len(model._features_positions), "HOLD: fixture precondition")

    @_campaign_only
    def test_dift_c15_saved_base_states_load_and_transform_unchanged(self):
        base, base_out = self._base("c15")
        for name, factory, stem in C15_SPECS:
            model = factory(None)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.loadHyperparameters(str(base_out / f"{name}.pkl"))
                folder = self.root / name
                model.transform(_fixture(f"{stem}_probe.csv"), str(folder))
            messages = [f"{w.category.__name__}: {w.message}" for w in caught]
            self.assertFalse([w for w in caught if issubclass(w.category, FutureWarning)
                              and "relocate" in str(w.message)], messages)
            self.assertFalse([m for m in messages if "CAPACITY" in m], messages)
            self.assertEqual(np.asarray(model._features_positions).tolist(), base[name]["positions"])
            for mine, theirs in _paired(_exports(folder)[0], _exports(base_out / name)[0]):
                self.assertTrue(np.array_equal(mine, theirs), name)
            self.assertEqual((folder / "features_positions.csv").read_bytes(),
                             (base_out / name / "features_positions.csv").read_bytes())
            occupied = len(set(_pixels(model._features_positions)))
            if name == "partial_f_gt_p":
                self.assertLess(occupied, len(model._features_positions), "stored collisions must remain")
            self.probe.c["comparisons"] += 1
            self.sections.setdefault("states", []).append(
                {"name": name, "occupied": occupied, "warnings": messages})

    @_campaign_only
    def test_dift_c16_historical_parity_rows_are_diagnosed_against_base(self):
        fixtures = _env_dir("DIFT01_FIXTURES_DIR")
        for filename, expected in C16_FIXTURE_SHA256.items():
            self.assertEqual(_sha256_file(fixtures / filename), expected, filename)
        base, base_out = self._base("c16")
        problems, roots = [], {}
        # Every root and alias is run and recorded before failing, so a HOLD keeps full evidence.
        for name, factory, args, train, probe, problem_csv in C16_ROOTS:
            initial_model = factory({})
            initial_model.fit(_fixture(train))
            model = factory(args)
            model.fit(_fixture(train))
            record = _transform_and_describe(model, _fixture(probe), self.root / name)
            record["initial"] = np.asarray(initial_model._features_positions).tolist()
            record["relevance"] = np.asarray(model._features_relevance, dtype=np.float64).reshape(-1).tolist()
            roots[name] = record
            row = _diagnose_root(name, record, base[name], self.root / name, base_out / name, problem_csv)
            self.sections.setdefault("rows", []).append(row)
            problems.extend(f"{name}: {p}" for p in row["problems"])
            self.probe.c["comparisons"] += 1
        for alias, root, args in C16_ALIASES:
            _, factory, _, train, probe, _ = next(r for r in C16_ROOTS if r[0] == root)
            model = factory(args)
            model.fit(_fixture(train))
            record = _transform_and_describe(model, _fixture(probe), self.root / alias)
            entry = _diagnose_alias(alias, root, record, roots[root])
            self.sections.setdefault("aliases", []).append(entry)
            problems.extend(f"{alias}: {p}" for p in entry["problems"])
            self.probe.c["comparisons"] += 1
        self.sections["problems"] = problems
        self.assertEqual(problems, [], "HOLD DIFT-C16: " + "; ".join(problems))

    @_campaign_only
    def test_dift_c17_coordinates_npy_png_and_csv_agree_after_relocation(self):
        for build, dim, stem in ((_di, 4, "di_collide_10f"), (_ft, 3, "ft_spectrum_9f")):
            model = build(dim, "lsa")
            model.fit(_fixture(f"{stem}_train.csv"))
            probe = _fixture(f"{stem}_probe.csv")
            self.assertTrue((probe.to_numpy() == 0.0).any(), "probe must contain a zero value")
            folder = self.root / stem
            model.transform(probe, str(folder))
            self.assertFalse(model.spatial_metadata_["has_anchor_collisions"])
            self._check_exports(model, probe, folder)

    @_campaign_only
    def test_dift_c18_selectors_and_warnings_are_unaffected(self):
        for build, dim, stem in ((_di, 4, "di_collide_10f"), (_ft, 3, "ft_spectrum_9f")):
            layouts = []
            for selector, expected_warnings in (("lsa", 0), (True, 1)):
                label = f"{stem}_{selector}"
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model = build(dim, selector)
                at_constructor = [w for w in without_size_notices(caught) if issubclass(w.category, FutureWarning)]
                self.assertEqual(len(at_constructor), expected_warnings, label)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(_fixture(f"{stem}_train.csv"))
                    model.transform(_fixture(f"{stem}_probe.csv"), str(self.root / label))
                    model.saveHyperparameters(str(self.root / f"{label}.pkl"))
                    loaded = build(dim)
                    loaded.loadHyperparameters(str(self.root / f"{label}.pkl"))
                self.assertFalse([str(w.message) for w in caught if issubclass(w.category, FutureWarning)
                                  and "relocate" in str(w.message)], label)
                self.assertEqual((loaded._relocate, loaded._algorithm_opt), ("lsa", "lsa"))
                layouts.append(np.asarray(loaded._features_positions))
            np.testing.assert_array_equal(layouts[0], layouts[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            independent = DeepInsight(image_dim=4, algorithm_opt="greedy")
        self.assertEqual((independent._relocate, independent._algorithm_opt), (None, "greedy"))

    # -- optional native greedy backend ------------------------------------------------
    @_optional_greedy
    def test_dift_g01_real_greedy_backend_gives_a_feasible_relocation(self):
        cases = (
            (4, [[3, 3, 1], [0, 2, 9], [0, 2, 4], [0, 1, 1], [1, 2, 1]], 4.0),
            (3, [[0, 0, 10], [0, 0, 5], [0, 0, 1], [1, 0, 1]], 7.0),
            (2, [[0, 0, 4], [0, 0, 3], [0, 0, 2], [0, 0, 1]], 7.0),
        )
        for dim, rows, optimum in cases:
            initial, _, weights, cost = self._solve_direct(rows, dim, algorithm="greedy")
            self.assertEqual(_exhaustive_minimum(initial, weights, dim), optimum)
            self.assertGreaterEqual(cost, optimum - 1e-9)
            self.sections.setdefault("cases", []).append({"dim": dim, "cost": cost, "optimum": optimum})
        data = np.array([[0, 0, w] for w in (5, 4, 3, 2, 1)], dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "CAPACITY_EXCEEDED"):
            self._relevance("greedy").assign(data, 2)
        self.assertEqual(len(self.probe.native_calls), 3)
        for call in self.probe.native_calls:
            self.assertEqual(
                call["kwargs"],
                {"role": "param-relevance", "random_seed": 1, "allow_legacy_seed": False},
            )
        self.assertNotIn("asymmetric_greedy_search", sys.modules)

    @_optional_greedy
    def test_dift_g02_di_and_ft_with_real_greedy_backend(self):
        for build, dim, stem, weights, losers, optimum in (
                (_di, 4, "di_collide_10f", DI_WEIGHTS, 6, DI_MINIMUM_COST),
                (_ft, 3, "ft_spectrum_9f", FT_WEIGHTS, 4, FT_MINIMUM_COST)):
            model, _, _, cost = self._fit_pair(build, dim, stem, "greedy", weights, losers)
            self.assertGreaterEqual(cost, optimum - 1e-9)
            probe = _fixture(f"{stem}_probe.csv")
            folder = self.root / stem
            model.transform(probe, str(folder))
            self._check_exports(model, probe, folder)
        self.assertEqual(len(self.probe.native_calls), 2)
        for call, allow_legacy_seed in zip(self.probe.native_calls, (False, True)):
            self.assertEqual(
                call["kwargs"],
                {"role": "param-relevance", "random_seed": 1, "allow_legacy_seed": allow_legacy_seed},
            )
        self.assertNotIn("asymmetric_greedy_search", sys.modules)


if __name__ == "__main__":
    unittest.main()
