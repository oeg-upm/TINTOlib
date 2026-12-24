"""Focused synthetic verification suite for TINTO-RELOCATE-01 (TINTOlib v1.4.2, Core Profile R01-R09).

INACTIVE STATIC PREPARATION (R3) — NOT EXECUTED BY AGENT.
Designed to be invoked exclusively via the pinned macOS Terminal launcher
``RUN_TINTO_RELOCATE_01_MAC.sh`` (under coordinator GO) with ``python -I -B``
and isolated base (``0ad95f7f``) vs candidate staging repositories.

Scope:
- Core profile groups R01..R09 (CPython 3.14.10 Darwin arm64, 29 core packages,
  no ``asymmetric-greedy-search`` / ``numba`` / ``mpi4py``).
- Group R10 (live ``AsymmetricGreedySearch`` / ``numba``) is intentionally
  excluded from this core suite and remains under ``HOLD_GREEDY_PROFILE_PENDING``.
- Independent oracles:
  * OR-BASE: isolated subprocess against authenticated base staging repo ``0ad95f7f``
    with full imported module SHA-256 provenance verification and type-preserving
    canonical JSON serialization (preserving tuple vs list).
  * OR-E2: authenticated verbatim ``tinto_pca_relocator_referencia_E2_20261017.py`` (SHA verified).
  * OR-BF: independent exhaustive brute-force injective LSAP enumerator on tiny ``pixels=3`` grids.
  * OR-V04: authenticated verbatim ``tinto_pca_relocated_blur_adapter_r1.py`` (SHA verified).
  * OR-COORD: independent analytical pixel-to-coordinate raster oracle (exact for non-blur TINTO,
    analytical grouped avg/rev for DeepInsight/Fotomics).

RELOCATE-DEPRECATION-01 (``TestRelocateDeprecation01``, RELOC-DEPR-R01..R05):
- Constructor and unfitted-persistence checks of the DeepInsight / Fotomics
  migration ``FutureWarning``; no ``fit``, ``transform``, raster or solver call.
- OR-BASE175: isolated subprocess against the integrated base tree
  ``b226ac3032f6faaff5b5180b06854c30dabd19d8`` (``RELOCDEPR_BASE_REPO``).
- The R01 constructor expectations follow the new contract; the zero-warning
  (W-2) results recorded for R01..R10 on tree ``b226ac30`` remain historical.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import inspect
import itertools
import json
import math
import os
import pickle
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
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_support import without_size_notices  # noqa: E402
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.fotomics import Fotomics
from TINTOlib.paramImageMethod import ParamImageMethod
from TINTOlib.utils.relocate import _OMITTED_RELOCATE
from TINTOlib.tinto import TINTO
import TINTOlib.utils.constants as constants
from TINTOlib.utils.relocate import (
    _DEFAULT_ALGORITHM_OPT,
    normalize_param_relocate_and_opt,
    solve_tinto_e2_relocation,
)

EXPECTED_E2_ADAPTER_SHA256 = (
    "f88d8b9ffb33151812aee4a972fbf6c5da54695e5af4d7d91a7366baf7ea0e28"
)
EXPECTED_V04_BLUR_ADAPTER_SHA256 = (
    "ca38388305b8fa81b136cdce2ce2d824201c38eb6e6a21bdfd0cdee477abe1f3"
)

# Authenticated base 0ad95f7f module SHA-256 pins verified on every base subprocess call.
EXPECTED_BASE_MODULE_SHA256 = {
    "TINTOlib/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "TINTOlib/abstractImageMethod.py": "bf1dcccfbe4ebba4eb573b9731486fde02696dc3d495484d4398f6e7907dd796",
    "TINTOlib/mappingMethod.py": "d3e0403790c622b88e4f1adc60eeebe177249e6c13dad6508f68d47d1acc6186",
    "TINTOlib/tinto.py": "a786e2521eb0832f2f1e968951e02b6f98fde0af460cc4d9eac8d68b523456b2",
    "TINTOlib/paramImageMethod.py": "0f229ac0dc463dfa79ce555f4ee0183c97ea19fded9c8d2c59ad6751ac35c7df",
    "TINTOlib/deepInsight.py": "ac3f2ec52cac613103e2524932ed7afcfe5a3b1e90a852aa8ba96e9533cc993d",
    "TINTOlib/fotomics.py": "11d615dbfad348af73d6a3a369999cdc23f0317af99285303210324a2f208807",
    "TINTOlib/utils/assigner.py": "739882661a5212396ebdd75c3c1186fc3ab3674c5ee14dd4027f4c0252af930d",
    "TINTOlib/utils/constants.py": "a71e708368160be28c4f0fe06ddd31624bba9ad320549602e016993f033ad99e",
    "TINTOlib/utils/coordinates.py": "0348fd13094331f82f97a812410a42741983f32700d1c6f0ef8cb1736de60353",
    "TINTOlib/utils/image_io.py": "a11d82b8966e370dbfec1fea83083621afee1b822943858aa6ca40e1d98a78c0",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    contig = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contig.dtype).encode("ascii"))
    h.update(b"|")
    h.update(str(contig.shape).encode("ascii"))
    h.update(b"|")
    h.update(contig.tobytes())
    return h.hexdigest()


def _canonicalize_with_types(obj):
    """Canonical JSON-safe representation preserving Python tuple vs list distinctions."""
    if isinstance(obj, tuple):
        return {"__type__": "tuple", "items": [_canonicalize_with_types(x) for x in obj]}
    if isinstance(obj, list):
        return [_canonicalize_with_types(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _canonicalize_with_types(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


class _ParityEvidenceRecorder:
    """Incremental atomic compact JSON evidence recorder (survives partial test failures)."""

    def __init__(self, case_label: str, fallback_dir: Path):
        env_out = os.environ.get("RELOCATE01_PARITY_EVIDENCE_OUT", "").strip()
        self.path = Path(env_out) if env_out else (fallback_dir / f"{case_label}_evidence.json")
        self.data = {
            "schema": "TINTO_RELOCATE_01_PARITY_EVIDENCE_R3",
            "case_label": case_label,
            "sections": {},
            "discrepancies": [],
        }
        self._flush()

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def set_section(self, key: str, value) -> None:
        self.data["sections"][key] = value
        self._flush()

    def append_record(self, section: str, record: dict) -> None:
        self.data["sections"].setdefault(section, []).append(record)
        self._flush()

    def add_discrepancy(self, desc: dict) -> None:
        self.data["discrepancies"].append(desc)
        self._flush()


def _require_env_path(var_name: str) -> Path:
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        raise RuntimeError(
            f"Missing required environment variable {var_name}; "
            "run via the pinned GO launcher/driver."
        )
    return Path(raw).resolve(strict=True)


def _load_fixture(name: str) -> pd.DataFrame:
    fdir = _require_env_path("RELOCATE01_FIXTURES_DIR")
    p = fdir / name
    if not p.is_file():
        raise FileNotFoundError(f"Missing synthetic fixture: {p}")
    return pd.read_csv(p)


def _load_authenticated_module(file_path: Path, expected_sha256: str, mod_name: str):
    actual_sha = _sha256_file(file_path)
    if actual_sha != expected_sha256:
        raise RuntimeError(
            f"Reference SHA mismatch for {file_path.name}: {actual_sha} != {expected_sha256}"
        )
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create import spec for {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _decode_png(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im)


def _run_base_subprocess(
    script_code: str,
    payload: dict,
    *,
    required_modules: tuple[str, ...] = (
        "TINTOlib/__init__.py",
        "TINTOlib/abstractImageMethod.py",
        "TINTOlib/mappingMethod.py",
        "TINTOlib/tinto.py",
        "TINTOlib/paramImageMethod.py",
        "TINTOlib/deepInsight.py",
        "TINTOlib/fotomics.py",
        "TINTOlib/utils/assigner.py",
        "TINTOlib/utils/constants.py",
        "TINTOlib/utils/coordinates.py",
        "TINTOlib/utils/image_io.py",
    ),
) -> dict:
    """Run an isolated subprocess importing TINTOlib strictly from authenticated BASE_REPO.

    Verifies that every loaded ``TINTOlib*`` module resolves inside ``BASE_REPO``,
    verifies exact base ``0ad95f7f`` SHA-256 hashes for all required modules, and
    returns full module provenance under ``_base_provenance``.
    """
    base_repo = _require_env_path("RELOCATE01_BASE_REPO")
    wrapper = (
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        f"BASE_ROOT = Path({str(base_repo)!r}).resolve(strict=True)\n"
        "sys.path.insert(0, str(BASE_ROOT))\n"
        "import TINTOlib\n"
        "actual_root = Path(TINTOlib.__file__).resolve(strict=True).parent.parent\n"
        "if actual_root != BASE_ROOT:\n"
        "    raise RuntimeError(f'Base import origin mismatch: {actual_root}')\n"
        "def _canonicalize_with_types(obj):\n"
        "    if isinstance(obj, tuple):\n"
        "        return {'__type__': 'tuple', 'items': [_canonicalize_with_types(x) for x in obj]}\n"
        "    if isinstance(obj, list):\n"
        "        return [_canonicalize_with_types(x) for x in obj]\n"
        "    if isinstance(obj, dict):\n"
        "        return {str(k): _canonicalize_with_types(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}\n"
        "    if isinstance(obj, np.bool_):\n"
        "        return bool(obj)\n"
        "    if isinstance(obj, np.integer):\n"
        "        return int(obj)\n"
        "    if isinstance(obj, np.floating):\n"
        "        return float(obj)\n"
        "    return obj\n"
        "def _collect_base_provenance():\n"
        "    mods = {}\n"
        "    for mname, mod in sorted(sys.modules.items()):\n"
        "        if mname == 'TINTOlib' or mname.startswith('TINTOlib.'):\n"
        "            mfile = getattr(mod, '__file__', None)\n"
        "            if mfile:\n"
        "                rp = Path(mfile).resolve(strict=True)\n"
        "                rel = rp.relative_to(BASE_ROOT).as_posix()\n"
        "                mods[rel] = hashlib.sha256(rp.read_bytes()).hexdigest()\n"
        "    return {'base_repo': str(BASE_ROOT), 'modules': mods}\n"
        "PAYLOAD = json.loads(sys.argv[1])\n"
        + script_code
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", wrapper, json.dumps(payload)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Base oracle subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    result = json.loads(proc.stdout.strip())
    prov = result.get("_base_provenance")
    if not isinstance(prov, dict) or not isinstance(prov.get("modules"), dict):
        raise RuntimeError("Base subprocess output missing _base_provenance.modules")
    loaded_mods = prov["modules"]
    if "TINTOlib/utils/relocate.py" in loaded_mods:
        raise RuntimeError("Base subprocess unexpectedly imported TINTOlib/utils/relocate.py")
    for rel in required_modules:
        if rel not in loaded_mods:
            raise RuntimeError(f"Base subprocess did not report expected module {rel}")
        exp_sha = EXPECTED_BASE_MODULE_SHA256[rel]
        if loaded_mods[rel] != exp_sha:
            raise RuntimeError(
                f"Base subprocess module SHA mismatch for {rel}: {loaded_mods[rel]} != {exp_sha}"
            )
    return result


def _bruteforce_min_sqeuclidean(q: np.ndarray, pixels: int) -> tuple[float, np.ndarray]:
    """Independent exhaustive brute-force injective LSAP enumerator for tiny grids (F <= P)."""
    grid = np.array([(r, c) for r in range(pixels) for c in range(pixels)], dtype=np.float64)
    cost = cdist(q, grid, metric="sqeuclidean")
    n_f, n_p = cost.shape
    best_cost = math.inf
    best_cols = None
    row_range = np.arange(n_f)
    for perm in itertools.permutations(range(n_p), n_f):
        c_val = float(cost[row_range, perm].sum())
        if c_val < best_cost:
            best_cost = c_val
            best_cols = np.array(perm, dtype=np.int64)
    assert best_cols is not None
    return best_cost, grid[best_cols].astype(np.int64)


def _canonical_float_column_digest(column) -> bytes:
    """Independent restatement of the documented content key of one float64 TRAIN column."""
    values = np.array(column, dtype="<f8", copy=True)
    values[values == 0] = 0.0  # -0.0 and +0.0 are the same content
    header = b"TINTOlib.relocate.col/v1\0" + b"<f8" + b"\0ndim=1\0len=%d\0" % values.shape[0]
    return hashlib.sha256(header + values.tobytes()).digest()


def _optimal_assignment(cost) -> tuple:
    """Independent minimum of one rectangular assignment problem and whether another optimum exists."""
    rows, cols = linear_sum_assignment(cost)
    best = float(cost[rows, cols].sum())
    unique = True
    for r, c in zip(rows, cols):
        forbidden = np.array(cost, dtype=np.float64, copy=True)
        forbidden[r, c] = np.inf
        try:
            alt_rows, alt_cols = linear_sum_assignment(forbidden)
        except ValueError:
            continue
        if math.isclose(float(forbidden[alt_rows, alt_cols].sum()), best, rel_tol=1e-12, abs_tol=1e-12):
            unique = False
            break
    return best, unique


class _CountingStripColumnsNumpyTransformer:
    """Custom transformer returning a raw ndarray and counting transform() invocations."""

    def __init__(self):
        self.fit_calls = 0
        self.transform_calls = 0

    def fit(self, X, y=None):
        self.fit_calls += 1
        arr = np.asarray(X, dtype=np.float64)
        self._min = arr.min(axis=0)
        self._span = np.where((arr.max(axis=0) - self._min) == 0, 1.0, arr.max(axis=0) - self._min)
        return self

    def transform(self, X):
        self.transform_calls += 1
        arr = np.asarray(X, dtype=np.float64)
        return (arr - self._min) / self._span

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class _InjectInfTransformer:
    """Custom transformer injecting +inf into transformed output for non-finite rejection tests."""

    def fit_transform(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64).copy()
        arr[0, 0] = np.inf
        return arr

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64).copy()
        arr[0, 0] = np.inf
        return arr


_DEPR_HEAD = (
    "boolean 'relocate' and the 'algorithm_opt' parameter are deprecated as of "
    "TINTOlib 1.4.2 and kept only for temporary compatibility. "
    "The canonical API is relocate=None, 'lsa' or 'greedy'. "
)
_DEPR_GUIDANCE = {
    "use_lsa": "Use relocate='lsa' and omit algorithm_opt.",
    "use_greedy": "Use relocate='greedy' and omit algorithm_opt.",
    "keep_lsa": "Keep relocate='lsa' and remove algorithm_opt.",
    "keep_greedy": "Keep relocate='greedy' and remove algorithm_opt.",
    "use_none": "Use relocate=None explicitly and omit algorithm_opt. Since 1.4.3, omitting relocate as well applies 'lsa' when possible.",
    "independent": (
        "The legacy independent initial-assignment optimizer (algorithm_opt='greedy' "
        "without relocation) is retained for compatibility and has no universally "
        "equivalent canonical replacement. Do not switch to relocate='greedy' just to "
        "remove this warning: that enables additional relocation."
    ),
}

# DI/FT valid constructor rows: (kwargs, effective _relocate, effective _algorithm_opt, guidance).
# guidance None means a purely canonical call: no warning at all.
_DI_FT_VALID_ROWS = (
    ({}, None, "lsa", None),
    ({"relocate": None}, None, "lsa", None),
    ({"relocate": "lsa"}, "lsa", "lsa", None),
    ({"relocate": "greedy"}, "greedy", "greedy", None),
    ({"relocate": None, "algorithm_opt": "lsa"}, None, "lsa", "use_none"),
    ({"relocate": None, "algorithm_opt": "greedy"}, None, "greedy", "independent"),
    ({"relocate": False}, None, "lsa", "use_none"),
    ({"relocate": False, "algorithm_opt": "lsa"}, None, "lsa", "use_none"),
    ({"relocate": False, "algorithm_opt": "greedy"}, None, "greedy", "independent"),
    ({"relocate": True}, "lsa", "lsa", "use_lsa"),
    ({"relocate": True, "algorithm_opt": "lsa"}, "lsa", "lsa", "use_lsa"),
    ({"relocate": True, "algorithm_opt": "greedy"}, "greedy", "greedy", "use_greedy"),
    ({"relocate": "lsa", "algorithm_opt": "lsa"}, "lsa", "lsa", "keep_lsa"),
    ({"relocate": "greedy", "algorithm_opt": "greedy"}, "greedy", "greedy", "keep_greedy"),
)


def _depr_expected_warnings(cls_name, guidance):
    if guidance is None:
        return []
    return [(FutureWarning, f"{cls_name}: {_DEPR_HEAD}{_DEPR_GUIDANCE[guidance]}")]


def _depr_seen(caught):
    return [(w.category, str(w.message)) for w in without_size_notices(caught)]


# DI-FT-RELOCATE-FIX-01 (Option B): focal RELOC-R02 oracle for the three branches whose historical
# BASE layout was wrong. The expected values are copied from the authenticated DIFT-C16 evidence; the
# "base_*" values equal the records of the 0ad95f7f RELOC-R02 campaign. They only apply to the fixtures,
# recipes and core profile pinned here. Every other R02 row keeps exact parity with BASE.
_R02_OPTION_B_BRANCHES = (
    ("di_bin_true_lsa", "di_bin_canonical_lsa"),
    ("di_bin_true_lsa", "di_bin_legacy_true"),
    ("ft_bindig_true_lsa", "ft_bindig_canonical_lsa"),
)
_R02_OPTION_B_ORACLE = {
    "amendment": "DI-FT-RELOCATE-FIX-01 Option B",
    "authority": "DIFT-C16_evidence.json",
    "authority_sha256": "4e049228099169872a6f3c0deab9829f27aa5ee5e8f6fb7644d3b837a426365c",
    "authority_run_id": "TINTO_DI_FT_RELOCATE_FIX_01_GO_20261208_01",
    "historical_base_reference": "RELOC-R02_parity_evidence.json",
    "historical_base_reference_sha256": "1c6cc07805656d3ead8b8acad708ad4a86fbd4d4c295ef28c2749f1e67f76a4e",
}
_R02_OPTION_B_FIXTURE_SHA256 = {
    "synth_di_ft_10f_train.csv": "10d1d6f08cd5a655ebf1368d67d8ac6dc47e6229128528e1cffe0cd18c62f11f",
    "synth_di_ft_10f_probe.csv": "5de4f8cb56e92c4edcc7106d666d0bcae40a8d0e7eeace6ab50ec4b3aaeb3a2e",
}
_R02_OPTION_B_PROFILE = {
    # Prospective validation profile (CPython 3.14.11). The DIFT-C16 authority above was recorded on 3.14.10
    # and is not reclassified.
    "python": "3.14.11",
    "system": "Darwin",
    "machine": "arm64",
    "numpy": "2.5.5",
    "pandas": "2.3.3",
    "scipy": "1.18.1",
    "scikit-learn": "1.9.1",
    "matplotlib": "3.11.2",
    "pillow": "12.3.0",
}
_R02_LAYOUT_COLUMNS = ("row", "column", "row_start", "row_end", "col_start", "col_end")
_R02_OPTION_B_EXPECTED = {
    "di_bin_true_lsa": {
        "config": {
            "algorithm_opt": "lsa",
            "assignment_method": "bin",
            "class": "DeepInsight",
            "cmap": "gray",
            "format": "both",
            "group_method": "avg",
            "image_dim": 4,
            "png_clip": False,
            "problem": "classification",
            "random_seed": 1,
            "relocate": "lsa",
            "transformer": "MinMaxScaler",
            "zoom": 1,
        },
        "coordinate_columns": [
            "feature_index",
            "feature",
            "row",
            "column",
            "row_start",
            "row_end",
            "col_start",
            "col_end",
            "channel",
            "logical_height",
            "logical_width",
            "collision_group_size",
            "anchor_semantics",
        ],
        "coordinate_dtypes": [
            "int64",
            "object",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "object",
        ],
        "coordinates": {
            "anchor_semantics": [
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
            ],
            "channel": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "col_end": [4, 3, 2, 3, 1, 2, 3, 2, 3, 4],
            "col_start": [3, 2, 1, 2, 0, 1, 2, 1, 2, 3],
            "collision_group_size": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "column": [3, 2, 1, 2, 0, 1, 2, 1, 2, 3],
            "feature": ["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9"],
            "feature_index": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "logical_height": [4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
            "logical_width": [4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
            "row": [0, 0, 3, 3, 0, 0, 1, 2, 2, 1],
            "row_end": [1, 1, 4, 4, 1, 1, 2, 3, 3, 2],
            "row_start": [0, 0, 3, 3, 0, 0, 1, 2, 2, 1],
        },
        "spatial_metadata": {
            "anchor_count_semantics": "anchor_pixels_only_not_effective_background_or_blur_support",
            "blur_active": False,
            "blur_mode": "none",
            "blur_parameters": None,
            "blur_radius_logical": None,
            "blur_requested": False,
            "blur_support_semantics": "none",
            "causal_attribution_guaranteed": False,
            "collision_rule": "avg",
            "encoder": "DeepInsight",
            "exported_shape": {"__type__": "tuple", "items": [4, 4]},
            "family": "learned_feature_layout",
            "has_anchor_collisions": False,
            "invertibility_guaranteed": False,
            "layout_validity_scope": "valid_for_fit_schema_order_and_compatible_config_only",
            "logical_shape": {"__type__": "tuple", "items": [4, 4]},
            "n_anchor_pixels": 10,
            "n_features": 10,
            "n_non_anchor_pixels": 6,
            "npy_layout": "HW",
            "png_spatial_shape": {"__type__": "tuple", "items": [4, 4]},
            "schema_version": 1,
            "zoom": 1,
        },
        "csv_sha256": {
            "features_positions.csv": "a1574cbe00beb7183e35a69e263cda30cc0d0dcf718f4e1f819edd30f92223e8",
            "image_exports.csv": "10dcbc959eeec4bc7cf7d06630e5fea3ee6b39eed4e28d2d0208f10101fbb572",
            "classification.csv": "e07e594b53040eb248cc8eb15236780f750cc5b5cc2f74e86c94603169dea8fb",
        },
        "base_csv_sha256": {
            "features_positions.csv": "33bacaa8ccc56b988235b689c33740ff77fe141d4c54737e51435e69182cdd2b",
            "image_exports.csv": "10dcbc959eeec4bc7cf7d06630e5fea3ee6b39eed4e28d2d0208f10101fbb572",
            "classification.csv": "e07e594b53040eb248cc8eb15236780f750cc5b5cc2f74e86c94603169dea8fb",
        },
        "samples": [
            {
                "npy": "npy/00/000000.npy",
                "npy_dtype": "float64",
                "npy_shape": [4, 4],
                "npy_sha256": "1a6d5f957b6f6ac70ba0913bfa15fd6563352aaab0939e38228bb760d0b87756",
                "base_npy_sha256": "d46316d0b016da8ca58da123b5ecb95767f9dde0dfc82504ffdc3a3b558c9a0d",
                "png": "png/00/000000.png",
                "png_dtype": "uint8",
                "png_shape": [4, 4, 4],
                "png_sha256": "bf5224bd9f9e8476052e60ef8bafd0b02323a9ffbd9ead4558fdb4ed86803101",
                "base_png_sha256": "f3213bdea7252ddf2e2c673136bd31ddfd8c47e17c06ba7c6045c09af5dd8e7e",
            },
            {
                "npy": "npy/01/000001.npy",
                "npy_dtype": "float64",
                "npy_shape": [4, 4],
                "npy_sha256": "337aec9744f6b84b35fb5717f44be60a6a95478c540cfaee27930e4ea69cf214",
                "base_npy_sha256": "ae062f6d7f8eacc122e1b930c14eea35ac3046fe408bf1b9fe16a61ec6f90077",
                "png": "png/01/000001.png",
                "png_dtype": "uint8",
                "png_shape": [4, 4, 4],
                "png_sha256": "f2da3374cc538e40a6701ae0f19089678414dd69e461030078786db7134cde85",
                "base_png_sha256": "97364687621ae58a9f42b6a3c167f416b2ede004fa1384864794dd7a7b275447",
            },
            {
                "npy": "npy/00/000002.npy",
                "npy_dtype": "float64",
                "npy_shape": [4, 4],
                "npy_sha256": "5bc6a1c2225a55f2fdad2c892aa6062e733b328e778c7ea7d9283a199cfa46ed",
                "base_npy_sha256": "8a4e64c5648dc67cb0dd993b08251c64ff7b950451839f146a489435e1897f98",
                "png": "png/00/000002.png",
                "png_dtype": "uint8",
                "png_shape": [4, 4, 4],
                "png_sha256": "675fe1452018ad053179e2b9adf44e0ea250dffeb09d849f253806a4b3d23a07",
                "base_png_sha256": "246947f2a56798dea3c7f574d4103cd68d8b68e1d9735eed8b400c5960b1328a",
            },
            {
                "npy": "npy/01/000003.npy",
                "npy_dtype": "float64",
                "npy_shape": [4, 4],
                "npy_sha256": "ca584c1f78de3a129a2d23ffdf6ba20dbffe9c8338c008ac8fe65369f6b500e2",
                "base_npy_sha256": "c463be8b13c8152620e733527697fa1c0a4d96bd76d2d33c643f6c5ec964daf7",
                "png": "png/01/000003.png",
                "png_dtype": "uint8",
                "png_shape": [4, 4, 4],
                "png_sha256": "fd085b2762603bf89c48c778773956455a7a9c6ea172d3ac2cad0a71aff4d1e8",
                "base_png_sha256": "d3a66da0647ca30365a5a1fab03d017434c381eb46c5493d1bcf02dce2051225",
            },
        ],
    },
    "ft_bindig_true_lsa": {
        "config": {
            "algorithm_opt": "lsa",
            "assignment_method": "bin_digitize",
            "class": "Fotomics",
            "cmap": "gray",
            "format": "both",
            "group_method": "avg",
            "image_dim": 4,
            "png_clip": False,
            "problem": "classification",
            "random_seed": 1,
            "relocate": "lsa",
            "transformer": "LogScaler",
            "zoom": 1,
        },
        "coordinate_columns": [
            "feature_index",
            "feature",
            "row",
            "column",
            "row_start",
            "row_end",
            "col_start",
            "col_end",
            "channel",
            "logical_height",
            "logical_width",
            "collision_group_size",
            "anchor_semantics",
        ],
        "coordinate_dtypes": [
            "int64",
            "object",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "int64",
            "object",
        ],
        "coordinates": {
            "anchor_semantics": [
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
                "exact_pixel",
            ],
            "channel": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "col_end": [2, 2, 2, 1, 4, 3, 1, 3, 2, 1],
            "col_start": [1, 1, 1, 0, 3, 2, 0, 2, 1, 0],
            "collision_group_size": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "column": [1, 1, 1, 0, 3, 2, 0, 2, 1, 0],
            "feature": ["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9"],
            "feature_index": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "logical_height": [4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
            "logical_width": [4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
            "row": [3, 2, 1, 1, 0, 0, 0, 1, 0, 2],
            "row_end": [4, 3, 2, 2, 1, 1, 1, 2, 1, 3],
            "row_start": [3, 2, 1, 1, 0, 0, 0, 1, 0, 2],
        },
        "spatial_metadata": {
            "anchor_count_semantics": "anchor_pixels_only_not_effective_background_or_blur_support",
            "blur_active": False,
            "blur_mode": "none",
            "blur_parameters": None,
            "blur_radius_logical": None,
            "blur_requested": False,
            "blur_support_semantics": "none",
            "causal_attribution_guaranteed": False,
            "collision_rule": "avg",
            "encoder": "Fotomics",
            "exported_shape": {"__type__": "tuple", "items": [4, 4]},
            "family": "learned_feature_layout",
            "has_anchor_collisions": False,
            "invertibility_guaranteed": False,
            "layout_validity_scope": "valid_for_fit_schema_order_and_compatible_config_only",
            "logical_shape": {"__type__": "tuple", "items": [4, 4]},
            "n_anchor_pixels": 10,
            "n_features": 10,
            "n_non_anchor_pixels": 6,
            "npy_layout": "HW",
            "png_spatial_shape": {"__type__": "tuple", "items": [4, 4]},
            "schema_version": 1,
            "zoom": 1,
        },
        "csv_sha256": {
            "features_positions.csv": "824624e668133fdef4a48bab130b09fe5279310d5fdb686a1d714032503891b7",
            "image_exports.csv": "10dcbc959eeec4bc7cf7d06630e5fea3ee6b39eed4e28d2d0208f10101fbb572",
            "classification.csv": "e07e594b53040eb248cc8eb15236780f750cc5b5cc2f74e86c94603169dea8fb",
        },
        "base_csv_sha256": {
            "features_positions.csv": "55f581fd9f8d3dbbd1800f983e90bce1e26c01cb6a0d1c529318944d736a7d5a",
            "image_exports.csv": "10dcbc959eeec4bc7cf7d06630e5fea3ee6b39eed4e28d2d0208f10101fbb572",
            "classification.csv": "e07e594b53040eb248cc8eb15236780f750cc5b5cc2f74e86c94603169dea8fb",
        },
        "samples": [
            {
                "npy": "npy/00/000000.npy",
                "npy_dtype": "float64",
                "npy_shape": [4, 4],
                "npy_sha256": "c4eb7bb07a2fa10a539acf304ec52ff6f4220fe928dd81eda15fe302e4e90361",
                "base_npy_sha256": "f6707049d78191fde69c0924a5bb5afa6eec30bba96c4e596e38de50f18c1749",
                "png": "png/00/000000.png",
                "png_dtype": "uint8",
                "png_shape": [4, 4, 4],
                "png_sha256": "52dd157b2296c9b9197f4a1384bd00f636d4a85c9f0d44b932e99057b57a379d",
                "base_png_sha256": "4cf609bdbdd37e1c7763b308416caf05d65dec716de238a367ae44d603a3cf6f",
            },
            {
                "npy": "npy/01/000001.npy",
                "npy_dtype": "float64",
                "npy_shape": [4, 4],
                "npy_sha256": "16e44d6f9e07728316916f397e39aca990bfcf5d3153b8fd13b45fe2e97d9550",
                "base_npy_sha256": "782e5741bf3ca566a9c7f5f9640d5bbe671ffa9569e2697f15a0e4c1bfc427e8",
                "png": "png/01/000001.png",
                "png_dtype": "uint8",
                "png_shape": [4, 4, 4],
                "png_sha256": "3e0fc1212776bbbc20225950705ded42061fac95b0f51d95ebf4a75e2e5f73f0",
                "base_png_sha256": "9dbd7d689ee1e89e63e4e03e3a84b3623de1ae17b032be7820c9f250fe2363a2",
            },
            {
                "npy": "npy/00/000002.npy",
                "npy_dtype": "float64",
                "npy_shape": [4, 4],
                "npy_sha256": "0aaa13c5720602569935625018ad6a3fe2e2bbd9d66b6ee177eaea64564b2583",
                "base_npy_sha256": "f11ba688715ac842e73f3cedb85142620723520630cc582a91514006c3d1bd2d",
                "png": "png/00/000002.png",
                "png_dtype": "uint8",
                "png_shape": [4, 4, 4],
                "png_sha256": "507ccb7c226bda57e8755c20930501b94fb580eba1ece291dc3905cfbcbae149",
                "base_png_sha256": "24347340cf4bf0aee47e27b74225fe569dd75e7b01d3e912a0f970e7fd630ded",
            },
            {
                "npy": "npy/01/000003.npy",
                "npy_dtype": "float64",
                "npy_shape": [4, 4],
                "npy_sha256": "1bdb6b4ea7ff1b059c0adcb0a48f2af87a91cfb5eda79e41b3dc713e6481bc76",
                "base_npy_sha256": "f87efb72b13c86b912c42eda85fbe1e6d37847d8056b5e85e38299bf3e30fe65",
                "png": "png/01/000003.png",
                "png_dtype": "uint8",
                "png_shape": [4, 4, 4],
                "png_sha256": "aacea75b52b297062ab532921456a048dc3a461e03c1f97a9187286c0bbbc8cb",
                "base_png_sha256": "0670be2579efb8308d7a62d964254042a2b164bb3a085d738ff526eca44833d3",
            },
        ],
    },
}


def _r02_profile() -> dict:
    import platform
    from importlib import metadata

    found = {"python": platform.python_version(), "system": platform.system(), "machine": platform.machine()}
    for dist in _R02_OPTION_B_PROFILE:
        if dist not in found:
            found[dist] = metadata.version(dist)
    return found


def _r02_option_b_check(base_name, model, base_coords, fixtures_dir: Path, bd: Path, cd: Path) -> tuple:
    """Return (criteria checked, unmet criteria) of one affected branch; no unmet criterion means accepted."""
    expected = _R02_OPTION_B_EXPECTED[base_name]
    checked = []
    failures = []

    def need(criterion, want, got):
        checked.append(criterion)
        if want != got:
            failures.append({"criterion": criterion, "expected": want, "observed": got})

    need("fixture_sha256", _R02_OPTION_B_FIXTURE_SHA256,
         {name: _sha256_file(fixtures_dir / name) for name in _R02_OPTION_B_FIXTURE_SHA256})
    need("core_profile", _R02_OPTION_B_PROFILE, _r02_profile())
    need("effective_config", expected["config"], _canonicalize_with_types({
        "class": type(model).__name__, "relocate": model._relocate, "algorithm_opt": model._algorithm_opt,
        "assignment_method": model._assignment_method, "group_method": model._group_method,
        "image_dim": model._image_dim, "random_seed": model._random_seed, "problem": model.problem,
        "zoom": model.zoom, "format": model.format, "cmap": model.cmap, "png_clip": False if model.png_clip is None else model.png_clip,  # None is the former False
        "transformer": type(model.transformer).__name__,
    }))

    frame = model.coordinates_
    values = _canonicalize_with_types(frame.to_dict(orient="list"))
    need("coordinate_columns", expected["coordinate_columns"], list(frame.columns))
    need("coordinate_dtypes", expected["coordinate_dtypes"], [str(t) for t in frame.dtypes])
    need("coordinates", expected["coordinates"], values)
    need("coordinates_not_depending_on_layout_vs_base",
         {k: v for k, v in base_coords.items() if k not in _R02_LAYOUT_COLUMNS},
         {k: v for k, v in values.items() if k not in _R02_LAYOUT_COLUMNS})
    need("spatial_metadata", expected["spatial_metadata"], _canonicalize_with_types(model.spatial_metadata_))

    wanted_files = sorted(list(expected["csv_sha256"]) + [s[k] for s in expected["samples"] for k in ("npy", "png")])
    need("candidate_file_set", wanted_files, sorted(p.relative_to(cd).as_posix() for p in cd.rglob("*") if p.is_file()))
    for name in sorted(expected["csv_sha256"]):
        need(f"base_reference:{name}", expected["base_csv_sha256"][name], _sha256_file(bd / name))
        need(f"candidate:{name}", expected["csv_sha256"][name], _sha256_file(cd / name))
    for name in ("image_exports.csv", "classification.csv"):
        need(f"bytes_equal_to_base:{name}", True, (bd / name).read_bytes() == (cd / name).read_bytes())

    manifest = pd.read_csv(bd / "image_exports.csv")
    need("sample_routes", [[s["npy"], s["png"]] for s in expected["samples"]],
         [[str(row["npy"]), str(row["png"])] for _, row in manifest.iterrows()])
    for sample in expected["samples"]:
        for kind, load in (("npy", np.load), ("png", _decode_png)):
            rel = sample[kind]
            for side, folder, key in (("base_reference", bd, f"base_{kind}_sha256"),
                                      ("candidate", cd, f"{kind}_sha256")):
                array = load(folder / rel)
                need(f"{side}:{rel}:dtype_shape", [sample[f"{kind}_dtype"], sample[f"{kind}_shape"]],
                     [str(array.dtype), list(array.shape)])
                need(f"{side}:{rel}:content_sha256", sample[key], _sha256_array(array))
    return checked, failures


# Initial collision problem of the two affected roots, transcribed from the DIFT-C16 authority: anchor pixel and
# relevance of each feature, and the recorded optimum. Canonical content order (RELOCATE-TIE) may choose another
# member of the same optimum; only that case is accepted besides the exact historical Option B layout.
_R02_OPTION_B_PROBLEM = {
    "di_bin_true_lsa": {
        "anchors": [[0, 3], [0, 3], [3, 2], [3, 2], [0, 0], [0, 0], [1, 2], [2, 2], [2, 2], [1, 3]],
        "relevance": [1.1174846344490172, 1.1173435811769021, 1.3322565389111993, 1.3329696737903718, 2.0,
                      1.996684885362019, 1.0, 1.0809523904830824, 1.2910952964322682, 1.4161842158020157],
        "cost": 5.527237395933203,
    },
    "ft_bindig_true_lsa": {
        "anchors": [[3, 1], [2, 1], [1, 1], [1, 0], [0, 3], [1, 1], [0, 0], [1, 2], [1, 1], [2, 1]],
        "relevance": [1.1542132369368276, 1.078144406690497, 1.121697214359251, 1.076905433508725,
                      1.3263138822990233, 1.0, 1.3263138822990233, 1.076905433508725, 1.121697214359251,
                      1.078144406690497],
        "cost": 4.199841621049748,
    },
}


def _r02_layout_of(coordinates: dict) -> list:
    return [[int(r), int(c)] for r, c in zip(coordinates["row"], coordinates["column"])]


def _r02_relevance_optimum(anchors, weights, dim) -> tuple:
    """Independent optimum of the collision problem (one maximal keeper per pixel) and whether it is unique."""
    groups = {}
    for index, anchor in enumerate(anchors):
        groups.setdefault(tuple(anchor), []).append(index)
    keepers = set()
    tied_keepers = False
    for members in groups.values():
        top = max(weights[i] for i in members)
        best = [i for i in members if weights[i] == top]
        tied_keepers = tied_keepers or len(best) > 1
        keepers.add(best[0])  # which maximal member stays does not change the optimum
    losers = [i for i in range(len(anchors)) if i not in keepers]
    if not losers:
        return 0.0, not tied_keepers
    free = [(r, c) for r in range(dim) for c in range(dim) if (r, c) not in groups]
    cost = np.array([[weights[i] * (abs(anchors[i][0] - r) + abs(anchors[i][1] - c)) for r, c in free]
                     for i in losers], dtype=np.float64)
    best, unique = _optimal_assignment(cost)
    return best, unique and not tied_keepers


def _r02_log_scaled(train: pd.DataFrame, probe: pd.DataFrame) -> np.ndarray:
    """Restate the LogScaler recipe (the Fotomics default) from the TRAIN matrix, without the product class."""
    fit_values = np.asarray(train, dtype=np.float64)
    values = np.asarray(probe, dtype=np.float64)
    if not (np.isfinite(fit_values).all() and np.isfinite(values).all()):
        raise AssertionError("the LogScaler oracle is defined here for finite fixtures only")
    offset = np.abs(fit_values.min(axis=0))
    top = float(np.log(fit_values + offset + 1.0).max())
    if not top > 0.0:
        raise AssertionError("degenerate TRAIN matrix: the LogScaler global maximum is not positive")
    return np.clip(np.log(np.maximum(values + offset + 1.0, 1.0)) / top, 0.0, 1.0)


def _r02_option_b_tie_check(base_name, model, anchor_model, base_coords, fixtures_dir: Path, bd: Path, cd: Path,
                            train: pd.DataFrame, probe: pd.DataFrame) -> tuple:
    """Admissible-optimum check for an Option B branch whose layout differs from the historical one."""
    expected = _R02_OPTION_B_EXPECTED[base_name]
    problem = _R02_OPTION_B_PROBLEM[base_name]
    checked = []
    failures = []

    def need(criterion, want, got):
        checked.append(criterion)
        if want != got:
            failures.append({"criterion": criterion, "expected": want, "observed": got})

    need("fixture_sha256", _R02_OPTION_B_FIXTURE_SHA256,
         {name: _sha256_file(fixtures_dir / name) for name in _R02_OPTION_B_FIXTURE_SHA256})
    need("core_profile", _R02_OPTION_B_PROFILE, _r02_profile())
    need("effective_config", expected["config"], _canonicalize_with_types({
        "class": type(model).__name__, "relocate": model._relocate, "algorithm_opt": model._algorithm_opt,
        "assignment_method": model._assignment_method, "group_method": model._group_method,
        "image_dim": model._image_dim, "random_seed": model._random_seed, "problem": model.problem,
        "zoom": model.zoom, "format": model.format, "cmap": model.cmap, "png_clip": False if model.png_clip is None else model.png_clip,
        "transformer": type(model.transformer).__name__,
    }))

    frame = model.coordinates_
    values = _canonicalize_with_types(frame.to_dict(orient="list"))
    need("coordinate_columns", expected["coordinate_columns"], list(frame.columns))
    need("coordinate_dtypes", expected["coordinate_dtypes"], [str(t) for t in frame.dtypes])
    independent_of_layout = lambda table: {k: v for k, v in table.items() if k not in _R02_LAYOUT_COLUMNS}
    need("coordinates_not_depending_on_layout", independent_of_layout(expected["coordinates"]),
         independent_of_layout(values))
    need("coordinates_not_depending_on_layout_vs_base", independent_of_layout(base_coords),
         independent_of_layout(values))
    need("spatial_metadata", expected["spatial_metadata"], _canonicalize_with_types(model.spatial_metadata_))

    anchors = [[int(v) for v in row] for row in np.asarray(anchor_model._features_positions)]
    need("initial_anchors", problem["anchors"], anchors)
    relevance = np.asarray(model._features_relevance, dtype=np.float64).ravel()
    need("relevance", True, relevance.shape == (len(problem["relevance"]),) and bool(
        np.allclose(relevance, problem["relevance"], rtol=1e-12, atol=0.0)))

    dim = 4
    anchors, weights = problem["anchors"], problem["relevance"]
    layout = _r02_layout_of(values)
    optimum, unique = _r02_relevance_optimum(anchors, weights, dim)
    need("divergence_is_a_tie_between_optima", False, unique)
    need("layout_injective_in_grid", True, len(layout) == len(anchors)
         and len({tuple(p) for p in layout}) == len(layout)
         and all(0 <= r < dim and 0 <= c < dim for r, c in layout))
    occupied = {tuple(a) for a in anchors}
    kept = {}
    infeasible = []
    for index, (anchor, position) in enumerate(zip(anchors, layout)):
        if position == anchor:
            kept[tuple(anchor)] = index
        elif tuple(position) in occupied:
            infeasible.append(f"feature {index} moved to an initially occupied pixel")
    for anchor in sorted(occupied):
        top = max(w for a, w in zip(anchors, weights) if tuple(a) == anchor)
        if anchor not in kept or weights[kept[anchor]] != top:
            infeasible.append(f"pixel {anchor} does not keep a feature of maximal relevance")
    need("feasibility", [], infeasible)
    cost = sum(w * (abs(a[0] - p[0]) + abs(a[1] - p[1])) for a, p, w in zip(anchors, layout, weights))
    need("cost_is_independent_optimum", True, math.isclose(cost, optimum, rel_tol=1e-12, abs_tol=1e-12))
    need("cost_is_historical_optimum", True, math.isclose(cost, problem["cost"], rel_tol=1e-12, abs_tol=1e-12))

    wanted_files = sorted(list(expected["csv_sha256"]) + [s[k] for s in expected["samples"] for k in ("npy", "png")])
    need("candidate_file_set", wanted_files, sorted(p.relative_to(cd).as_posix() for p in cd.rglob("*") if p.is_file()))
    for name in sorted(expected["csv_sha256"]):
        need(f"base_reference:{name}", expected["base_csv_sha256"][name], _sha256_file(bd / name))
    for name in ("image_exports.csv", "classification.csv"):
        need(f"bytes_equal_to_base:{name}", True, (bd / name).read_bytes() == (cd / name).read_bytes())
    positions = pd.read_csv(cd / "features_positions.csv")
    need("features_positions_csv_layout", layout,
         _r02_layout_of({"row": positions["row"].tolist(), "column": positions["column"].tolist()}))

    manifest = pd.read_csv(bd / "image_exports.csv")
    need("sample_routes", [[s["npy"], s["png"]] for s in expected["samples"]],
         [[str(row["npy"]), str(row["png"])] for _, row in manifest.iterrows()])

    features, holdout = train.drop(columns=["target"]), probe.drop(columns=["target"])
    # Each class keeps its own default recipe; "effective_config" above checks the fitted class against it.
    recipe = expected["config"]["transformer"]
    need("oracle_recipe_known", True, recipe in ("LogScaler", "MinMaxScaler"))
    if recipe == "LogScaler":
        scaled = _r02_log_scaled(features, holdout)
    else:
        scaled = np.asarray(MinMaxScaler().fit(features).transform(holdout), dtype=np.float64)
    gray = matplotlib.colormaps["gray"]
    for i, sample in enumerate(expected["samples"]):
        for kind, load in (("npy", np.load), ("png", _decode_png)):
            reference = load(bd / sample[kind])
            need(f"base_reference:{sample[kind]}:content_sha256", sample[f"base_{kind}_sha256"], _sha256_array(reference))
        raster = np.zeros((dim, dim), dtype=np.float64)
        for feature, (r, c) in enumerate(layout):
            raster[r, c] = scaled[i, feature]
        array = np.load(cd / sample["npy"])
        need(f"candidate:{sample['npy']}:raster", True,
             str(array.dtype) == "float64" and array.shape == (dim, dim)
             and bool(np.allclose(array, raster, rtol=0.0, atol=1e-12)))
        rendered = gray(Normalize(vmin=float(array.min()), vmax=float(array.max()))(array), bytes=True)
        need(f"candidate:{sample['png']}:render_of_npy", True,
             bool(np.array_equal(_decode_png(cd / sample["png"]), rendered)))
    return checked, failures


class TestTintoRelocate01(unittest.TestCase):
    """Core profile synthetic test suite for TINTO-RELOCATE-01 (groups R01..R09)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tintolib_relocate01_")
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # R01: Exclusive canonical API, DI/FT 18-row transitional matrix, migration warnings, domain guards
    # ------------------------------------------------------------------
    def test_r01_unified_api_matrix_types_sentinel_and_domain_guards(self):
        ev = _ParityEvidenceRecorder("RELOC-R01", self.root)

        # 1. Inspect signatures: TINTO has kw-only relocate=None and NO algorithm_opt
        sig_tinto = inspect.signature(TINTO.__init__)
        self.assertIn("relocate", sig_tinto.parameters)
        self.assertEqual(sig_tinto.parameters["relocate"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(sig_tinto.parameters["relocate"].default, _OMITTED_RELOCATE)
        self.assertNotIn("algorithm_opt", sig_tinto.parameters)

        for cls in (ParamImageMethod, DeepInsight, Fotomics):
            sig = inspect.signature(cls.__init__)
            self.assertIs(sig.parameters["relocate"].default,
                          None if cls is ParamImageMethod else _OMITTED_RELOCATE)
            self.assertIs(sig.parameters["algorithm_opt"].default, _DEFAULT_ALGORITHM_OPT)

        # 2. TINTO canonical values accepted cleanly with zero warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t_none = TINTO()
            t_explicit_none = TINTO(relocate=None)
            t_lsa = TINTO(pixels=10, algorithm="PCA", blur=False, submatrix=True, relocate="lsa")
            t_greedy = TINTO(pixels=10, algorithm="PCA", blur=False, submatrix=True, relocate="greedy")
            t_blur_mean = TINTO(pixels=10, algorithm="PCA", blur=True, submatrix=True, distance=2, steps=2, option="mean", relocate="lsa")
            t_blur_max = TINTO(pixels=10, algorithm="PCA", blur=True, submatrix=True, distance=2, steps=2, option="maximum", relocate="lsa")
        self.assertEqual(len(without_size_notices(caught)), 0, f"Unexpected warnings on TINTO canonical calls: {caught}")
        self.assertIsNone(t_none.relocate)
        self.assertIsNone(t_none._relocate_fit_mode)
        self.assertIsNone(t_explicit_none.relocate)
        self.assertEqual(t_lsa.relocate, "lsa")
        self.assertIsNone(t_lsa._relocate_fit_mode)
        self.assertEqual(t_greedy.relocate, "greedy")
        self.assertEqual(t_blur_mean.relocate, "lsa")
        self.assertEqual(t_blur_max.relocate, "lsa")

        # 3. TINTO strictly rejects booleans (Python & numpy), ints 0/1, non-canonical strings, bad domains
        for bad_type in (False, True, np.bool_(False), np.bool_(True), 0, 1, np.int64(1), 1.0, []):
            with self.assertRaises(TypeError, msg=f"TINTO must reject {bad_type!r} with TypeError"):
                TINTO(relocate=bad_type)
        for bad_str in ("LSA", "Greedy", "none", "None", "true", "false", "", " lsa ", "unknown"):
            with self.assertRaises(ValueError, msg=f"TINTO must reject {bad_str!r} with ValueError"):
                TINTO(relocate=bad_str)
        # TINTO active-relocate domain restrictions (t-SNE, submatrix=False, pixels<2, bad blur params)
        with self.assertRaises(ValueError):
            TINTO(algorithm="t-SNE", relocate="lsa")
        with self.assertRaises(ValueError):
            TINTO(algorithm="t-SNE", relocate="greedy")
        with self.assertRaises(ValueError):
            TINTO(submatrix=False, relocate="lsa")
        with self.assertRaises(ValueError):
            TINTO(pixels=1, relocate="lsa")
        with self.assertRaises(TypeError):
            TINTO(pixels=True, relocate="lsa")
        with self.assertRaises(ValueError):
            TINTO(blur=True, distance=0, steps=2, relocate="lsa")
        with self.assertRaises(ValueError):
            TINTO(blur=True, distance=2, steps=0, relocate="lsa")
        with self.assertRaises(ValueError):
            TINTO(blur=True, amplification=0.0, relocate="lsa")
        with self.assertRaises(ValueError):
            TINTO(blur=True, option="invalid", relocate="lsa")
        # Legacy relocate=None keeps t-SNE and submatrix=False constructible
        self.assertIsNone(TINTO(algorithm="t-SNE", submatrix=False, relocate=None).relocate)

        # 4. Complete 18-row DI & Fotomics matrix (Rows 1-14 valid: 4 canonical rows silent,
        #    10 legacy rows with exactly one migration FutureWarning each; Rows 15-18 rejected)
        migration_warnings = 0
        for cls in (DeepInsight, Fotomics):
            for kw, exp_rel, exp_opt, guidance in _DI_FT_VALID_ROWS:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    inst = cls(image_dim=8, **kw)
                self.assertEqual(inst._relocate, exp_rel, f"{cls.__name__} {kw}")
                self.assertEqual(inst._algorithm_opt, exp_opt, f"{cls.__name__} {kw}")
                self.assertIsNot(inst._algorithm_opt, _DEFAULT_ALGORITHM_OPT)
                expected = _depr_expected_warnings(cls.__name__, guidance)
                self.assertEqual(_depr_seen(caught), expected, f"{cls.__name__} {kw}")
                migration_warnings += len(expected)

            with self.assertRaises(ValueError):
                cls(image_dim=8, relocate="lsa", algorithm_opt="greedy")
            with self.assertRaises(ValueError):
                cls(image_dim=8, relocate="greedy", algorithm_opt="lsa")
            for bad_rel in (0, 1, 2, np.int64(1), np.bool_(True), np.bool_(False), 1.0):
                with self.assertRaises(TypeError, msg=f"{cls.__name__} must reject relocate={bad_rel!r}"):
                    cls(image_dim=8, relocate=bad_rel)
            for bad_str in ("LSA", "Greedy", "none", "true", "", "opt"):
                with self.assertRaises(ValueError, msg=f"{cls.__name__} must reject relocate={bad_str!r}"):
                    cls(image_dim=8, relocate=bad_str)
            for bad_opt in (None, 0, True, "bad", "LSA", ""):
                with self.assertRaises(ValueError, msg=f"{cls.__name__} must reject algorithm_opt={bad_opt!r}"):
                    cls(image_dim=8, algorithm_opt=bad_opt)

        # 5. DeepInsight PCA restriction enforced AFTER normalization (blocks t-SNE & KPCA for 'lsa','greedy',True)
        for bad_rd in (constants.tsne_algorithm, constants.kpca_algorithm):
            for active_rel in ("lsa", "greedy", True):
                with self.assertRaises(TypeError):
                    DeepInsight(image_dim=6, algorithm_rd=bad_rd, relocate=active_rel)

        # Allowed KPCA + relocate=None + group_method='avg' fits cleanly; post-init mutation blocked
        df_tiny = _load_fixture("synth_tiny_5f_train.csv")
        di_kpca = DeepInsight(image_dim=4, algorithm_rd="KPCA", relocate=None, group_method="avg", random_seed=1)
        di_kpca.fit(df_tiny)
        self.assertTrue(di_kpca._fitted)

        di_mut = DeepInsight(image_dim=4, algorithm_rd="KPCA", relocate=None, group_method="avg", random_seed=1)
        di_mut._relocate = "lsa"
        with self.assertRaises(TypeError):
            di_mut.fit(df_tiny)

        # Verify canonical relocate=None with pixel_centroids_assigner sets internal LSA and fits cleanly
        di_cent = DeepInsight(image_dim=4, assignment_method=constants.pixel_centroids_assigner, relocate=None, random_seed=1)
        self.assertIsNone(di_cent._relocate)
        self.assertEqual(di_cent._algorithm_opt, "lsa")
        di_cent.fit(df_tiny)
        self.assertTrue(di_cent._fitted)

        ev.set_section("r01_summary", {
            "tinto_kwonly_relocate": True,
            "tinto_no_algorithm_opt": True,
            "di_ft_valid_rows_checked": len(_DI_FT_VALID_ROWS),
            "warnings_count": migration_warnings,
            "fits_completed": 2,
            "fits_expected_error": 1,
        })

    # ------------------------------------------------------------------
    # R02: Legacy parity and DI/FT equivalences vs independent BASE_REPO (0ad95f7f)
    # ------------------------------------------------------------------
    def test_r02_legacy_parity_and_di_ft_equivalences_vs_base_0ad95f7f(self):
        ev = _ParityEvidenceRecorder("RELOC-R02", self.root)
        df_30_tr = _load_fixture("synth_colliding_30f_train.csv")
        df_30_pr = _load_fixture("synth_colliding_30f_probe.csv")
        df_10_tr = _load_fixture("synth_di_ft_10f_train.csv")
        df_10_pr = _load_fixture("synth_di_ft_10f_probe.csv")

        fdir = _require_env_path("RELOCATE01_FIXTURES_DIR")
        base_out_root = self.root / "base_r02"
        cand_out_root = self.root / "cand_r02"
        base_out_root.mkdir()
        cand_out_root.mkdir()

        base_script = r"""
from pathlib import Path
import pandas as pd
from TINTOlib.tinto import TINTO
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.fotomics import Fotomics

fdir = Path(PAYLOAD["fdir"])
out_root = Path(PAYLOAD["out_root"])
df30_tr = pd.read_csv(fdir / "synth_colliding_30f_train.csv")
df30_pr = pd.read_csv(fdir / "synth_colliding_30f_probe.csv")
df10_tr = pd.read_csv(fdir / "synth_di_ft_10f_train.csv")
df10_pr = pd.read_csv(fdir / "synth_di_ft_10f_probe.csv")

specs = [
    ("tinto_default_noblur", lambda: TINTO(problem="classification", pixels=20, blur=False, submatrix=True, format="both", random_seed=1), df30_tr, df30_pr),
    ("tinto_blur_subm", lambda: TINTO(problem="classification", pixels=20, blur=True, submatrix=True, distance=2, steps=2, option="maximum", format="both", random_seed=1), df30_tr, df30_pr),
    ("tinto_nosubm", lambda: TINTO(problem="classification", pixels=20, blur=False, submatrix=False, train_m=True, format="both", random_seed=1), df30_tr, df30_pr),
    ("di_bin_false_avg", lambda: DeepInsight(4, "classification", None, False, "PCA", "bin", False, "lsa", "avg", 1, "both", "gray", 1), df10_tr, df10_pr),
    ("di_quantile_false_rev", lambda: DeepInsight(image_dim=4, problem="classification", assignment_method="quantile_transform", relocate=False, group_method="rev", format="both", random_seed=1), df10_tr, df10_pr),
    ("di_centroids_false_lsa", lambda: DeepInsight(image_dim=4, problem="classification", assignment_method="pixel_centroids_assigner", relocate=False, algorithm_opt="lsa", format="both", random_seed=1), df10_tr, df10_pr),
    ("di_bin_true_lsa", lambda: DeepInsight(image_dim=4, problem="classification", assignment_method="bin", relocate=True, algorithm_opt="lsa", format="both", random_seed=1), df10_tr, df10_pr),
    ("ft_bindig_false_avg", lambda: Fotomics(4, "classification", None, False, True, 10, 90, "zero", "bin_digitize", False, "lsa", "avg", 1, "both", "gray", 1), df10_tr, df10_pr),
    ("ft_centroids_false_rev", lambda: Fotomics(image_dim=4, problem="classification", assignment_method="pixel_centroids_assigner", relocate=False, algorithm_opt="lsa", group_method="rev", format="both", random_seed=1), df10_tr, df10_pr),
    ("ft_bindig_true_lsa", lambda: Fotomics(image_dim=4, problem="classification", assignment_method="bin_digitize", relocate=True, algorithm_opt="lsa", format="both", random_seed=1), df10_tr, df10_pr),
]

summary = {}
for name, factory, tr, pr in specs:
    m = factory()
    m.fit(tr)
    d = out_root / name
    m.transform(pr, str(d))
    summary[name] = {
        "coords": _canonicalize_with_types(m.coordinates_.to_dict(orient="list")),
        "meta_typed": _canonicalize_with_types(m.spatial_metadata_),
    }
print(json.dumps({"specs": summary, "_base_provenance": _collect_base_provenance()}))
"""
        base_result = _run_base_subprocess(
            base_script, {"fdir": str(fdir), "out_root": str(base_out_root)}
        )
        base_summary = base_result["specs"]
        ev.set_section("base_provenance", base_result["_base_provenance"])

        cand_specs = [
            ("tinto_default_noblur", "tinto_omitted", lambda: TINTO(problem="classification", pixels=20, blur=False, submatrix=True, format="both", random_seed=1, relocate=None), df_30_tr, df_30_pr),
            ("tinto_default_noblur", "tinto_explicit_none", lambda: TINTO(problem="classification", pixels=20, blur=False, submatrix=True, format="both", random_seed=1, relocate=None), df_30_tr, df_30_pr),
            ("tinto_blur_subm", "tinto_blur_none", lambda: TINTO(problem="classification", pixels=20, blur=True, submatrix=True, distance=2, steps=2, option="maximum", format="both", random_seed=1, relocate=None), df_30_tr, df_30_pr),
            ("tinto_nosubm", "tinto_nosubm_none", lambda: TINTO(problem="classification", pixels=20, blur=False, submatrix=False, train_m=True, format="both", random_seed=1, relocate=None), df_30_tr, df_30_pr),
            ("di_bin_false_avg", "di_pos_legacy_false", lambda: DeepInsight(4, "classification", None, False, "PCA", "bin", False, "lsa", "avg", 1, "both", "gray", 1), df_10_tr, df_10_pr),
            ("di_bin_false_avg", "di_canonical_none", lambda: DeepInsight(image_dim=4, problem="classification", transformer=None, verbose=False, algorithm_rd="PCA", assignment_method="bin", relocate=None, group_method="avg", zoom=1, format="both", cmap="gray", random_seed=1), df_10_tr, df_10_pr),
            ("di_quantile_false_rev", "di_quantile_none_rev", lambda: DeepInsight(image_dim=4, problem="classification", assignment_method="quantile_transform", relocate=None, group_method="rev", format="both", random_seed=1), df_10_tr, df_10_pr),
            ("di_centroids_false_lsa", "di_centroids_none_internal_lsa", lambda: DeepInsight(image_dim=4, problem="classification", assignment_method="pixel_centroids_assigner", relocate=None, format="both", random_seed=1), df_10_tr, df_10_pr),
            ("di_bin_true_lsa", "di_bin_canonical_lsa", lambda: DeepInsight(image_dim=4, problem="classification", assignment_method="bin", relocate="lsa", format="both", random_seed=1), df_10_tr, df_10_pr),
            ("di_bin_true_lsa", "di_bin_legacy_true", lambda: DeepInsight(image_dim=4, problem="classification", assignment_method="bin", relocate=True, format="both", random_seed=1), df_10_tr, df_10_pr),
            ("ft_bindig_false_avg", "ft_pos_legacy_false", lambda: Fotomics(4, "classification", None, False, True, 10, 90, "zero", "bin_digitize", False, "lsa", "avg", 1, "both", "gray", 1), df_10_tr, df_10_pr),
            ("ft_bindig_false_avg", "ft_canonical_none", lambda: Fotomics(image_dim=4, problem="classification", transformer=None, verbose=False, outliers=True, min_percentile=10, max_percentile=90, outliers_treatment="zero", assignment_method="bin_digitize", relocate=None, group_method="avg", zoom=1, format="both", cmap="gray", random_seed=1), df_10_tr, df_10_pr),
            ("ft_centroids_false_rev", "ft_centroids_none_internal_lsa", lambda: Fotomics(image_dim=4, problem="classification", assignment_method="pixel_centroids_assigner", relocate=None, group_method="rev", format="both", random_seed=1), df_10_tr, df_10_pr),
            ("ft_bindig_true_lsa", "ft_bindig_canonical_lsa", lambda: Fotomics(image_dim=4, problem="classification", assignment_method="bin_digitize", relocate="lsa", format="both", random_seed=1), df_10_tr, df_10_pr),
        ]

        option_b_evaluated = []
        for base_name, cand_name, factory, tr, pr in cand_specs:
            option_b = (base_name, cand_name) in _R02_OPTION_B_BRANCHES
            m = factory()
            m.fit(tr)
            cd = cand_out_root / cand_name
            m.transform(pr, str(cd))
            bd = base_out_root / base_name

            cand_coords = _canonicalize_with_types(m.coordinates_.to_dict(orient="list"))
            cand_meta_raw = m.spatial_metadata_
            cand_meta_typed = _canonicalize_with_types(cand_meta_raw)

            # Explicitly validate Python tuple schema on live candidate spatial_metadata_
            for shape_key in ("logical_shape", "exported_shape", "png_spatial_shape"):
                val = cand_meta_raw[shape_key]
                self.assertIsInstance(val, tuple, f"{cand_name}.{shape_key} must be Python tuple")
                self.assertEqual(len(val), 2)
                self.assertTrue(all(type(dim) is int for dim in val))

            coords_eq = cand_coords == base_summary[base_name]["coords"]
            meta_eq = cand_meta_typed == base_summary[base_name]["meta_typed"]

            csv_ev = {}
            csv_all_eq = True
            for csv_name in ("features_positions.csv", "image_exports.csv", "classification.csv"):
                b_bytes = (bd / csv_name).read_bytes()
                c_bytes = (cd / csv_name).read_bytes()
                eq = b_bytes == c_bytes
                csv_all_eq = csv_all_eq and eq
                csv_ev[csv_name] = {
                    "base_sha256": hashlib.sha256(b_bytes).hexdigest(),
                    "cand_sha256": hashlib.sha256(c_bytes).hexdigest(),
                    "bytes_equal": eq,
                }

            man = pd.read_csv(bd / "image_exports.csv")
            samples_ev = []
            samples_all_eq = True
            for s_idx, row in man.iterrows():
                b_npy_path = bd / row["npy"]
                c_npy_path = cd / row["npy"]
                b_png_path = bd / row["png"]
                c_png_path = cd / row["png"]

                b_npy = np.load(b_npy_path)
                c_npy = np.load(c_npy_path)
                npy_eq = (
                    c_npy.dtype == b_npy.dtype
                    and c_npy.shape == b_npy.shape
                    and bool(np.array_equal(c_npy, b_npy))
                )

                b_png = _decode_png(b_png_path)
                c_png = _decode_png(c_png_path)
                png_eq = (
                    c_png.dtype == b_png.dtype
                    and c_png.shape == b_png.shape
                    and bool(np.array_equal(c_png, b_png))
                )
                samples_all_eq = samples_all_eq and npy_eq and png_eq
                samples_ev.append({
                    "sample_idx": int(s_idx),
                    "npy_shape": list(c_npy.shape),
                    "npy_dtype": str(c_npy.dtype),
                    "npy_base_sha256": _sha256_array(b_npy),
                    "npy_cand_sha256": _sha256_array(c_npy),
                    "npy_file_base_sha256": _sha256_file(b_npy_path),
                    "npy_file_cand_sha256": _sha256_file(c_npy_path),
                    "npy_exact_equal": npy_eq,
                    "png_decoded_shape": list(c_png.shape),
                    "png_decoded_dtype": str(c_png.dtype),
                    "png_decoded_base_sha256": _sha256_array(b_png),
                    "png_decoded_cand_sha256": _sha256_array(c_png),
                    "png_file_base_sha256": _sha256_file(b_png_path),
                    "png_file_cand_sha256": _sha256_file(c_png_path),
                    "png_pixels_exact_equal": png_eq,
                })

            spec_rec = {
                "base_name": base_name,
                "cand_name": cand_name,
                "coords_exact_equal": coords_eq,
                "meta_typed_exact_equal": meta_eq,
                "csvs": csv_ev,
                "samples": samples_ev,
                "policy": "option_b_expected" if option_b else "exact_parity_vs_base",
            }
            ev.append_record("equivalences", spec_rec)
            if option_b:
                # Differences from BASE are intentional here; only unmet expectations are discrepancies.
                historical_layout = (_r02_layout_of(cand_coords)
                                     == _r02_layout_of(_R02_OPTION_B_EXPECTED[base_name]["coordinates"]))
                if historical_layout:
                    checked, failures = _r02_option_b_check(
                        base_name, m, base_summary[base_name]["coords"], fdir, bd, cd)
                else:
                    anchor_cls, method = ((DeepInsight, "bin") if base_name.startswith("di_")
                                          else (Fotomics, "bin_digitize"))
                    anchor_model = anchor_cls(image_dim=4, problem="classification", assignment_method=method,
                                              relocate=None, format="both", random_seed=1)
                    anchor_model.fit(tr)
                    checked, failures = _r02_option_b_tie_check(
                        base_name, m, anchor_model, base_summary[base_name]["coords"], fdir, bd, cd, tr, pr)
                ev.append_record("option_b_checks", {
                    "base_name": base_name,
                    "cand_name": cand_name,
                    "route": "historical_option_b_layout" if historical_layout else "tie_between_optima",
                    "oracle": _R02_OPTION_B_ORACLE,
                    "expected": _R02_OPTION_B_EXPECTED[base_name],
                    "criteria_checked": checked,
                    "intentional_changes_vs_base": {
                        "coordinates": not coords_eq,
                        "csvs": sorted(n for n, rec in csv_ev.items() if not rec["bytes_equal"]),
                        "npy_changed": sum(not rec["npy_exact_equal"] for rec in samples_ev),
                        "png_changed": sum(not rec["png_pixels_exact_equal"] for rec in samples_ev),
                    },
                    "unmet_criteria": failures,
                })
                if failures or not meta_eq:
                    ev.add_discrepancy({
                        "base_name": base_name,
                        "cand_name": cand_name,
                        "meta_eq": meta_eq,
                        "unmet_criteria": [f["criterion"] for f in failures],
                    })
                self.assertTrue(meta_eq, f"Typed spatial_metadata_ mismatch in {cand_name}")
                self.assertEqual(failures, [], f"Option B expectations not met in {cand_name}")
                option_b_evaluated.append((base_name, cand_name))
                continue
            if not (coords_eq and meta_eq and csv_all_eq and samples_all_eq):
                ev.add_discrepancy({
                    "base_name": base_name,
                    "cand_name": cand_name,
                    "coords_eq": coords_eq,
                    "meta_eq": meta_eq,
                    "csv_all_eq": csv_all_eq,
                    "samples_all_eq": samples_all_eq,
                })

            self.assertTrue(coords_eq, f"Coordinates mismatch in {cand_name}")
            self.assertTrue(meta_eq, f"Typed spatial_metadata_ mismatch in {cand_name}")
            self.assertTrue(csv_all_eq, f"CSV byte mismatch in {cand_name}")
            self.assertTrue(samples_all_eq, f"NPY/PNG mismatch in {cand_name}")
        self.assertEqual(tuple(option_b_evaluated), _R02_OPTION_B_BRANCHES)

    # ------------------------------------------------------------------
    # R03: TINTO E2 relocate='lsa' vs OR-BF + OR-E2 + ties + global singleton move
    # ------------------------------------------------------------------
    def test_r03_tinto_e2_lsa_oracles_bruteforce_ties_and_global_singleton(self):
        ev = _ParityEvidenceRecorder("RELOC-R03", self.root)
        refs_dir = _require_env_path("RELOCATE01_REFS_DIR")
        e2_path = refs_dir / "tinto_pca_relocator_referencia_E2_20261017.py"
        e2_mod = _load_authenticated_module(
            e2_path,
            EXPECTED_E2_ADAPTER_SHA256,
            "_auth_e2_ref_mod",
        )
        TintoPcaRelocator = e2_mod.TintoPcaRelocator

        # A. Tiny 5-feature grid (pixels=3, P=9, F=5): verify against BOTH OR-BF and OR-E2
        df5_tr = _load_fixture("synth_tiny_5f_train.csv")
        df5_pr = _load_fixture("synth_tiny_5f_probe.csv")
        m5 = TINTO(problem="classification", pixels=3, blur=False, submatrix=True, format="npy", random_seed=1, relocate="lsa")
        m5.fit(df5_tr)
        out5 = self.root / "r03_tiny5"
        m5.transform(df5_pr, str(out5))

        X5_tr_scaled = m5.transformer.transform(df5_tr.drop(columns=["target"]))
        e2_5 = TintoPcaRelocator(pixels=3, random_seed=1).fit(X5_tr_scaled)
        bf_cost, _bf_coords = _bruteforce_min_sqeuclidean(e2_5.continuous_coords_, pixels=3)

        self.assertTrue(np.array_equal(m5.pos_pixel_caract, e2_5.coords_))
        grid3 = np.array([(r, c) for r in range(3) for c in range(3)], dtype=np.float64)
        cand_flat_idx = m5.pos_pixel_caract[:, 0] * 3 + m5.pos_pixel_caract[:, 1]
        cand_cost = float(cdist(e2_5.continuous_coords_, grid3, metric="sqeuclidean")[np.arange(5), cand_flat_idx].sum())
        self.assertAlmostEqual(cand_cost, bf_cost, places=12)
        self.assertAlmostEqual(cand_cost, e2_5.assignment_cost_, places=12)
        ev.set_section("tiny5_oracles", {
            "e2_sha256": EXPECTED_E2_ADAPTER_SHA256,
            "coords_equal_e2": True,
            "cand_cost": cand_cost,
            "bf_cost": bf_cost,
            "e2_cost": float(e2_5.assignment_cost_),
            "abs_diff_vs_bf": abs(cand_cost - bf_cost),
        })

        # B. 30-feature colliding grid (pixels=20): confirm genuine native collisions resolved (U_native < 30 -> U=30)
        df30_tr = _load_fixture("synth_colliding_30f_train.csv")
        df30_pr = _load_fixture("synth_colliding_30f_probe.csv")
        m30_leg = TINTO(problem="classification", pixels=20, blur=False, submatrix=True, format="npy", random_seed=1, relocate=None)
        m30_leg.fit(df30_tr)
        u_native = int(m30_leg.spatial_metadata_["n_anchor_pixels"])
        self.assertTrue(m30_leg.spatial_metadata_["has_anchor_collisions"], "Fixture must genuinely have native collisions")
        self.assertLess(u_native, 30)

        m30 = TINTO(problem="classification", pixels=20, blur=False, submatrix=True, format="npy", random_seed=1, relocate="lsa")
        m30.fit(df30_tr)
        out30 = self.root / "r03_col30"
        m30.transform(df30_pr, str(out30))

        X30_tr_scaled = m30.transformer.transform(df30_tr.drop(columns=["target"]))
        X30_pr_scaled = m30.transformer.transform(df30_pr.drop(columns=["target"]))
        e2_30 = TintoPcaRelocator(pixels=20, random_seed=1).fit(X30_tr_scaled)
        e2_30_imgs = e2_30.transform(X30_pr_scaled)

        self.assertTrue(np.array_equal(m30.pos_pixel_caract, e2_30.coords_))
        self.assertEqual(len(np.unique(m30.pos_pixel_caract, axis=0)), 30)
        self.assertFalse(m30.error_pos)
        self.assertFalse(m30.spatial_metadata_["has_anchor_collisions"])
        self.assertEqual(m30.spatial_metadata_["collision_rule"], "none")
        csv30 = pd.read_csv(out30 / "classification.csv")
        col30_samples = []
        for idx in range(len(df30_pr)):
            npy_img = np.load(out30 / csv30.iloc[idx]["images"])
            eq_e2 = bool(np.array_equal(npy_img, e2_30_imgs[idx]))
            self.assertTrue(eq_e2, f"Raster diff vs E2 at sample {idx}")
            r = m30.pos_pixel_caract[:, 0]
            c = m30.pos_pixel_caract[:, 1]
            self.assertTrue(np.array_equal(npy_img[r, c], X30_pr_scaled[idx]))
            col30_samples.append({
                "sample_idx": idx,
                "npy_sha256": _sha256_array(npy_img),
                "e2_exact_equal": eq_e2,
            })
        ev.set_section("col30_collision_resolution", {
            "u_native_before_relocate": u_native,
            "u_after_relocate": 30,
            "coords_equal_e2": True,
            "samples": col30_samples,
        })

        # C. Exact ties & deterministic repeat across independent instances
        sym_vals = np.array([
            [1.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [1.0, -1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0, -1.0],
            [2.0, -2.0, 0.5, -0.5],
            [-0.5, 0.5, -2.0, 2.0],
        ], dtype=np.float64)
        df_sym = pd.DataFrame(sym_vals, columns=["s0", "s1", "s2", "s3"])
        m_tie_1 = TINTO(problem="unsupervised", transformer=None, pixels=3, blur=False, relocate="lsa", random_seed=1)
        m_tie_2 = TINTO(problem="unsupervised", transformer=None, pixels=3, blur=False, relocate="lsa", random_seed=1)
        m_tie_1.fit(df_sym)
        m_tie_2.fit(df_sym)
        self.assertTrue(np.array_equal(m_tie_1.pos_pixel_caract, m_tie_2.pos_pixel_caract))
        e2_sym = TintoPcaRelocator(pixels=3, random_seed=1).fit(sym_vals)
        # Intentional exact ties: the historical adapter solves in input column order and the product in
        # canonical content order, so their coordinates may differ. Both must reach the same global minimum.
        q_sym = np.asarray(e2_sym.continuous_coords_, dtype=np.float64)
        grid_sym = np.array([(r, c) for r in range(3) for c in range(3)], dtype=np.float64)
        cost_sym = cdist(q_sym, grid_sym, metric="sqeuclidean")
        sym_coords = np.asarray(m_tie_1.pos_pixel_caract)
        self.assertEqual(sym_coords.shape, (4, 2))
        self.assertTrue(np.issubdtype(sym_coords.dtype, np.integer))
        self.assertTrue(bool(((sym_coords >= 0) & (sym_coords < 3)).all()))
        self.assertEqual(len(np.unique(sym_coords, axis=0)), 4)
        sym_cost = float(cost_sym[np.arange(4), sym_coords[:, 0] * 3 + sym_coords[:, 1]].sum())
        bf_sym_cost, _ = _bruteforce_min_sqeuclidean(q_sym, pixels=3)
        self.assertAlmostEqual(sym_cost, bf_sym_cost, places=12)
        self.assertAlmostEqual(sym_cost, e2_sym.assignment_cost_, places=12)
        # Canonical identity, recomputed here from the documented contract: solver rows follow the SHA-256 of
        # each TRAIN column (header, little-endian float64 bytes, -0.0 as +0.0); the adapter geometry is reused.
        digests = [_canonical_float_column_digest(sym_vals[:, j]) for j in range(4)]
        self.assertEqual(len(set(digests)), 4)
        order = np.array(sorted(range(4), key=digests.__getitem__), dtype=np.int64)
        rows, cols = linear_sum_assignment(cost_sym[order])
        expected_sym = np.empty((4, 2), dtype=np.int64)
        expected_sym[order[rows]] = grid_sym[cols].astype(np.int64)
        self.assertTrue(np.array_equal(sym_coords, expected_sym))

        # D. Global LSAP vs singleton-fixed heuristic (pixels=2 full bijection F=4=P)
        cascade_X = np.array([
            [0.00, 0.02, 0.50, 1.00],
            [1.00, 0.98, 0.10, 0.00],
            [0.10, 0.12, 0.80, 0.95],
            [0.90, 0.88, 0.20, 0.05],
            [0.20, 0.22, 0.70, 0.90],
            [0.80, 0.78, 0.30, 0.10],
        ], dtype=np.float64)
        df_cas = pd.DataFrame(cascade_X, columns=["c0", "c1", "c2", "c3"])
        m_cas = TINTO(problem="unsupervised", transformer=None, pixels=2, blur=False, relocate="lsa", random_seed=1)
        m_cas.fit(df_cas)
        e2_cas = TintoPcaRelocator(pixels=2, random_seed=1).fit(cascade_X)
        bf_cas_cost, _ = _bruteforce_min_sqeuclidean(e2_cas.continuous_coords_, pixels=2)
        grid2 = np.array([(r, c) for r in range(2) for c in range(2)], dtype=np.float64)
        cas_flat = m_cas.pos_pixel_caract[:, 0] * 2 + m_cas.pos_pixel_caract[:, 1]
        cas_cost = float(cdist(e2_cas.continuous_coords_, grid2, metric="sqeuclidean")[np.arange(4), cas_flat].sum())
        self.assertTrue(np.array_equal(m_cas.pos_pixel_caract, e2_cas.coords_))
        self.assertAlmostEqual(cas_cost, bf_cas_cost, places=12)

        q_cascade = np.array([[0.05, 0.05], [0.20, 0.45], [0.45, 0.90], [0.90, 0.10]], dtype=np.float64)
        bf_q_cost, bf_q_coords = _bruteforce_min_sqeuclidean(q_cascade, pixels=2)
        fixed_singleton_coords = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], dtype=np.int64)
        fixed_cost = float(((q_cascade - fixed_singleton_coords) ** 2).sum())
        self.assertLess(bf_q_cost, fixed_cost - 0.1)
        self.assertFalse(np.array_equal(bf_q_coords[2], np.array([0, 1])))
        ev.set_section("ties_and_global_cascade", {
            "ties_deterministic_and_optimal": True,
            "ties_cost": sym_cost,
            "ties_bf_cost": bf_sym_cost,
            "ties_equal_e2_coords": bool(np.array_equal(sym_coords, e2_sym.coords_)),
            "cascade_cost": cas_cost,
            "cascade_bf_cost": bf_cas_cost,
            "analytical_global_lsap_cost": bf_q_cost,
            "analytical_fixed_singleton_cost": fixed_cost,
            "singleton_moved": True,
        })

    # ------------------------------------------------------------------
    # R04: Capacity boundaries (F<P, F==P, F>P), degenerate PCA, non-finite, DI centroids clustering
    # ------------------------------------------------------------------
    def test_r04_capacity_boundaries_degenerate_nonfinite_and_centroids_clustering(self):
        ev = _ParityEvidenceRecorder("RELOC-R04", self.root)
        df9_tr = _load_fixture("synth_exact_9f_train.csv")
        df9_pr = _load_fixture("synth_exact_9f_probe.csv")

        # 1. F < P (F=9, pixels=4, P=16) -> PASS
        m_lt = TINTO(problem="classification", pixels=4, blur=False, format="npy", random_seed=1, relocate="lsa")
        m_lt.fit(df9_tr)
        out_lt = self.root / "r04_lt"
        m_lt.transform(df9_pr, str(out_lt))
        self.assertEqual(m_lt.spatial_metadata_["n_anchor_pixels"], 9)
        self.assertEqual(m_lt.spatial_metadata_["n_non_anchor_pixels"], 7)

        # 2. F == P (F=9, pixels=3, P=9, exact bijection) -> PASS
        m_eq = TINTO(problem="classification", pixels=3, blur=False, format="npy", random_seed=1, relocate="lsa")
        m_eq.fit(df9_tr)
        out_eq = self.root / "r04_eq"
        m_eq.transform(df9_pr, str(out_eq))
        self.assertEqual(m_eq.spatial_metadata_["n_anchor_pixels"], 9)
        self.assertEqual(m_eq.spatial_metadata_["n_non_anchor_pixels"], 0)
        self.assertEqual(len(np.unique(m_eq.pos_pixel_caract, axis=0)), 9)

        # 3. F > P (F=9, pixels=2, P=4) -> ValueError CAPACITY_EXCEEDED and zero output dir/files in fit_transform
        m_gt = TINTO(problem="classification", pixels=2, blur=False, format="both", random_seed=1, relocate="lsa")
        out_gt = self.root / "r04_gt_must_not_exist"
        with self.assertRaisesRegex(ValueError, "CAPACITY_EXCEEDED"):
            m_gt.fit_transform(df9_tr, str(out_gt))
        self.assertFalse(out_gt.exists(), "Failed fit_transform must not create output directory")
        self.assertFalse(m_gt._fitted)

        # 4. Degenerate PCA (all features constant -> maxi==0 -> PCA_DEGENERATE)
        df_const = pd.DataFrame(np.ones((6, 4), dtype=np.float64), columns=["a", "b", "c", "d"])
        m_deg = TINTO(problem="unsupervised", transformer=None, pixels=3, blur=False, relocate="lsa")
        with self.assertRaisesRegex(ValueError, "PCA_DEGENERATE"):
            m_deg.fit(df_const)

        # 5. F < 2 -> ValueError
        df_1f = pd.DataFrame({"only_f": [0.1, 0.2, 0.3, 0.4]})
        m_1f = TINTO(problem="unsupervised", transformer=None, pixels=3, blur=False, relocate="lsa")
        with self.assertRaises(ValueError):
            m_1f.fit(df_1f)

        # 6. Duplicate feature column labels -> ValueError (blocked before transformer)
        df_dup = pd.DataFrame(np.arange(16, dtype=np.float64).reshape(4, 4), columns=["x", "x", "y", "z"])
        m_dup = TINTO(problem="unsupervised", transformer=None, pixels=3, blur=False, relocate="lsa")
        with self.assertRaises(ValueError):
            m_dup.fit(df_dup)

        # 7. Non-finite values injected post-transformer -> ValueError
        m_inf = TINTO(problem="classification", transformer=_InjectInfTransformer(), pixels=4, blur=False, relocate="lsa")
        with self.assertRaises(ValueError):
            m_inf.fit(df9_tr)

        # 8. DI pixel_centroids_assigner with F > P and relocate=None still clusters legitimately (G-1)
        df10_tr = _load_fixture("synth_di_ft_10f_train.csv")
        di_cluster = DeepInsight(
            image_dim=2,
            problem="classification",
            assignment_method=constants.pixel_centroids_assigner,
            relocate=None,
            random_seed=1,
        )
        di_cluster.fit(df10_tr)
        self.assertTrue(di_cluster._fitted)
        self.assertTrue(di_cluster.spatial_metadata_["has_anchor_collisions"])

        ev.set_section("r04_summary", {
            "f_lt_p_anchors": 9,
            "f_eq_p_bijection_anchors": 9,
            "f_gt_p_rejected_clean_dir": True,
            "pca_degenerate_rejected": True,
            "f_lt_2_rejected": True,
            "dup_cols_rejected": True,
            "nonfinite_rejected": True,
            "di_centroids_f_gt_p_clusters_g1": True,
        })

    # ------------------------------------------------------------------
    # R05: TINTO blur=True (submatrix=True, mean & maximum) with relocate='lsa' vs OR-V04
    # ------------------------------------------------------------------
    def test_r05_tinto_blur_submatrix_relocate_vs_v04_adapter(self):
        ev = _ParityEvidenceRecorder("RELOC-R05", self.root)
        refs_dir = _require_env_path("RELOCATE01_REFS_DIR")
        v04_mod = _load_authenticated_module(
            refs_dir / "tinto_pca_relocated_blur_adapter_r1.py",
            EXPECTED_V04_BLUR_ADAPTER_SHA256,
            "_auth_v04_blur_mod",
        )
        TintoPcaRelocatedBlurAdapter = v04_mod.TintoPcaRelocatedBlurAdapter

        df12_tr = _load_fixture("synth_blur_12f_train.csv")
        df12_pr = _load_fixture("synth_blur_12f_probe.csv")

        for opt, use_scaler in (("maximum", True), ("mean", True), ("maximum", False)):
            tr_obj = MinMaxScaler() if use_scaler else None
            m = TINTO(
                problem="classification",
                transformer=tr_obj,
                pixels=12,
                algorithm="PCA",
                blur=True,
                submatrix=True,
                distance=2,
                steps=2,
                amplification=np.pi,
                option=opt,
                format="npy",
                random_seed=1,
                relocate="lsa",
            )
            m.fit(df12_tr)
            out_dir = self.root / f"r05_blur_{opt}_{'scaled' if use_scaler else 'rawneg'}"
            m.transform(df12_pr, str(out_dir))

            X_tr_eff = m.transformer.transform(df12_tr.drop(columns=["target"])) if use_scaler else df12_tr.drop(columns=["target"]).to_numpy(dtype=np.float64)
            X_pr_eff = m.transformer.transform(df12_pr.drop(columns=["target"])) if use_scaler else df12_pr.drop(columns=["target"]).to_numpy(dtype=np.float64)
            v04 = TintoPcaRelocatedBlurAdapter(
                pixels=12,
                random_seed=1,
                distance=2.0,
                steps=2,
                option=opt,
                amplification=np.pi,
            ).fit(X_tr_eff)
            v04_imgs = v04.transform(X_pr_eff)

            # Canonical content order may pick another optimum when the assignment has ties. Exact parity with
            # the reference is required when its optimum is unique; otherwise the layout must be an optimum of the
            # same problem, and the reference convolution is then applied to that same layout.
            q_blur = np.asarray(v04.relocator.tinto_scaled_cont_, dtype=np.float64)
            grid_blur = np.array([(r, c) for r in range(12) for c in range(12)], dtype=np.float64)
            cost_blur = cdist(q_blur, grid_blur, metric="sqeuclidean")
            best_cost, unique_optimum = _optimal_assignment(cost_blur)
            layout = np.asarray(m.pos_pixel_caract)
            self.assertEqual(layout.shape, (12, 2))
            self.assertTrue(np.issubdtype(layout.dtype, np.integer))
            self.assertTrue(bool(((layout >= 0) & (layout < 12)).all()))
            self.assertEqual(len(np.unique(layout, axis=0)), 12)
            layout_cost = float(cost_blur[np.arange(12), layout[:, 0] * 12 + layout[:, 1]].sum())
            self.assertTrue(math.isclose(layout_cost, best_cost, rel_tol=1e-12, abs_tol=1e-12),
                            f"layout cost {layout_cost!r} != independent optimum {best_cost!r}")
            coords_eq = bool(np.array_equal(layout, v04.relocator.coords_))
            if unique_optimum:
                self.assertTrue(coords_eq)
            elif not coords_eq:
                v04.active_coords = [(int(r), int(c)) for r, c in layout]
                v04_imgs = v04.transform(X_pr_eff)
            meta = m.spatial_metadata_
            cdf = m.coordinates_
            self.assertFalse(meta["has_anchor_collisions"])
            self.assertEqual(meta["n_anchor_pixels"], 12)
            self.assertTrue(meta["blur_requested"])
            self.assertTrue(meta["blur_active"])
            self.assertEqual(meta["blur_mode"], "submatrix")
            self.assertEqual(meta["blur_radius_logical"], 4)
            self.assertEqual(meta["collision_rule"], f"blur_{opt}")
            self.assertTrue((cdf["anchor_semantics"] == "blur_anchor").all())
            self.assertIs(meta["invertibility_guaranteed"], False)

            csv_df = pd.read_csv(out_dir / "classification.csv")
            max_abs_diff = 0.0
            sample_stats = []
            for i in range(len(df12_pr)):
                arr = np.load(out_dir / csv_df.iloc[i]["images"])
                diff = float(np.max(np.abs(arr - v04_imgs[i])))
                max_abs_diff = max(max_abs_diff, diff)
                sample_stats.append({
                    "sample_idx": i,
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "max_abs_diff": diff,
                    "nonzero_pixels": int(np.count_nonzero(arr)),
                    "min_val": float(arr.min()),
                })
                np.testing.assert_allclose(arr, v04_imgs[i], atol=1e-12, rtol=0.0)
                if use_scaler:
                    self.assertGreater(int(np.count_nonzero(arr)), 12)
                else:
                    self.assertGreaterEqual(float(arr.min()), 0.0)
            ev.append_record("blur_configs", {
                "v04_sha256": EXPECTED_V04_BLUR_ADAPTER_SHA256,
                "option": opt,
                "use_scaler": use_scaler,
                "coords_exact_equal": coords_eq,
                "reference_optimum_unique": unique_optimum,
                "layout_cost": layout_cost,
                "independent_optimum": best_cost,
                "tolerance_policy": "atol=1e-12, rtol=0.0 (floating-point submatrix blur accumulation)",
                "max_abs_diff": max_abs_diff,
                "samples": sample_stats,
            })
            self.assertLessEqual(max_abs_diff, 1e-12)

    # ------------------------------------------------------------------
    # R06: Formats (PNG/NPY/BOTH), zoom, png_clip, COORD-API-01 (exact non-blur + grouped avg/rev), dual rollback
    # ------------------------------------------------------------------
    def test_r06_formats_coord_api_clipping_zoom_and_dual_rollback(self):
        ev = _ParityEvidenceRecorder("RELOC-R06", self.root)
        df5_tr = _load_fixture("synth_tiny_5f_train.csv")
        df5_pr = _load_fixture("synth_tiny_5f_probe.csv")

        # A. TINTO relocate='lsa', format='both', zoom=2, png_clip=(0, 1) -> EXACT non-blur OR-COORD check (np.array_equal)
        m_both = TINTO(
            problem="classification",
            pixels=6,
            blur=False,
            submatrix=True,
            zoom=2,
            format="both",
            png_clip=(0.0, 1.0),
            random_seed=1,
            relocate="lsa",
        )
        m_both.fit(df5_tr)
        out_both = self.root / "r06_tinto_both_z2"
        m_both.transform(df5_pr.iloc[:2], str(out_both))

        cdf = m_both.coordinates_
        meta = m_both.spatial_metadata_
        self.assertEqual(meta["logical_shape"], (6, 6))
        self.assertEqual(meta["exported_shape"], (12, 12))
        self.assertEqual(meta["collision_rule"], "none")
        self.assertFalse(meta["has_anchor_collisions"])
        self.assertIs(meta["invertibility_guaranteed"], False)
        self.assertIs(meta["causal_attribution_guaranteed"], False)
        self.assertTrue((cdf["anchor_semantics"] == "exact_pixel").all())

        fpos = pd.read_csv(out_both / "features_positions.csv")
        self.assertEqual(fpos["feature"].tolist(), cdf["feature"].tolist())
        self.assertEqual(fpos["row"].astype(int).tolist(), cdf["row"].tolist())
        self.assertEqual(fpos["column"].astype(int).tolist(), cdf["column"].tolist())

        man = pd.read_csv(out_both / "image_exports.csv")
        scaled_pr = np.asarray(m_both.transformer.transform(df5_pr.iloc[:2].drop(columns=["target"])), dtype=np.float64)
        for s_idx in range(2):
            npy = np.load(out_both / man.iloc[s_idx]["npy"])
            png = _decode_png(out_both / man.iloc[s_idx]["png"])
            self.assertEqual(npy.dtype, np.float64)
            self.assertEqual(npy.shape, (12, 12))
            self.assertEqual(png.shape[:2], (12, 12))
            # Build exact expected zoomed non-blur float64 raster (zero tolerance)
            expected_raster = np.zeros((12, 12), dtype=np.float64)
            for _, rec in cdf.iterrows():
                val = scaled_pr[s_idx, int(rec["feature_index"])]
                rs, re = int(rec["row_start"]), int(rec["row_end"])
                cs, ce = int(rec["col_start"]), int(rec["col_end"])
                expected_raster[rs:re, cs:ce] = val
            self.assertTrue(
                np.array_equal(npy, expected_raster),
                f"Non-blur TINTO NPY must match analytical float64 raster bit-for-bit (sample {s_idx})",
            )
            ev.append_record("tinto_nonblur_exact", {
                "sample_idx": s_idx,
                "npy_shape": list(npy.shape),
                "npy_dtype": str(npy.dtype),
                "png_shape": list(png.shape),
                "exact_bit_equal": True,
                "npy_sha256": _sha256_array(npy),
            })

        # Standalone png and npy formats
        for fmt in ("png", "npy"):
            m_f = TINTO(problem="classification", pixels=6, blur=False, format=fmt, random_seed=1, relocate="lsa")
            m_f.fit(df5_tr)
            od = self.root / f"r06_tinto_{fmt}"
            m_f.transform(df5_pr.iloc[:1], str(od))
            self.assertTrue((od / "features_positions.csv").is_file())
            self.assertTrue((od / "classification.csv").is_file())

        # B. DI & Fotomics OR-COORD check: both avg (relocate='lsa') AND rev (relocate=None with real collisions)
        df10_tr = _load_fixture("synth_di_ft_10f_train.csv")
        df10_pr = _load_fixture("synth_di_ft_10f_probe.csv")
        di_ft_cases = (
            ("di_lsa_avg", "avg", DeepInsight(image_dim=4, problem="classification", relocate="lsa", group_method="avg", zoom=2, format="both", png_clip="auto", random_seed=1)),
            ("ft_lsa_avg", "avg", Fotomics(image_dim=4, problem="classification", relocate="lsa", group_method="avg", zoom=2, format="both", png_clip="auto", random_seed=1)),
            ("di_none_rev", "rev", DeepInsight(image_dim=4, problem="classification", assignment_method="bin", relocate=None, group_method="rev", zoom=2, format="both", png_clip="auto", random_seed=1)),
            ("ft_none_rev", "rev", Fotomics(image_dim=4, problem="classification", assignment_method="bin_digitize", relocate=None, group_method="rev", zoom=2, format="both", png_clip="auto", random_seed=1)),
        )
        for label, gmode, inst in di_ft_cases:
            inst.fit(df10_tr)
            od = self.root / f"r06_{label}_both"
            inst.transform(df10_pr.iloc[:1], str(od))
            icdf = inst.coordinates_
            imeta = inst.spatial_metadata_
            self.assertEqual(imeta["exported_shape"], (8, 8))
            if gmode == "rev":
                self.assertTrue(imeta["has_anchor_collisions"], f"{label} must exercise grouped rev collisions")
            iman = pd.read_csv(od / "image_exports.csv")
            inpy = np.load(od / iman.iloc[0]["npy"])
            raw_scaled = inst.transformer.transform(df10_pr.iloc[:1].drop(columns=["target"]))
            s_arr = np.asarray(raw_scaled, dtype=np.float64)
            expected_img = np.zeros((8, 8), dtype=np.float64)
            rel_weights = None
            if gmode == "rev":
                rel_weights = np.asarray(inst._features_relevance, dtype=np.float64).reshape(-1)
            for (r, c), grp in icdf.groupby(["row", "column"]):
                fidxs = grp["feature_index"].tolist()
                if gmode == "avg":
                    exp_val = float(s_arr[0, fidxs[0]]) if len(fidxs) == 1 else float(np.mean(s_arr[0, fidxs]))
                else:
                    w = rel_weights[fidxs]
                    exp_val = float(np.sum(s_arr[0, fidxs] * w) / np.sum(w))
                expected_img[int(r) * 2:(int(r) + 1) * 2, int(c) * 2:(int(c) + 1) * 2] = exp_val
            max_diff = float(np.max(np.abs(inpy - expected_img)))
            np.testing.assert_allclose(inpy, expected_img, atol=1e-12, rtol=0.0)
            ev.append_record("di_ft_grouped_orcoord", {
                "label": label,
                "group_method": gmode,
                "has_anchor_collisions": bool(imeta["has_anchor_collisions"]),
                "max_abs_diff": max_diff,
                "tolerance_policy": "atol=1e-12, rtol=0.0 (grouped avg/rev floating arithmetic)",
            })

        # C. Transactional dual rollback on injected write failure during format='both'
        m_rb = TINTO(problem="classification", pixels=6, blur=False, format="both", random_seed=1, relocate="lsa")
        m_rb.fit(df5_tr)
        rb_dir = self.root / "r06_rollback_dir"
        orig_img_to_files = m_rb._img_to_files
        call_counter = {"n": 0}

        def _fail_on_second(img_mat, png_f, npy_f):
            call_counter["n"] += 1
            if call_counter["n"] == 2:
                raise OSError("Injected write failure for SEC-ROLLBACK-01 verification")
            return orig_img_to_files(img_mat, png_f, npy_f)

        with patch.object(m_rb, "_img_to_files", side_effect=_fail_on_second):
            with self.assertRaises(OSError):
                m_rb.transform(df5_pr.iloc[:3], str(rb_dir))
        self.assertFalse(rb_dir.exists(), "Dual export rollback must remove newly created dir on failure")
        ev.set_section("dual_rollback", {"rb_dir_removed": True})

    # ------------------------------------------------------------------
    # R07: Persistence, legacy 0ad95f7f migration, F01 state integrity, no-refit, COORD veto, raw schema guard
    # ------------------------------------------------------------------
    def test_r07_persistence_legacy_migration_no_refit_schema_and_isolation(self):
        ev = _ParityEvidenceRecorder("RELOC-R07", self.root)
        df5_tr = _load_fixture("synth_tiny_5f_train.csv")
        df5_pr = _load_fixture("synth_tiny_5f_probe.csv")
        df10_tr = _load_fixture("synth_di_ft_10f_train.csv")
        df10_pr = _load_fixture("synth_di_ft_10f_probe.csv")
        fdir = _require_env_path("RELOCATE01_FIXTURES_DIR")

        # 1. Generate authentic legacy 0ad95f7f pickles & baseline outputs via BASE_REPO subprocess
        leg_dir = self.root / "legacy_base_pickles"
        leg_dir.mkdir()
        base_pkl_script = r"""
from pathlib import Path
import pandas as pd
from TINTOlib.tinto import TINTO
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.fotomics import Fotomics

fdir = Path(PAYLOAD["fdir"])
ldir = Path(PAYLOAD["ldir"])
df5_tr = pd.read_csv(fdir / "synth_tiny_5f_train.csv")
df5_pr = pd.read_csv(fdir / "synth_tiny_5f_probe.csv")
df10_tr = pd.read_csv(fdir / "synth_di_ft_10f_train.csv")
df10_pr = pd.read_csv(fdir / "synth_di_ft_10f_probe.csv")

t_leg = TINTO(problem="classification", pixels=6, blur=False, format="npy", random_seed=1)
t_leg.fit(df5_tr)
t_leg.saveHyperparameters(str(ldir / "legacy_tinto.pkl"))
t_leg.transform(df5_pr.iloc[:2], str(ldir / "out_tinto"))

di_f = DeepInsight(image_dim=4, problem="classification", relocate=False, algorithm_opt="lsa", format="npy", random_seed=1)
di_f.fit(df10_tr)
di_f.saveHyperparameters(str(ldir / "legacy_di_false_lsa.pkl"))
di_f.transform(df10_pr.iloc[:2], str(ldir / "out_di_false"))

di_t = DeepInsight(image_dim=4, problem="classification", relocate=True, algorithm_opt="lsa", format="npy", random_seed=1)
di_t.fit(df10_tr)
di_t.saveHyperparameters(str(ldir / "legacy_di_true_lsa.pkl"))
di_t.transform(df10_pr.iloc[:2], str(ldir / "out_di_true"))

ft_t = Fotomics(image_dim=4, problem="classification", relocate=True, algorithm_opt="lsa", format="npy", random_seed=1)
ft_t.fit(df10_tr)
ft_t.saveHyperparameters(str(ldir / "legacy_ft_true_lsa.pkl"))
ft_t.transform(df10_pr.iloc[:2], str(ldir / "out_ft_true"))

di_fg = DeepInsight(image_dim=4, problem="classification", assignment_method="bin", relocate=False, algorithm_opt="greedy", format="npy", random_seed=1)
di_fg.fit(df10_tr)
di_fg.saveHyperparameters(str(ldir / "legacy_di_false_greedy.pkl"))

print(json.dumps({
    "tinto_coords": _canonicalize_with_types(t_leg.coordinates_.to_dict(orient="list")),
    "di_true_coords": _canonicalize_with_types(di_t.coordinates_.to_dict(orient="list")),
    "ft_true_coords": _canonicalize_with_types(ft_t.coordinates_.to_dict(orient="list")),
    "_base_provenance": _collect_base_provenance(),
}))
"""
        leg_info = _run_base_subprocess(base_pkl_script, {"fdir": str(fdir), "ldir": str(leg_dir)})
        ev.set_section("base_provenance", leg_info["_base_provenance"])

        # 2. Load legacy TINTO pickle into an ALREADY-FITTED TINTO(relocate='lsa') receiver -> resets BOTH relocate & _relocate_fit_mode!
        t_recv = TINTO(problem="classification", pixels=6, blur=False, format="npy", random_seed=1, relocate="lsa")
        t_recv.fit(df5_tr)
        self.assertEqual(t_recv.relocate, "lsa")
        self.assertEqual(t_recv._relocate_fit_mode, "lsa")
        with warnings.catch_warnings(record=True) as w_leg:
            warnings.simplefilter("always")
            t_recv.loadHyperparameters(str(leg_dir / "legacy_tinto.pkl"))
        self.assertEqual(len(w_leg), 0)
        self.assertIsNone(t_recv.relocate, "Legacy TINTO load must reset receiver relocate to None")
        self.assertIsNone(t_recv._relocate_fit_mode, "Legacy TINTO load must reset _relocate_fit_mode to None")
        self.assertEqual(_canonicalize_with_types(t_recv.coordinates_.to_dict(orient="list")), leg_info["tinto_coords"])
        out_t_reloaded = self.root / "r07_legacy_tinto_reloaded"
        t_recv.transform(df5_pr.iloc[:2], str(out_t_reloaded))
        for i in range(2):
            c_csv = pd.read_csv(out_t_reloaded / "classification.csv")
            b_csv = pd.read_csv(leg_dir / "out_tinto" / "classification.csv")
            self.assertTrue(
                np.array_equal(
                    np.load(out_t_reloaded / c_csv.iloc[i]["images"]),
                    np.load(leg_dir / "out_tinto" / b_csv.iloc[i]["images"]),
                )
            )

        # 3. Load legacy DI & Fotomics pickles (bool _relocate + _algorithm_opt) -> silent migration, zero warnings,
        #    and verify transformed NPY + CSV outputs match the 3 already-generated BASE outputs without refit/solver
        with warnings.catch_warnings(record=True) as w_di:
            warnings.simplefilter("always")
            di_r1 = DeepInsight(image_dim=4, relocate="greedy")
            di_r1.loadHyperparameters(str(leg_dir / "legacy_di_false_lsa.pkl"))
            self.assertIsNone(di_r1._relocate)
            self.assertEqual(di_r1._algorithm_opt, "lsa")

            di_r2 = DeepInsight(image_dim=4, relocate=None)
            di_r2.loadHyperparameters(str(leg_dir / "legacy_di_true_lsa.pkl"))
            self.assertEqual(di_r2._relocate, "lsa")
            self.assertEqual(di_r2._algorithm_opt, "lsa")
            self.assertEqual(_canonicalize_with_types(di_r2.coordinates_.to_dict(orient="list")), leg_info["di_true_coords"])

            di_r3 = DeepInsight(image_dim=4, relocate=None)
            di_r3.loadHyperparameters(str(leg_dir / "legacy_di_false_greedy.pkl"))
            self.assertIsNone(di_r3._relocate)
            self.assertEqual(di_r3._algorithm_opt, "greedy")

            ft_r1 = Fotomics(image_dim=4, relocate=None)
            ft_r1.loadHyperparameters(str(leg_dir / "legacy_ft_true_lsa.pkl"))
            self.assertEqual(ft_r1._relocate, "lsa")
            self.assertEqual(ft_r1._algorithm_opt, "lsa")
            self.assertEqual(_canonicalize_with_types(ft_r1.coordinates_.to_dict(orient="list")), leg_info["ft_true_coords"])
        self.assertEqual(len(without_size_notices(w_di)), 0, f"Legacy DI/FT load must emit zero warnings (W-2): {w_di}")

        # Verify loaded DI/FT receivers reproduce base NPY & CSV outputs bit-for-bit without refit or LSA dispatch
        legacy_di_ft_parity = []
        with patch("TINTOlib.utils.assigner.linear_sum_assignment", side_effect=AssertionError("Must not invoke LSA in transform")):
            for label, rec_inst, base_sub in (
                ("di_false_lsa", di_r1, "out_di_false"),
                ("di_true_lsa", di_r2, "out_di_true"),
                ("ft_true_lsa", ft_r1, "out_ft_true"),
            ):
                out_cand = self.root / f"r07_legacy_{label}_reloaded"
                rec_inst.transform(df10_pr.iloc[:2], str(out_cand))
                base_dir = leg_dir / base_sub
                csv_eq = {}
                for csv_nm in ("features_positions.csv", "classification.csv"):
                    c_b = (out_cand / csv_nm).read_bytes()
                    b_b = (base_dir / csv_nm).read_bytes()
                    self.assertEqual(c_b, b_b, f"Legacy reload CSV mismatch in {label}/{csv_nm}")
                    csv_eq[csv_nm] = hashlib.sha256(c_b).hexdigest()
                c_csv = pd.read_csv(out_cand / "classification.csv")
                b_csv = pd.read_csv(base_dir / "classification.csv")
                npy_hashes = []
                for idx in range(2):
                    c_arr = np.load(out_cand / c_csv.iloc[idx]["images"])
                    b_arr = np.load(base_dir / b_csv.iloc[idx]["images"])
                    self.assertTrue(np.array_equal(c_arr, b_arr), f"Legacy reload NPY mismatch in {label}[{idx}]")
                    npy_hashes.append(_sha256_array(c_arr))
                legacy_di_ft_parity.append({
                    "label": label,
                    "csv_sha256": csv_eq,
                    "npy_sha256": npy_hashes,
                    "exact_equal": True,
                })
        ev.set_section("legacy_di_ft_reload_parity", legacy_di_ft_parity)

        # 4. New 1.4.2 round-trip + strict no-refit during transform + instance isolation
        t_new = TINTO(problem="classification", pixels=6, blur=False, format="npy", random_seed=1, relocate="lsa")
        t_new.fit(df5_tr)
        self.assertEqual(t_new._relocate_fit_mode, "lsa")
        t_pkl = self.root / "new_tinto_lsa.pkl"
        t_new.saveHyperparameters(str(t_pkl))

        t_loaded = TINTO(problem="classification", pixels=6, blur=False, format="npy", random_seed=99, relocate=None)
        t_loaded.loadHyperparameters(str(t_pkl))
        self.assertEqual(t_loaded.relocate, "lsa")
        self.assertEqual(t_loaded._relocate_fit_mode, "lsa")
        self.assertTrue(np.array_equal(t_loaded.pos_pixel_caract, t_new.pos_pixel_caract))

        out_orig = self.root / "r07_new_orig"
        out_reld = self.root / "r07_new_reld"
        with patch("TINTOlib.tinto.solve_tinto_e2_relocation", side_effect=AssertionError("Must never refit in transform")):
            t_new.transform(df5_pr.iloc[:2], str(out_orig))
            t_loaded.transform(df5_pr.iloc[:2], str(out_reld))
        for i in range(2):
            o_csv = pd.read_csv(out_orig / "classification.csv")
            r_csv = pd.read_csv(out_reld / "classification.csv")
            self.assertTrue(
                np.array_equal(
                    np.load(out_orig / o_csv.iloc[i]["images"]),
                    np.load(out_reld / r_csv.iloc[i]["images"]),
                )
            )

        # Instance isolation: mutating one instance does not affect another
        t_iso_a = TINTO(problem="classification", pixels=6, blur=False, relocate="lsa")
        t_iso_b = TINTO(problem="classification", pixels=6, blur=False, relocate="lsa")
        t_iso_a.fit(df5_tr)
        t_iso_b.fit(df5_tr)
        t_iso_a.pos_pixel_caract[0, 0] = 5
        self.assertFalse(t_iso_a.pos_pixel_caract is t_iso_b.pos_pixel_caract)

        # 5. Persisted _coord_layout_available=False veto is strictly honored on reload (never healed)
        raw_t = pickle.loads(t_pkl.read_bytes())
        raw_t["_coord_layout_available"] = False
        veto_pkl = self.root / "veto_tinto.pkl"
        veto_pkl.write_bytes(pickle.dumps(raw_t))
        t_veto = TINTO(pixels=6, relocate=None)
        t_veto.loadHyperparameters(str(veto_pkl))
        with self.assertRaises(RuntimeError):
            _ = t_veto.coordinates_

        # 5b. Loading an UNFITTED active pickle onto an ALREADY-FITTED receiver leaves NO residual layout
        t_unfit = TINTO(problem="classification", pixels=6, blur=False, format="npy", relocate="lsa")
        unfit_pkl = self.root / "unfitted_active_tinto.pkl"
        t_unfit.saveHyperparameters(str(unfit_pkl))
        t_over = copy.deepcopy(t_new)
        t_over.loadHyperparameters(str(unfit_pkl))
        self.assertFalse(t_over._fitted)
        self.assertIsNone(t_over._relocate_fit_mode)
        self.assertFalse(t_over._coord_layout_available)
        self.assertIsNone(t_over.pos_pixel_caract)
        self.assertIsNone(t_over.m)
        self.assertIsNone(t_over._features_mapping)
        with self.assertRaises(RuntimeError):
            _ = t_over.coordinates_
        with self.assertRaises(RuntimeError):
            t_over.transform(df5_pr.iloc[:1], str(self.root / "r07_unfit_must_not_exist"))

        # 6. Pre-mutation failure on corrupt active pickles leaves already-fitted receiver untouched (F01)
        snap_coords = t_new.pos_pixel_caract.copy()

        def _make_float_fmap(d):
            fm = d["_features_mapping"].copy()
            fm["row"] = fm["row"].astype(np.float64)
            d["_features_mapping"] = fm

        corrupt_cases = (
            ("missing_alg", lambda d: d.pop("algorithm"), ValueError),
            ("bad_rel_type", lambda d: d.__setitem__("relocate", True), TypeError),
            ("dup_coords", lambda d: d.__setitem__("pos_pixel_caract", np.zeros_like(d["pos_pixel_caract"])), ValueError),
            ("missing_fitted", lambda d: d.pop("_fitted"), ValueError),
            ("malformed_fitted_int", lambda d: d.__setitem__("_fitted", 1), ValueError),
            ("malformed_fitted_str", lambda d: d.__setitem__("_fitted", "yes"), ValueError),
            ("malformed_fitted_none", lambda d: d.__setitem__("_fitted", None), ValueError),
            ("malformed_fitted_npbool", lambda d: d.__setitem__("_fitted", np.bool_(True)), ValueError),
            ("missing_fit_mode", lambda d: d.pop("_relocate_fit_mode"), ValueError),
            ("mismatched_fit_mode", lambda d: d.__setitem__("_relocate_fit_mode", "greedy"), ValueError),
            ("m_as_list", lambda d: d.__setitem__("m", d["m"].tolist()), ValueError),
            ("pos_as_list", lambda d: d.__setitem__("pos_pixel_caract", d["pos_pixel_caract"].tolist()), ValueError),
            ("float_mapping_row", _make_float_fmap, ValueError),
            ("missing_option", lambda d: d.pop("option"), ValueError),
            ("missing_train_m", lambda d: d.pop("train_m"), ValueError),
            # R3 F01-A residual: explicit pipeline/render fields & incoherent missing relocate
            ("missing_transformer", lambda d: d.pop("transformer"), ValueError),
            ("missing_relocate_with_active_marker", lambda d: d.pop("relocate"), ValueError),
            ("missing_problem", lambda d: d.pop("problem"), ValueError),
            ("missing_zoom", lambda d: d.pop("zoom"), ValueError),
            ("missing_format", lambda d: d.pop("format"), ValueError),
            ("missing_cmap", lambda d: d.pop("cmap"), ValueError),
            ("missing_png_clip", lambda d: d.pop("png_clip"), ValueError),
            # a boolean-schema state (earlier two fields) without its png_range
            ("missing_png_range", lambda d: d.__setitem__("png_clip", False), ValueError),
            ("bad_transformer_type", lambda d: d.__setitem__("transformer", 123), TypeError),
            ("bad_problem_value", lambda d: d.__setitem__("problem", "invalid_problem"), ValueError),
            ("bad_cmap_value", lambda d: d.__setitem__("cmap", "nonexistent_cmap_xyz"), ValueError),
            ("unfitted_with_active_fit_mode", lambda d: d.__setitem__("_fitted", False), ValueError),
        )
        missing_tr_pkl = None
        for bad_name, mutator, exc_cls in corrupt_cases:
            corrupt = copy.deepcopy(pickle.loads(t_pkl.read_bytes()))
            mutator(corrupt)
            cp = self.root / f"corrupt_{bad_name}.pkl"
            cp.write_bytes(pickle.dumps(corrupt))
            if bad_name == "missing_transformer":
                missing_tr_pkl = cp
            with self.assertRaises(exc_cls, msg=f"Expected {exc_cls.__name__} for corrupt pickle {bad_name}"):
                t_new.loadHyperparameters(str(cp))
            self.assertEqual(t_new.relocate, "lsa")
            self.assertEqual(t_new._relocate_fit_mode, "lsa")
            self.assertTrue(np.array_equal(t_new.pos_pixel_caract, snap_coords))

        # Corrupt DeepInsight pickle: t-SNE + active relocate in real mangled key _DeepInsight__algorithm_rd
        di_ok = DeepInsight(image_dim=4, problem="classification", relocate="lsa", random_seed=1)
        di_ok.fit(df10_tr)
        di_pkl = self.root / "di_ok.pkl"
        di_ok.saveHyperparameters(str(di_pkl))
        bad_di = pickle.loads(di_pkl.read_bytes())
        bad_di["_DeepInsight__algorithm_rd"] = constants.tsne_algorithm
        bad_di_pkl = self.root / "di_corrupt_tsne.pkl"
        bad_di_pkl.write_bytes(pickle.dumps(bad_di))
        with self.assertRaises(TypeError):
            di_ok.loadHyperparameters(str(bad_di_pkl))
        self.assertEqual(di_ok._relocate, "lsa")

        # 7. F01 post-fit selector mutation without refit blocked on BOTH transform() (pre-transformer) AND coordinates_
        tr_mut_lsa = _CountingStripColumnsNumpyTransformer()
        t_mut_lsa = TINTO(problem="classification", transformer=tr_mut_lsa, pixels=6, blur=False, format="npy", relocate="lsa")
        t_mut_lsa.fit(df5_tr)
        self.assertEqual(tr_mut_lsa.transform_calls, 1)  # from fit_transform inside MinMax/custom? fit() calls fit_transform() -> 1
        # Mutate lsa -> None
        t_mut_lsa.relocate = None
        with self.assertRaises(RuntimeError):
            _ = t_mut_lsa.coordinates_
        with self.assertRaises(RuntimeError):
            t_mut_lsa.transform(df5_pr.iloc[:1], str(self.root / "r07_mut_lsa_none"))
        self.assertEqual(tr_mut_lsa.transform_calls, 1, "transform() must reject mutated selector BEFORE transformer.transform")
        # Mutate lsa -> greedy (zero ASG import, blocked pre-transformer)
        t_mut_lsa.relocate = "greedy"
        with self.assertRaises(RuntimeError):
            _ = t_mut_lsa.coordinates_
        with self.assertRaises(ValueError):
            t_mut_lsa.transform(df5_pr.iloc[:1], str(self.root / "r07_mut_lsa_greedy"))
        self.assertEqual(tr_mut_lsa.transform_calls, 1)

        # Mutate legacy None -> lsa without refit
        tr_mut_none = _CountingStripColumnsNumpyTransformer()
        t_mut_none = TINTO(problem="classification", transformer=tr_mut_none, pixels=6, blur=False, format="npy", relocate=None)
        t_mut_none.fit(df5_tr)
        self.assertEqual(tr_mut_none.transform_calls, 1)
        t_mut_none.relocate = "lsa"
        with self.assertRaises(RuntimeError):
            _ = t_mut_none.coordinates_
        with self.assertRaises(ValueError):
            t_mut_none.transform(df5_pr.iloc[:1], str(self.root / "r07_mut_none_lsa"))
        self.assertEqual(tr_mut_none.transform_calls, 1)

        # In-memory state corruption consistency between load, transform(), and coordinates_
        t_inmem_list = copy.deepcopy(t_new)
        t_inmem_list.m = t_inmem_list.m.tolist()
        with self.assertRaises(RuntimeError):
            _ = t_inmem_list.coordinates_
        with self.assertRaises(ValueError):
            t_inmem_list.transform(df5_pr.iloc[:1], str(self.root / "r07_inmem_list"))

        t_inmem_flt = copy.deepcopy(t_new)
        t_inmem_flt._features_mapping = t_inmem_flt._features_mapping.copy()
        t_inmem_flt._features_mapping["row"] = t_inmem_flt._features_mapping["row"].astype(np.float64)
        with self.assertRaises(RuntimeError):
            _ = t_inmem_flt.coordinates_
        with self.assertRaises(ValueError):
            t_inmem_flt.transform(df5_pr.iloc[:1], str(self.root / "r07_inmem_flt"))

        # 8. Raw column-order & feature-count guards fire BEFORE transformer.transform() under active relocate,
        #    PLUS R3 F01-A explicit transformer=None reload vs missing-transformer rejection on distinct-scaler receiver
        for use_custom_tr in (False, True):
            tr_obj = _CountingStripColumnsNumpyTransformer() if use_custom_tr else None
            t_sc = TINTO(problem="classification", transformer=tr_obj, pixels=6, blur=False, format="npy", relocate="lsa")
            t_sc.fit(df5_tr)
            baseline_calls = tr_obj.transform_calls if tr_obj is not None else 0

            # Reordered columns rejected BEFORE transformer.transform!
            reordered_cols = ["f1", "f0", "f2", "f3", "f4", "target"]
            with self.assertRaises(ValueError):
                t_sc.transform(df5_pr[reordered_cols], str(self.root / f"r07_reord_{use_custom_tr}"))
            if tr_obj is not None:
                self.assertEqual(tr_obj.transform_calls, baseline_calls, "Reordered columns must fail BEFORE transformer.transform")

            # Wrong feature count rejected BEFORE transformer.transform!
            with self.assertRaises(ValueError):
                t_sc.transform(df5_pr[["f0", "f1", "f2", "target"]], str(self.root / f"r07_cnt_{use_custom_tr}"))
            if tr_obj is not None:
                self.assertEqual(tr_obj.transform_calls, baseline_calls, "Wrong column count must fail BEFORE transformer.transform")

            # Non-finite Inf in transform rejected before image creation!
            df_inf = df5_pr.copy()
            df_inf.iloc[0, 0] = np.inf
            with self.assertRaises(ValueError):
                t_sc.transform(df_inf, str(self.root / f"r07_inf_{use_custom_tr}"))

            if not use_custom_tr:
                # Explicit transformer=None in saved active pickle is legitimate and replaces MinMaxScaler on receiver
                none_tr_pkl = self.root / "active_explicit_none_transformer.pkl"
                t_sc.saveHyperparameters(str(none_tr_pkl))
                t_from_none = copy.deepcopy(t_new)  # receiver has fitted MinMaxScaler!
                self.assertIsNotNone(t_from_none.transformer)
                t_from_none.loadHyperparameters(str(none_tr_pkl))
                self.assertIsNone(t_from_none.transformer)
                self.assertTrue(t_from_none._fitted)
                self.assertEqual(t_from_none._relocate_fit_mode, "lsa")
                out_none_tr = self.root / "r07_explicit_none_tr_out"
                t_from_none.transform(df5_pr.iloc[:1], str(out_none_tr))
                c_none_csv = pd.read_csv(out_none_tr / "classification.csv")
                npy_none = np.load(out_none_tr / c_none_csv.iloc[0]["images"])
                r_n = t_from_none.pos_pixel_caract[:, 0]
                c_n = t_from_none.pos_pixel_caract[:, 1]
                raw_row0 = df5_pr.iloc[0].drop(labels=["target"]).to_numpy(dtype=np.float64)
                self.assertTrue(
                    np.array_equal(npy_none[r_n, c_n], raw_row0),
                    "Loaded explicit transformer=None must preserve raw values and NOT inherit receiver MinMaxScaler",
                )
            else:
                # Missing 'transformer' key rejected pre-mutation on receiver with distinct fitted custom scaler
                assert missing_tr_pkl is not None
                snap_sc_coords = t_sc.pos_pixel_caract.copy()
                with self.assertRaises(ValueError):
                    t_sc.loadHyperparameters(str(missing_tr_pkl))
                self.assertIs(t_sc.transformer, tr_obj)
                self.assertTrue(np.array_equal(t_sc.pos_pixel_caract, snap_sc_coords))

        # 9. R3 F01-B: active config coherence (train_m/option aligned across init/fit/transform/COORD)
        #    and coherent unfitted transitions after failed fit() / failed fit_transform() vs failed transform()
        with self.assertRaises(TypeError):
            TINTO(pixels=6, blur=False, train_m=1, relocate="lsa")
        with self.assertRaises(ValueError):
            TINTO(pixels=6, blur=False, option="bad_opt", relocate="lsa")
        # Legacy relocate=None preserves historical constructibility
        self.assertIsNone(TINTO(pixels=6, blur=False, option="bad_opt", relocate=None).relocate)

        t_bad_tm = TINTO(pixels=6, blur=False, relocate="lsa")
        t_bad_tm.train_m = 1
        with self.assertRaises(TypeError):
            t_bad_tm.fit(df5_tr)
        self.assertFalse(t_bad_tm._fitted)
        self.assertIsNone(t_bad_tm._relocate_fit_mode)

        t_bad_opt = TINTO(pixels=6, blur=False, relocate="lsa")
        t_bad_opt.option = "bad_opt"
        with self.assertRaises(ValueError):
            t_bad_opt.fit(df5_tr)
        self.assertFalse(t_bad_opt._fitted)
        self.assertIsNone(t_bad_opt._relocate_fit_mode)

        # Failed refit BEFORE _split_features_targets (_load_data raises FileNotFoundError) clears marker & layout
        t_fail_load = copy.deepcopy(t_new)
        with self.assertRaises(FileNotFoundError):
            t_fail_load.fit(str(self.root / "nonexistent_r3_input.csv"))
        self.assertFalse(t_fail_load._fitted)
        self.assertIsNone(t_fail_load._relocate_fit_mode)
        self.assertFalse(t_fail_load._coord_layout_available)
        self.assertIsNone(t_fail_load.pos_pixel_caract)
        fail_load_pkl = self.root / "failed_refit_pre_split.pkl"
        t_fail_load.saveHyperparameters(str(fail_load_pkl))
        t_reload_fl = copy.deepcopy(t_new)
        t_reload_fl.loadHyperparameters(str(fail_load_pkl))
        self.assertFalse(t_reload_fl._fitted)
        self.assertIsNone(t_reload_fl._relocate_fit_mode)
        self.assertIsNone(t_reload_fl.pos_pixel_caract)
        with self.assertRaises(RuntimeError):
            _ = t_reload_fl.coordinates_

        # Failed fit_transform() AFTER _fitAlg during export clears marker & layout and rolls back dual dir
        t_ft_fail = TINTO(problem="classification", pixels=6, blur=False, format="both", random_seed=1, relocate="lsa")
        out_ft_fail = self.root / "r07_ft_fail_after_fitalg"
        with patch.object(t_ft_fail, "_img_to_files", side_effect=OSError("Injected export failure after _fitAlg")):
            with self.assertRaises(OSError):
                t_ft_fail.fit_transform(df5_tr, str(out_ft_fail))
        self.assertFalse(out_ft_fail.exists())
        self.assertFalse(t_ft_fail._fitted)
        self.assertIsNone(t_ft_fail._relocate_fit_mode)
        self.assertFalse(t_ft_fail._coord_layout_available)
        self.assertIsNone(t_ft_fail.pos_pixel_caract)
        ft_fail_pkl = self.root / "failed_fit_transform_post_fitalg.pkl"
        t_ft_fail.saveHyperparameters(str(ft_fail_pkl))
        t_reload_ftf = copy.deepcopy(t_new)
        t_reload_ftf.loadHyperparameters(str(ft_fail_pkl))
        self.assertFalse(t_reload_ftf._fitted)
        self.assertIsNone(t_reload_ftf._relocate_fit_mode)
        self.assertIsNone(t_reload_ftf.pos_pixel_caract)
        with self.assertRaises(RuntimeError):
            _ = t_reload_ftf.coordinates_

        # Valid fitted receiver t_new remains completely intact after failed loads/transforms
        self.assertTrue(t_new._fitted)
        self.assertEqual(t_new._relocate_fit_mode, "lsa")
        self.assertEqual(len(t_new.coordinates_), 5)

        ev.set_section("r07_f01_negatives", {
            "corrupt_active_pickles_checked": [c[0] for c in corrupt_cases],
            "explicit_none_transformer_replaces_scaler": True,
            "missing_transformer_blocked_on_distinct_scaler_receiver": True,
            "unfitted_active_clears_fitted_receiver": True,
            "active_config_coherence_train_m_option_enforced": True,
            "failed_fit_pre_split_and_fit_transform_post_fitalg_clean_unfitted": True,
            "selector_mutations_blocked_pre_transformer": ["lsa->None", "lsa->greedy", "None->lsa"],
            "in_memory_corruption_unified_load_transform_coord": ["m_as_list", "float_mapping_row"],
            "raw_schema_guard_pre_transformer_verified": True,
        })

    # ------------------------------------------------------------------
    # R08: Optional [greedy] absence contract on core profile (explicit preconditions, lazy, zero fallback, persistence-only fixture)
    # ------------------------------------------------------------------
    def test_r08_optional_greedy_absence_lazy_import_and_prefitted_load(self):
        ev = _ParityEvidenceRecorder("RELOC-R08", self.root)
        self.assertIsNone(
            importlib.util.find_spec("numba"),
            "Core profile R08 requires the native greedy backend (Numba) to be absent",
        )

        df5_tr = _load_fixture("synth_tiny_5f_train.csv")
        df5_pr = _load_fixture("synth_tiny_5f_probe.csv")
        df10_tr = _load_fixture("synth_di_ft_10f_train.csv")

        # 1. TINTO relocate='greedy' raises ImportError with TINTOlib[greedy], zero fallback, zero output dir
        t_gr = TINTO(problem="classification", pixels=6, blur=False, format="both", random_seed=1, relocate="greedy")
        out_gr = self.root / "r08_tinto_greedy_must_not_exist"
        with patch("TINTOlib.utils.relocate.linear_sum_assignment", side_effect=AssertionError("Zero fallback to LSA permitted")):
            with self.assertRaisesRegex(ImportError, r"TINTOlib\[greedy\]"):
                t_gr.fit_transform(df5_tr, str(out_gr))
        self.assertFalse(out_gr.exists())
        self.assertFalse(t_gr._fitted)

        # 2. Explicit collision preconditions on df10_tr BEFORE testing DI/FT greedy ImportError
        di_base_col = DeepInsight(image_dim=4, problem="classification", assignment_method="bin", relocate=None, random_seed=1)
        di_base_col.fit(df10_tr)
        di_u_orig = int(di_base_col.spatial_metadata_["n_anchor_pixels"])
        self.assertTrue(di_base_col.spatial_metadata_["has_anchor_collisions"], "Precondition: df10_tr must collide in DI bin")
        self.assertLess(di_u_orig, 10)

        ft_base_col = Fotomics(image_dim=4, problem="classification", assignment_method="bin_digitize", relocate=None, random_seed=1)
        ft_base_col.fit(df10_tr)
        ft_u_orig = int(ft_base_col.spatial_metadata_["n_anchor_pixels"])
        self.assertTrue(ft_base_col.spatial_metadata_["has_anchor_collisions"], "Precondition: df10_tr must collide in Fotomics bin_digitize")
        self.assertLess(ft_u_orig, 10)

        di_gr_col = DeepInsight(image_dim=4, problem="classification", assignment_method="bin", relocate="greedy", random_seed=1)
        with self.assertRaisesRegex(ImportError, r"TINTOlib\[greedy\]"):
            di_gr_col.fit(df10_tr)

        ft_gr_col = Fotomics(image_dim=4, problem="classification", assignment_method="bin_digitize", relocate="greedy", random_seed=1)
        with self.assertRaisesRegex(ImportError, r"TINTOlib\[greedy\]"):
            ft_gr_col.fit(df10_tr)

        # 3. Explicit NO-collision precondition before the greedy bypass without Numba.
        t_grid = np.linspace(0.0, 1.0, 16)
        sep_arr = np.column_stack([
            t_grid,
            np.sin(2.0 * np.pi * t_grid),
            np.cos(3.0 * np.pi * t_grid),
            (t_grid - 0.5) ** 2,
        ])
        df_sep = pd.DataFrame(sep_arr, columns=["a", "b", "c", "d"])
        df_sep["target"] = [i % 2 for i in range(16)]

        di_base_sep = DeepInsight(image_dim=10, problem="classification", assignment_method="bin", relocate=None, random_seed=1)
        di_base_sep.fit(df_sep)
        self.assertFalse(di_base_sep.spatial_metadata_["has_anchor_collisions"], "Precondition: df_sep must have 0 DI bin collisions")
        self.assertEqual(di_base_sep.spatial_metadata_["n_anchor_pixels"], 4)

        ft_base_sep = Fotomics(image_dim=10, problem="classification", assignment_method="bin_digitize", relocate=None, random_seed=1)
        ft_base_sep.fit(df_sep)
        self.assertFalse(ft_base_sep.spatial_metadata_["has_anchor_collisions"], "Precondition: df_sep must have 0 Fotomics collisions")
        self.assertEqual(ft_base_sep.spatial_metadata_["n_anchor_pixels"], 4)

        di_lazy = DeepInsight(image_dim=10, problem="classification", assignment_method="bin", relocate="greedy", random_seed=1)
        di_lazy.fit(df_sep)
        self.assertTrue(di_lazy._fitted)
        self.assertFalse(di_lazy.spatial_metadata_["has_anchor_collisions"])

        ft_lazy = Fotomics(image_dim=10, problem="classification", assignment_method="bin_digitize", relocate="greedy", random_seed=1)
        ft_lazy.fit(df_sep)
        self.assertTrue(ft_lazy._fitted)
        self.assertFalse(ft_lazy.spatial_metadata_["has_anchor_collisions"])

        # 4. Transitional independent algorithm_opt='greedy' with relocate=None + pixel_centroids_assigner -> ImportError
        di_indep = DeepInsight(
            image_dim=4,
            problem="classification",
            assignment_method=constants.pixel_centroids_assigner,
            relocate=None,
            algorithm_opt="greedy",
            random_seed=1,
        )
        with self.assertRaisesRegex(ImportError, r"TINTOlib\[greedy\]"):
            di_indep.fit(df10_tr)

        # 5. Synthetic persistence-only fixture, without a live greedy fit.
        #    A coherent layout tagged greedy must load, transform and answer queries without Numba.
        t_seed = TINTO(problem="classification", pixels=6, blur=False, format="npy", random_seed=1, relocate="lsa")
        t_seed.fit(df5_tr)
        seed_pkl = self.root / "seed_lsa.pkl"
        t_seed.saveHyperparameters(str(seed_pkl))
        greedy_state = pickle.loads(seed_pkl.read_bytes())
        greedy_state["relocate"] = "greedy"
        greedy_state["_relocate_fit_mode"] = "greedy"
        greedy_pkl = self.root / "synthetic_persistence_only_greedy_fixture.pkl"
        greedy_pkl.write_bytes(pickle.dumps(greedy_state))

        t_g_load = TINTO(pixels=6, relocate=None)
        t_g_load.loadHyperparameters(str(greedy_pkl))
        self.assertEqual(t_g_load.relocate, "greedy")
        self.assertEqual(t_g_load._relocate_fit_mode, "greedy")
        out_g_load = self.root / "r08_prefitted_greedy_transform"
        t_g_load.transform(df5_pr.iloc[:2], str(out_g_load))
        self.assertTrue((out_g_load / "features_positions.csv").is_file())
        self.assertEqual(t_g_load.spatial_metadata_["collision_rule"], "none")

        ev.set_section("r08_greedy_absence", {
            "numba_absent_verified": True,
            "di_u_orig_on_df10_tr": di_u_orig,
            "ft_u_orig_on_df10_tr": ft_u_orig,
            "di_u_on_df_sep": 4,
            "ft_u_on_df_sep": 4,
            "lazy_no_collision_succeeded_without_numba": True,
            "persistence_fixture_kind": "synthetic_persistence_only_not_greedy_fit",
            "r10_status": "HOLD_GREEDY_PROFILE_PENDING_EXCLUDED",
        })

    # ------------------------------------------------------------------
    # R09: Targeted regressions (3 methods only: updated CLIP signature test + COORD T01 & T04 smoke)
    # ------------------------------------------------------------------
    def test_r09_targeted_regressions_clip_signature_and_coord_smoke(self):
        ev = _ParityEvidenceRecorder("RELOC-R09", self.root)
        cand_repo = _require_env_path("RELOCATE01_CANDIDATE_REPO")
        tests_dir = cand_repo / "tests"

        def _load_mod(stem: str):
            p = (tests_dir / f"{stem}.py").resolve(strict=True)
            spec = importlib.util.spec_from_file_location(f"_r09_reg_{stem}", str(p))
            assert spec is not None and spec.loader is not None
            m = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = m
            spec.loader.exec_module(m)
            return m, p

        clip_mod, clip_path = _load_mod("test_clip_01_bar_range_01")
        coord_mod, coord_path = _load_mod("test_coord_api_01")

        suite = unittest.TestSuite([
            clip_mod.TestClip01BarRange01("test_clip_01_t05_validation_custom_scaler_and_npy_guard"),
            coord_mod.TestCoordApi01("test_coord_api_t01_tinto_orientation_blur_zoom_and_collisions"),
            coord_mod.TestCoordApi01("test_coord_api_t04_deepinsight_and_fotomics_avg_rev_relocate_kpca"),
        ])
        res = unittest.TestResult()
        suite.run(res)
        ev.set_section("r09_targeted_regressions", {
            "clip_module_sha256": _sha256_file(clip_path),
            "coord_module_sha256": _sha256_file(coord_path),
            "tests_run": res.testsRun,
            "failures": len(res.failures),
            "errors": len(res.errors),
            "skipped": len(res.skipped),
        })
        self.assertEqual(res.testsRun, 3)
        self.assertEqual(len(res.failures), 0, f"Targeted regression failures: {res.failures}")
        self.assertEqual(len(res.errors), 0, f"Targeted regression errors: {res.errors}")
        self.assertEqual(len(res.skipped), 0, f"Targeted regression skips: {res.skipped}")


# ----------------------------------------------------------------------
# RELOCATE-DEPRECATION-01: constructor / unfitted-persistence checks only
# ----------------------------------------------------------------------
_DEPR_BASE_MODULE_SHA256 = {
    "TINTOlib/deepInsight.py": "e68a0228b6737133cfdc317c24f400d3cdc9367da769c1c105cd5e1ca38b9b4a",
    "TINTOlib/fotomics.py": "7120d7751849e5d9ab3fd23cbfe7725f7414803b9cbfe454da567363a94209e0",
    "TINTOlib/utils/relocate.py": "3029634b9c9510808cb310c35f5842611a5b781b0bab98f9bbd5c98690605d4a",
    "TINTOlib/paramImageMethod.py": "ec041d46d6e475145aebc0a00092d394931e8b5e0a7717ca178111da3cee3cf4",
}
_DEPR_MARKER = "boolean 'relocate' and the 'algorithm_opt' parameter are deprecated"
_DEPR_SUPERVISED_MESSAGE = "Problem type supervised will be deprecated. Instead use classification."

# Historical positional slots (they differ between the two classes).
_DEPR_SLOTS = {
    "DeepInsight": (
        "image_dim", "problem", "transformer", "verbose", "algorithm_rd", "assignment_method",
        "relocate", "algorithm_opt", "group_method", "zoom", "format", "cmap", "random_seed",
    ),
    "Fotomics": (
        "image_dim", "problem", "transformer", "verbose", "outliers", "min_percentile",
        "max_percentile", "outliers_treatment", "assignment_method",
        "relocate", "algorithm_opt", "group_method", "zoom", "format", "cmap", "random_seed",
    ),
}
_DEPR_PREFIX = {
    "DeepInsight": (8, "regression", "@default_transformer", False, "PCA", "bin"),
    "Fotomics": (8, "regression", "@default_transformer", False, True, 10, 90, "zero", "bin_digitize"),
}
_DEPR_SUFFIX = ("avg", 2, "npy", "viridis", 7)
# (values from the relocate slot on, effective _relocate, effective _algorithm_opt, guidance).
# One value: the call stops at ``relocate``. Two values: the full positional list follows.
_DEPR_POSITIONAL = (
    ((False,), None, "lsa", "use_none"),
    ((True,), "lsa", "lsa", "use_lsa"),
    (("greedy",), "greedy", "greedy", None),
    ((False, "lsa"), None, "lsa", "use_none"),
    ((None, "lsa"), None, "lsa", "use_none"),
    ((None, "greedy"), None, "greedy", "independent"),
    ((True, "greedy"), "greedy", "greedy", "use_greedy"),
    (("lsa", "lsa"), "lsa", "lsa", "keep_lsa"),
)

# The one PNG row of the negative table cannot be spelled alike in both APIs.
_DEPR_PNG_ROW = {"relocate": True, "png_clip": (1.0, 0.0)}
_DEPR_PNG_ROW_BASE = {"relocate": True, "png_range": [0, 1]}  # call frozen for the base tree
_DEPR_PNG_MESSAGE = ("Invalid png_clip bounds (1.0, 0.0): Bounds must be finite with finite (b - a) > 0; "
                     "got (1.0, 0.0)")
_DEPR_PNG_MESSAGE_BASE = ("png_range cannot be set when png_clip=False; "
                          "set png_clip=True to enable fixed-bounds PNG clipping.")

# (kwargs, exact exception type name). "@np_true"/"@np_false" decode to numpy booleans.
_DEPR_NEGATIVE_COMMON = (
    ({"relocate": "lsa", "algorithm_opt": "greedy"}, "ValueError"),
    ({"relocate": "greedy", "algorithm_opt": "lsa"}, "ValueError"),
    ({"relocate": 0}, "TypeError"),
    ({"relocate": 1, "algorithm_opt": "lsa"}, "TypeError"),
    ({"relocate": "@np_true"}, "TypeError"),
    ({"relocate": "@np_false", "algorithm_opt": "greedy"}, "TypeError"),
    ({"relocate": "LSA"}, "ValueError"),
    ({"relocate": True, "algorithm_opt": None}, "ValueError"),
    ({"relocate": True, "algorithm_opt": "bad"}, "ValueError"),
    ({"algorithm_opt": True}, "ValueError"),
    # Failures raised after the selectors have been accepted.
    ({"relocate": True, "assignment_method": "bad"}, "ValueError"),
    ({"relocate": True, "assignment_method": "relevance_assigner"}, "ValueError"),
    ({"relocate": True, "group_method": "bad"}, "ValueError"),
    ({"relocate": True, "problem": "bad"}, "ValueError"),
    ({"relocate": True, "format": "jpg"}, "ValueError"),
    ({"relocate": True, "cmap": "not_a_cmap"}, "Exception"),
    (_DEPR_PNG_ROW, "ValueError"),
    ({"relocate": False, "algorithm_opt": "lsa", "verbose": "yes"}, "TypeError"),
)
_DEPR_NEGATIVE_ONLY = {
    "DeepInsight": (
        ({"relocate": True, "algorithm_rd": "t-SNE"}, "TypeError"),
        ({"relocate": True, "algorithm_rd": "KPCA"}, "TypeError"),
        ({"algorithm_opt": "lsa", "algorithm_rd": "KPCA", "group_method": "rev"}, "TypeError"),
        ({"relocate": True, "algorithm_rd": "bad"}, "TypeError"),
    ),
    "Fotomics": (
        ({"relocate": True, "outliers_treatment": "bad"}, "ValueError"),
        ({"relocate": None, "algorithm_opt": "greedy", "outliers_treatment": "bad"}, "ValueError"),
    ),
}

# Executed verbatim by this module and by the isolated base subprocess.
_DEPR_ORACLE_SRC = r'''
import sys
import warnings

import numpy as np


def decode(value, class_name):
    if isinstance(value, str) and value == "@np_true":
        return np.bool_(True)
    if isinstance(value, str) and value == "@np_false":
        return np.bool_(False)
    if isinstance(value, str) and value == "@default_transformer":
        module = {"DeepInsight": "TINTOlib.deepInsight", "Fotomics": "TINTOlib.fotomics"}[class_name]
        return sys.modules[module]._DEFAULT_TRANSFORMER
    return value


def describe(value):
    """Type-preserving, identity-free description of a constructor state value."""
    if value is None or type(value) in (bool, int, float, str):
        return [type(value).__name__, repr(value)]
    if type(value) in (tuple, list):
        return [type(value).__name__, [describe(item) for item in value]]
    if type(value) is dict:
        return ["dict", {str(k): describe(value[k]) for k in sorted(value, key=str)}]
    return [
        "object",
        type(value).__module__ + "." + type(value).__qualname__,
        describe(dict(vars(value))),
    ]


def run_case(case, classes):
    name = case["cls"]
    args = [decode(v, name) for v in case.get("args", [])]
    kwargs = {k: decode(v, name) for k, v in case.get("kwargs", {}).items()}
    instance = error = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            instance = classes[name](*args, **kwargs)
        except Exception as exc:
            error = exc
    out = {"warnings": [[w.category.__name__, str(w.message)] for w in caught]}
    if error is None:
        out.update(ok=True, state=describe(dict(vars(instance))))
    else:
        out.update(ok=False, exc_type=type(error).__name__, exc_msg=str(error))
    return out


def guard_targets():
    """(owner, attribute, category) of every fit / transform / raster / solver entry point."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MinMaxScaler

    import TINTOlib.utils.assigner as assigner_module
    import TINTOlib.utils.relocate as relocate_module
    from TINTOlib.abstractImageMethod import AbstractImageMethod
    from TINTOlib.deepInsight import DeepInsight
    from TINTOlib.mappingMethod import MappingMethod
    from TINTOlib.paramImageMethod import ParamImageMethod
    from TINTOlib.utils.LogScaler import LogScaler

    targets = [
        (AbstractImageMethod, "fit", "fit"),
        (AbstractImageMethod, "fit_transform", "fit_transform"),
        (AbstractImageMethod, "transform", "transform"),
        (DeepInsight, "_fitAlg", "fit"),
        (ParamImageMethod, "_fitAlg", "fit"),
        (ParamImageMethod, "_mapping_features", "fit"),
        (ParamImageMethod, "_transformAlg", "transform"),
        (ParamImageMethod, "_create_images", "raster"),
        (MappingMethod, "_img_to_file", "raster"),
        (assigner_module.AssignerFactory, "get_assigner", "solver"),
        (assigner_module, "linear_sum_assignment", "solver"),
        (relocate_module, "linear_sum_assignment", "solver"),
    ]
    for owner in (MinMaxScaler, LogScaler, PCA):
        for attribute in ("fit", "fit_transform", "transform"):
            targets.append((owner, attribute, attribute))
    return targets


def blocked(counters, category):
    def _blocked(*args, **kwargs):
        counters[category] += 1
        raise AssertionError("RELOC-DEPR forbidden call: " + category)

    return _blocked
'''

_DEPR_BASE_MAIN = r'''
import hashlib
import json
from pathlib import Path

payload = json.loads(sys.stdin.read())
base = Path(payload["base"]).resolve(strict=True)
sys.path.insert(0, str(base))
import TINTOlib.utils.image_io  # lazily imported by constructors; load before recording
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.fotomics import Fotomics

counters = {k: 0 for k in ("fit", "fit_transform", "transform", "raster", "solver")}
for owner, attribute, category in guard_targets():
    setattr(owner, attribute, blocked(counters, category))
classes = {"DeepInsight": DeepInsight, "Fotomics": Fotomics}
results = [run_case(case, classes) for case in payload["cases"]]
modules = {}
for name, module in sorted(sys.modules.items()):
    if (name == "TINTOlib" or name.startswith("TINTOlib.")) and getattr(module, "__file__", None):
        path = Path(module.__file__).resolve(strict=True)
        modules[path.relative_to(base).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
print(json.dumps({
    "results": results,
    "forbidden_calls": counters,
    "optional_backends_loaded": [m for m in ("asymmetric_greedy_search", "numba") if m in sys.modules],
    "_base_provenance": {"base_repo": str(base), "modules": modules},
}))
'''

_DEPR_ORACLE = {}
exec(compile(_DEPR_ORACLE_SRC, "<reloc_depr_oracle>", "exec"), _DEPR_ORACLE)


def _depr_base_spelling(case):
    if case.get("kwargs") == dict(_DEPR_PNG_ROW, image_dim=8):
        return {"cls": case["cls"], "kwargs": dict(_DEPR_PNG_ROW_BASE, image_dim=8)}
    return case


def _depr_two_field_png_state(state):
    """Candidate constructor state in the base's two-field PNG schema; other shapes stay as they are."""
    fields = dict(state[1])
    if fields.get("png_clip") != ["NoneType", "None"] or "png_range" in fields:
        return state
    fields["png_clip"] = ["bool", "False"]
    fields["png_range"] = ["NoneType", "None"]
    return ["dict", fields]


def _depr_is_migration(message):
    return _DEPR_MARKER in str(message)


def _depr_differential_cases():
    """The 90 finite cases shared with the base oracle, with their expected guidance."""
    cases = []
    for name in ("DeepInsight", "Fotomics"):
        for kwargs, _rel, _opt, guidance in _DI_FT_VALID_ROWS:
            cases.append(({"cls": name, "kwargs": dict(kwargs, image_dim=8)}, guidance, None))
        for tail, _rel, _opt, guidance in _DEPR_POSITIONAL:
            args = list(_DEPR_PREFIX[name]) + list(tail)
            if len(tail) == 2:
                args += list(_DEPR_SUFFIX)
            cases.append(({"cls": name, "args": args}, guidance, None))
        for relocate in (None, False):
            kwargs = {
                "image_dim": 8,
                "assignment_method": "pixel_centroids_assigner",
                "relocate": relocate,
                "algorithm_opt": "greedy",
            }
            cases.append(({"cls": name, "kwargs": kwargs}, "independent", None))
        for kwargs, exc_name in _DEPR_NEGATIVE_COMMON + _DEPR_NEGATIVE_ONLY[name]:
            cases.append(({"cls": name, "kwargs": dict(kwargs, image_dim=8)}, None, exc_name))
    return cases


class TestRelocateDeprecation01(unittest.TestCase):
    """Constructor and unfitted-persistence checks of the DI/FT migration FutureWarning."""

    CLASSES = {"DeepInsight": DeepInsight, "Fotomics": Fotomics}

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tintolib_relocdepr01_")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.census = {
            "valid_constructions": 0,
            "expected_errors": 0,
            "migration_warnings": 0,
            "other_warnings": 0,
            "escalated_warnings": 0,
            "normalizer_calls": 0,
            "saves": 0,
            "loads": 0,
            "base_valid": 0,
            "base_errors": 0,
        }
        self.forbidden = {k: 0 for k in ("fit", "fit_transform", "transform", "raster", "solver")}
        for owner, attribute, category in _DEPR_ORACLE["guard_targets"]():
            patcher = patch.object(owner, attribute, _DEPR_ORACLE["blocked"](self.forbidden, category))
            patcher.start()
            self.addCleanup(patcher.stop)

    # -- helpers -------------------------------------------------------
    def _construct(self, cls, *args, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            instance = cls(*args, **kwargs)
        caught = without_size_notices(caught)
        migration = [w for w in caught if _depr_is_migration(w.message)]
        others = [w for w in caught if not _depr_is_migration(w.message)]
        self.census["valid_constructions"] += 1
        self.census["migration_warnings"] += len(migration)
        self.census["other_warnings"] += len(others)
        return instance, migration, others

    def _assert_state(self, instance, relocate, algorithm_opt, label):
        self.assertEqual(instance._relocate, relocate, label)
        self.assertIs(type(instance._relocate), type(relocate), label)
        self.assertEqual(instance._algorithm_opt, algorithm_opt, label)
        self.assertIs(type(instance._algorithm_opt), str, label)
        for value in vars(instance).values():
            self.assertIsNot(value, _DEFAULT_ALGORITHM_OPT, label)

    def _finish(self, case_label, extra=None):
        self.assertEqual(self.forbidden, {k: 0 for k in self.forbidden})
        self.assertNotIn("asymmetric_greedy_search", sys.modules)
        self.assertNotIn("numba", sys.modules)
        payload = {
            "schema": "TINTO_RELOCATE_DEPRECATION_01_EVIDENCE_V1",
            "case_label": case_label,
            "census": dict(self.census),
            "forbidden_calls": dict(self.forbidden),
            "sections": extra or {},
            "discrepancies": [],
        }
        env_out = os.environ.get("RELOCDEPR_EVIDENCE_OUT", "").strip()
        out = Path(env_out) if env_out else self.root / f"{case_label}_evidence.json"
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, out)

    # -- RELOC-DEPR-R01 ------------------------------------------------
    def test_depr_r01_keyword_matrix_messages_and_separation(self):
        for name, cls in self.CLASSES.items():
            canonical_keys = None
            for kwargs, relocate, algorithm_opt, guidance in _DI_FT_VALID_ROWS:
                label = f"{name} {kwargs}"
                instance, migration, others = self._construct(cls, image_dim=8, **kwargs)
                self._assert_state(instance, relocate, algorithm_opt, label)
                self.assertEqual(_depr_seen(migration), _depr_expected_warnings(name, guidance), label)
                self.assertEqual(_depr_seen(others), [], label)
                if canonical_keys is None:
                    canonical_keys = set(vars(instance))
                self.assertEqual(set(vars(instance)), canonical_keys, label)

            # A pre-existing, unrelated FutureWarning is neither suppressed nor merged.
            for kwargs, guidance in (({"relocate": True}, "use_lsa"), ({}, None)):
                _, migration, others = self._construct(cls, image_dim=8, problem="supervised", **kwargs)
                self.assertEqual(_depr_seen(migration), _depr_expected_warnings(name, guidance))
                self.assertEqual(_depr_seen(others), [(FutureWarning, _DEPR_SUPERVISED_MESSAGE)])

        for kwargs in (
            {},
            {"relocate": None},
            {"pixels": 10, "blur": False, "relocate": "lsa"},
            {"pixels": 10, "blur": False, "relocate": "greedy"},
        ):
            _, migration, others = self._construct(TINTO, **kwargs)
            self.assertEqual((migration, others), ([], []), f"TINTO {kwargs}")
        self._finish("RELOC-DEPR-R01")

    # -- RELOC-DEPR-R02 ------------------------------------------------
    def test_depr_r02_positional_independent_stacklevel_and_error_filter(self):
        for name, cls in self.CLASSES.items():
            slots = _DEPR_SLOTS[name]
            self.assertEqual(tuple(inspect.signature(cls.__init__).parameters)[1 : 1 + len(slots)], slots)
            for tail, relocate, algorithm_opt, guidance in _DEPR_POSITIONAL:
                raw = list(_DEPR_PREFIX[name]) + list(tail)
                if len(tail) == 2:
                    raw += list(_DEPR_SUFFIX)
                args = [_DEPR_ORACLE["decode"](v, name) for v in raw]
                label = f"{name} positional {tail}"
                by_position, warned_p, others_p = self._construct(cls, *args)
                by_keyword, warned_k, others_k = self._construct(cls, **dict(zip(slots, args)))
                for instance, migration in ((by_position, warned_p), (by_keyword, warned_k)):
                    self._assert_state(instance, relocate, algorithm_opt, label)
                    self.assertEqual(_depr_seen(migration), _depr_expected_warnings(name, guidance), label)
                self.assertEqual((others_p, others_k), ([], []), label)
                self.assertEqual(
                    _DEPR_ORACLE["describe"](dict(vars(by_position))),
                    _DEPR_ORACLE["describe"](dict(vars(by_keyword))),
                    label,
                )

            for relocate in (None, False):
                instance, migration, others = self._construct(
                    cls,
                    image_dim=8,
                    assignment_method=constants.pixel_centroids_assigner,
                    relocate=relocate,
                    algorithm_opt="greedy",
                )
                self._assert_state(instance, None, "greedy", f"{name} independent {relocate}")
                self.assertEqual(_depr_seen(migration), _depr_expected_warnings(name, "independent"))
                self.assertEqual(others, [])
                self.assertNotIn("Use relocate=", str(migration[0].message))
                self.assertNotIn("Keep relocate=", str(migration[0].message))

        # stacklevel=2: the warning is attributed to the caller's line, not to the package.
        here = inspect.currentframe().f_code.co_filename
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            di_line = inspect.currentframe().f_lineno + 1
            DeepInsight(image_dim=8, relocate=True)
            ft_line = inspect.currentframe().f_lineno + 1
            Fotomics(image_dim=8, relocate=True)
        caught = without_size_notices(caught)
        self.assertEqual([(w.filename, w.lineno) for w in caught], [(here, di_line), (here, ft_line)])
        self.census["valid_constructions"] += 2
        self.census["migration_warnings"] += len(caught)

        filters_before = list(warnings.filters)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            for name, cls in self.CLASSES.items():
                with self.assertRaises(FutureWarning) as raised:
                    cls(image_dim=8, relocate=True)
                self.assertTrue(_depr_is_migration(raised.exception))
                self.census["expected_errors"] += 1
                self.census["escalated_warnings"] += 1
                self.assertEqual(cls(image_size=(8, 8), relocate="lsa")._relocate, "lsa")
                self.census["valid_constructions"] += 1
        self.assertEqual(list(warnings.filters), filters_before)
        self._finish("RELOC-DEPR-R02")

    # -- RELOC-DEPR-R03 ------------------------------------------------
    def test_depr_r03_invalid_calls_fail_without_migration_warning(self):
        exception_types = {"ValueError": ValueError, "TypeError": TypeError, "Exception": Exception}
        negatives = []
        for name, cls in self.CLASSES.items():
            for kwargs, exc_name in _DEPR_NEGATIVE_COMMON + _DEPR_NEGATIVE_ONLY[name]:
                decoded = {k: _DEPR_ORACLE["decode"](v, name) for k, v in kwargs.items()}
                negatives.append((cls, dict(decoded, image_dim=8), exception_types[exc_name]))
        for bad in (True, False, np.bool_(True)):
            negatives.append((TINTO, {"relocate": bad}, TypeError))

        for cls, kwargs, expected_type in negatives:
            label = f"{cls.__name__} {kwargs}"
            error = None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    cls(**kwargs)
                except Exception as exc:
                    error = exc
            self.assertIs(type(error), expected_type, f"{label}: {error!r}")
            self.assertEqual(_depr_seen(caught), [], label)
            self.census["expected_errors"] += 1
        self._finish("RELOC-DEPR-R03")

    # -- RELOC-DEPR-R04 ------------------------------------------------
    def test_depr_r04_normalizer_and_unfitted_persistence_are_silent(self):
        for args, expected in (
            ((True,), ("lsa", "lsa")),
            ((False,), (None, "lsa")),
            ((True, "greedy"), ("greedy", "greedy")),
            ((None, "greedy"), (None, "greedy")),
            ((None, "lsa"), (None, "lsa")),
            (("lsa", "lsa"), ("lsa", "lsa")),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(normalize_param_relocate_and_opt(*args), expected)
            self.assertEqual(caught, [])
            self.census["normalizer_calls"] += 1

        absent = object()
        legacy_states = (
            (True, "lsa", "lsa", "lsa"),
            (False, "greedy", None, "greedy"),
            (True, absent, "lsa", "lsa"),
            (None, "greedy", None, "greedy"),
        )
        describe = _DEPR_ORACLE["describe"]
        # COORD-API-02: loading an unfitted state writes these four private keys as an explicit None, so that no
        # learned array or relevance certificate of the receiver survives. The constructor does not create them.
        load_only = ("_coord02_relevance_provenance", "_features_coord", "_features_positions", "_features_relevance")

        def without_load_only(instance, label):
            state = dict(vars(instance))
            for key in load_only:
                self.assertIn(key, state, label)
                self.assertIsNone(state.pop(key), f"{label}: {key}")
            return state

        for name, cls in self.CLASSES.items():
            donor, _, _ = self._construct(cls, image_dim=8, relocate="greedy")
            canonical_keys = set(vars(donor))
            self.assertEqual(canonical_keys & set(load_only), set(), name)

            # Genuine unfitted state of a legacy construction: save, then load.
            legacy, migration, _ = self._construct(cls, image_dim=8, relocate=False, algorithm_opt="greedy")
            self.assertEqual(_depr_seen(migration), _depr_expected_warnings(name, "independent"))
            path = self.root / f"{name}_legacy_ctor.pkl"
            receiver, _, _ = self._construct(cls, image_dim=8)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                legacy.saveHyperparameters(str(path))
                receiver.loadHyperparameters(str(path))
            self.assertEqual(caught, [], name)
            self.census["saves"] += 1
            self.census["loads"] += 1
            self.assertEqual(set(vars(legacy)) & set(load_only), set(), name)
            self.assertEqual(describe(without_load_only(receiver, name)), describe(dict(vars(legacy))), name)
            self.assertEqual(set(without_load_only(receiver, name)), canonical_keys, name)

            # Legacy-shaped states: a genuine unfitted state in which ONLY the two
            # selector fields are rewritten. No fitted result is fabricated.
            donor_path = self.root / f"{name}_donor.pkl"
            donor.saveHyperparameters(str(donor_path))
            self.census["saves"] += 1
            with donor_path.open("rb") as f:
                state = pickle.load(f)
            for index, (raw_relocate, raw_opt, relocate, algorithm_opt) in enumerate(legacy_states):
                label = f"{name} legacy state {index}"
                variables = dict(state, _relocate=raw_relocate)
                if raw_opt is absent:
                    del variables["_algorithm_opt"]
                else:
                    variables["_algorithm_opt"] = raw_opt
                path = self.root / f"{name}_legacy_state_{index}.pkl"
                with path.open("wb") as f:
                    pickle.dump(variables, f)
                receiver, _, _ = self._construct(cls, image_dim=8)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    receiver.loadHyperparameters(str(path))
                self.assertEqual(caught, [], label)
                self.census["loads"] += 1
                self._assert_state(receiver, relocate, algorithm_opt, label)
                self.assertIs(receiver._fitted, False, label)
                self.assertEqual(set(without_load_only(receiver, label)), canonical_keys, label)
        self._finish("RELOC-DEPR-R04")

    # -- RELOC-DEPR-R05 ------------------------------------------------
    def test_depr_r05_constructor_differential_vs_base_b226ac30(self):
        base_env = os.environ.get("RELOCDEPR_BASE_REPO", "").strip()
        self.assertTrue(base_env, "RELOCDEPR_BASE_REPO is required")
        cases = _depr_differential_cases()
        self.assertEqual(len(cases), 90)

        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _DEPR_ORACLE_SRC + _DEPR_BASE_MAIN],
            input=json.dumps({"base": base_env, "cases": [_depr_base_spelling(c) for c, _, _ in cases]}),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Base oracle failed:\n{proc.stdout}\n{proc.stderr}")
        base = json.loads(proc.stdout.strip().splitlines()[-1])
        modules = base["_base_provenance"]["modules"]
        for relative, expected_sha in _DEPR_BASE_MODULE_SHA256.items():
            self.assertEqual(modules.get(relative), expected_sha, relative)
        self.assertEqual(base["forbidden_calls"], {k: 0 for k in self.forbidden})
        self.assertEqual(base["optional_backends_loaded"], [])
        self.assertEqual(len(base["results"]), len(cases))

        for (case, guidance, exc_name), expected in zip(cases, base["results"]):
            label = json.dumps(case, sort_keys=True)
            actual = _DEPR_ORACLE["run_case"](case, self.CLASSES)
            migration = [w for w in actual["warnings"] if _depr_is_migration(w[1])]
            actual["warnings"] = [w for w in actual["warnings"] if not _depr_is_migration(w[1])]
            if actual["ok"]:
                # The candidate adds exactly one canonical field that the base cannot carry; require it
                # to be None and compare everything else exactly.
                candidate_fields = dict(actual["state"][1])
                self.assertEqual(
                    candidate_fields.pop("_relocate_metric", "<absent>"), ["NoneType", "None"], label
                )
                actual["state"] = _depr_two_field_png_state(["dict", candidate_fields])
            elif case.get("kwargs") == dict(_DEPR_PNG_ROW, image_dim=8):
                self.assertEqual(expected["exc_msg"], _DEPR_PNG_MESSAGE_BASE, label)
                self.assertEqual(actual["exc_msg"], _DEPR_PNG_MESSAGE, label)
                actual["exc_msg"] = expected["exc_msg"]
            self.assertEqual(actual, expected, label)
            self.assertEqual(
                migration,
                [[c.__name__, m] for c, m in _depr_expected_warnings(case["cls"], guidance)],
                label,
            )
            self.census["migration_warnings"] += len(migration)
            self.census["other_warnings"] += len(actual["warnings"])
            if exc_name is None:
                self.assertTrue(actual["ok"], label)
                self.census["valid_constructions"] += 1
                self.census["base_valid"] += 1
            else:
                self.assertFalse(actual["ok"], label)
                self.assertEqual(actual["exc_type"], exc_name, label)
                self.census["expected_errors"] += 1
                self.census["base_errors"] += 1
        self._finish("RELOC-DEPR-R05", {"base_provenance": base["_base_provenance"]})


if __name__ == "__main__":
    unittest.main()
