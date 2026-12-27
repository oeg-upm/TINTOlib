"""RELOCATE-METRIC-01: selectable displacement cost of ``relocate`` (RM-H, RM-A, RM-S, RM-E, RM-P, RM-D).

Contract under test (``TINTOlib.utils.relocate_metric`` and its call sites):

- ``relocate_metric`` selects ONLY the cost of the displacement made by ``relocate``:
  ``None`` | ``"manhattan"`` | ``"euclidean"`` | ``"sqeuclidean"`` | ``"chebyshev"`` |
  ``("minkowski", p)`` with a real ``1 <= p <= 64`` (``p=1,2`` canonicalize to the named metrics).
- ``None`` keeps the native cost: TINTO global squared Euclidean, unweighted; DeepInsight /
  Fotomics relevance-weighted Manhattan for the features that lose a pixel collision.
- The relevance weight multiplies the chosen distance exactly once; there is no normalization.
- The metric is a fit setting (P0): ``transform`` and ``loadHyperparameters`` never recompute a layout.

All data is artificial and built by closed formulas (no RNG, no files, no network). The oracles
(hand-derived EX-1 / EX-2 values, exhaustive minima over injections, pure-Python ``phi``) never call
the code under test. Optima are compared by cost, never by the permutation chosen among ties. The one
exception is RM-S04, whose fixture has a unique optimum by construction: its projection step is
replaced by a fixed geometry (it is not a run of the real PCA).

Two ways to run it:

- Ordinary discovery: every class except ``RelocateMetricBaseDifferentialTests`` runs without any
  input outside this repository. The differential class needs a read-only copy of the authenticated
  BASE tree (the 177 tracked files, no ``.git``) in ``RELOCATE_METRIC_BASE_REPO``; without it the
  tests are skipped, unless ``RELOCATE_METRIC_STRICT_CAMPAIGN=1`` is set (then a missing input is an
  error). The variable selects a mode; it is not an authorization.
- The greedy backend is never executed: tests only exercise its configuration and its absence.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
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
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA

import TINTOlib.utils.assigner as assigner_module
import TINTOlib.utils.constants as constants
import TINTOlib.utils.coordinates as coordinates_module
import TINTOlib.utils.image_io as image_io_module
import TINTOlib.tinto as tinto_module
import TINTOlib.utils.relocate as relocate_module
import TINTOlib.utils.relocate_metric as metric_module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_support import without_size_notices  # noqa: E402
from TINTOlib.abstractImageMethod import AbstractImageMethod
from TINTOlib.barGraph import BarGraph
from TINTOlib.bie import BIE
from TINTOlib.clusters import Clusters
from TINTOlib.combination import Combination
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.distanceMatrix import DistanceMatrix
from TINTOlib.featureWrap import FeatureWrap
from TINTOlib.fotomics import Fotomics
from TINTOlib.igtd import IGTD
from TINTOlib.mappingMethod import MappingMethod
from TINTOlib.paramImageMethod import ParamImageMethod
from TINTOlib.refined import REFINED
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO
from TINTOlib.utils.relocate_metric import (
    normalize_relocate_metric,
    relocation_cost_matrix,
    require_active_relocate_for_metric,
)

STRICT = os.environ.get("RELOCATE_METRIC_STRICT_CAMPAIGN", "").strip() == "1"
BASE_ENV = "RELOCATE_METRIC_BASE_REPO"


class _StrSub(str):
    """A str subclass: the selector requires the exact type."""


class _TupleSub(tuple):
    """A tuple subclass: the selector requires the exact type."""


_NS = {
    "np": np,
    "math": math,
    "float": float,
    "int": int,
    "bool": bool,
    "complex": complex,
    "bytes": bytes,
    "object": object,
    "dict": dict,
    "set": set,
    "Decimal": Decimal,
    "Fraction": Fraction,
    "StrSub": _StrSub,
    "TupleSub": _TupleSub,
}


def _ev(source):
    """Evaluate a table entry written as source text (kept literal so the census can read the tables)."""
    return eval(source, {"__builtins__": {}}, dict(_NS))


# --------------------------------------------------------------------------------------------------
# Literal tables (inputs written as source text)
# --------------------------------------------------------------------------------------------------
# RM-H01: (input, canonical expected)
ACCEPTED_TABLE = [
    ("None", "None"),
    ("'manhattan'", "'manhattan'"),
    ("'euclidean'", "'euclidean'"),
    ("'sqeuclidean'", "'sqeuclidean'"),
    ("'chebyshev'", "'chebyshev'"),
    ("('minkowski', 1)", "'manhattan'"),
    ("('minkowski', 1.0)", "'manhattan'"),
    ("('minkowski', np.int64(1))", "'manhattan'"),
    ("('minkowski', np.float32(1.0))", "'manhattan'"),
    ("('minkowski', 2)", "'euclidean'"),
    ("('minkowski', 2.0)", "'euclidean'"),
    ("('minkowski', np.float64(2.0))", "'euclidean'"),
    ("('minkowski', np.uint8(2))", "'euclidean'"),
    ("('minkowski', 3)", "('minkowski', 3.0)"),
    ("('minkowski', np.int64(3))", "('minkowski', 3.0)"),
    ("('minkowski', 1.5)", "('minkowski', 1.5)"),
    ("('minkowski', np.float32(2.5))", "('minkowski', 2.5)"),
    ("('minkowski', np.float16(2.5))", "('minkowski', 2.5)"),
    ("('minkowski', np.longdouble(3))", "('minkowski', 3.0)"),
    ("('minkowski', 64)", "('minkowski', 64.0)"),
    ("('minkowski', 64.0)", "('minkowski', 64.0)"),
    ("('minkowski', 1.0000000001)", "('minkowski', 1.0000000001)"),
]

# RM-H02: wrong external type, or a p of inadmissible type  -> TypeError
TYPE_ERROR_TABLE = [
    "1",
    "0",
    "True",
    "False",
    "np.bool_(True)",
    "1.5",
    "[]",
    "['manhattan']",
    "['minkowski', 3]",
    "{}",
    "{'minkowski': 3}",
    "set()",
    "object()",
    "math.sqrt",
    "np.array(['manhattan'])",
    "np.array([1, 2])",
    "b'manhattan'",
    "np.str_('manhattan')",
    "StrSub('manhattan')",
    "TupleSub(('minkowski', 3))",
    "('minkowski', True)",
    "('minkowski', False)",
    "('minkowski', np.bool_(True))",
    "('minkowski', '3')",
    "('minkowski', Decimal(3))",
    "('minkowski', Fraction(3, 1))",
    "('minkowski', 3+0j)",
    "('minkowski', np.complex128(3))",
    "('minkowski', np.array(3.0))",
    "('minkowski', None)",
    "('minkowski', [3])",
    "('minkowski', b'3')",
]

# RM-H03: unknown names, malformed tuples/tags, p outside the domain  -> ValueError
VALUE_ERROR_TABLE = [
    "'Manhattan'",
    "'MANHATTAN'",
    "' manhattan'",
    "'manhattan '",
    "''",
    "'cityblock'",
    "'l1'",
    "'l2'",
    "'euclid'",
    "'minkowski'",
    "'cosine'",
    "'correlation'",
    "'hamming'",
    "'jaccard'",
    "'mahalanobis'",
    "'seuclidean'",
    "'sq_euclidean'",
    "()",
    "('minkowski',)",
    "('minkowski', 3, 4)",
    "('Minkowski', 3)",
    "(' minkowski', 3)",
    "('manhattan', 3)",
    "(1, 3)",
    "(None, 3)",
    "(np.array(['minkowski']), 3)",
    "(b'minkowski', 3)",
    "('minkowski', 0)",
    "('minkowski', 0.5)",
    "('minkowski', 0.999999)",
    "('minkowski', -1)",
    "('minkowski', 65)",
    "('minkowski', 64.00000001)",
    "('minkowski', 1e300)",
    "('minkowski', float('inf'))",
    "('minkowski', float('-inf'))",
    "('minkowski', float('nan'))",
    "('minkowski', np.float64('nan'))",
    "('minkowski', np.int64(0))",
    "('minkowski', np.int64(65))",
    "('minkowski', np.uint64(2**64 - 1))",
    "('minkowski', 10**400)",
    "('minkowski', np.float32(65))",
    "('minkowski', np.float32('inf'))",
    "('minkowski', np.float16(0.5))",
]

# RM-H11: (sources, targets, weights, exception name); None means "valid" for that slot.
KERNEL_INPUT_TABLE = [
    ("np.zeros(3)", "np.zeros((2, 2))", "None", "ValueError"),
    ("np.zeros((2, 3))", "np.zeros((2, 2))", "None", "ValueError"),
    ("np.zeros((0, 2))", "np.zeros((2, 2))", "None", "ValueError"),
    ("np.array([[0.0, np.nan]])", "np.zeros((2, 2))", "None", "ValueError"),
    ("np.array([[0.0, np.inf]])", "np.zeros((2, 2))", "None", "ValueError"),
    ("np.zeros((1, 2), dtype=object)", "np.zeros((2, 2))", "None", "TypeError"),
    ("np.zeros((1, 2), dtype=complex)", "np.zeros((2, 2))", "None", "TypeError"),
    ("np.zeros((1, 2), dtype=bool)", "np.zeros((2, 2))", "None", "TypeError"),
    ("np.array([['a', 'b']])", "np.zeros((2, 2))", "None", "TypeError"),
    ("np.zeros((1, 2))", "np.zeros(3)", "None", "ValueError"),
    ("np.zeros((1, 2))", "np.zeros((0, 2))", "None", "ValueError"),
    ("np.zeros((1, 2))", "np.array([[np.nan, 0.0]])", "None", "ValueError"),
    ("np.zeros((1, 2))", "np.zeros((2, 2), dtype=object)", "None", "TypeError"),
    ("np.zeros((2, 2))", "np.zeros((2, 2))", "np.ones(3)", "ValueError"),
    ("np.zeros((2, 2))", "np.zeros((2, 2))", "np.ones((2, 1))", "ValueError"),
    ("np.zeros((2, 2))", "np.zeros((2, 2))", "np.array([1.0, 0.0])", "ValueError"),
    ("np.zeros((2, 2))", "np.zeros((2, 2))", "np.array([1.0, -1.0])", "ValueError"),
    ("np.zeros((2, 2))", "np.zeros((2, 2))", "np.array([1.0, np.nan])", "ValueError"),
    ("np.zeros((2, 2))", "np.zeros((2, 2))", "np.array([1.0, np.inf])", "ValueError"),
    ("np.zeros((2, 2))", "np.zeros((2, 2))", "np.array([1, 2], dtype=object)", "TypeError"),
    ("np.zeros((2, 2))", "np.zeros((2, 2))", "np.array([1, 2], dtype=complex)", "TypeError"),
    ("np.zeros((2, 2))", "np.zeros((2, 2))", "np.array([True, True])", "TypeError"),
]

METRICS = ("manhattan", "euclidean", "sqeuclidean", "chebyshev", ("minkowski", 3.0))
METRIC_IDS = ("manhattan", "euclidean", "sqeuclidean", "chebyshev", "minkowski3")
CONTEXT = "ctx"


# --------------------------------------------------------------------------------------------------
# Independent oracles (pure Python; they never call the code under test)
# --------------------------------------------------------------------------------------------------
def phi(metric, d_row, d_col):
    """Reference displacement cost on a (row, col) offset."""
    a, b = abs(d_row), abs(d_col)
    if metric == "manhattan":
        return a + b
    if metric == "euclidean":
        return math.sqrt(a * a + b * b)
    if metric == "sqeuclidean":
        return a * a + b * b
    if metric == "chebyshev":
        return max(a, b)
    tag, p = metric
    assert tag == "minkowski"
    return (a ** p + b ** p) ** (1.0 / p)


def exhaustive_min(cost_rows):
    """Minimum total cost over the injections of every row into distinct columns."""
    n_rows, n_cols = len(cost_rows), len(cost_rows[0])
    best = math.inf
    for cols in itertools.permutations(range(n_cols), n_rows):
        total = sum(cost_rows[i][c] for i, c in enumerate(cols))
        best = min(best, total)
    return best


# AC-03 optimality tolerance, the same everywhere: 1e-12 relative with scale max(1, |best|), so the
# absolute floor is 1e-12 when |best| < 1.
OPTIMALITY_REL = 1e-12


def assert_cost_equal(case, produced, best):
    tolerance = OPTIMALITY_REL * max(1.0, abs(best))
    case.assertLessEqual(produced, best + tolerance)
    case.assertGreaterEqual(produced, best - tolerance)


# --------------------------------------------------------------------------------------------------
# Algebraic fixtures
# --------------------------------------------------------------------------------------------------
EX1_SOURCES = np.array([[3.0, 0.0], [0.0, 4.0]])  # A, B
EX1_TARGETS = np.array([[3.0, 0.0], [7.0, 0.0]])  # T1, T2


def build_collision_fixture(dim, empties, losers, winner_rev=2.0):
    """Features of a dim x dim grid with a controlled collision structure.

    One winner (relevance ``winner_rev``) occupies every pixel except ``empties``; each entry of
    ``losers`` = ``(pixel, weight)`` adds one feature, with a lower relevance, on an occupied pixel.
    Coordinates are ``pixel + 0.5`` except four anchors (a row-0 and a column-0 winner at 0.0, a
    last-row and a last-column winner at ``dim``), so that the bin assigner's min-max scaling is the
    identity and every feature lands exactly on its pixel. Returns ``(coords, relevance, pixels)``.
    """
    empties = set(empties)
    winners = [(r, c) for r in range(dim) for c in range(dim) if (r, c) not in empties]
    for pixel, weight in losers:
        assert pixel in winners and weight < winner_rev
    pixels = winners + [pixel for pixel, _ in losers]
    relevance = [float(winner_rev)] * len(winners) + [float(weight) for _, weight in losers]
    coords = [[r + 0.5, c + 0.5] for r, c in pixels]

    def first(axis, value):
        return next(i for i, pixel in enumerate(winners) if pixel[axis] == value)

    def last(axis, value):
        return max(i for i, pixel in enumerate(winners) if pixel[axis] == value)

    coords[first(0, 0)][0] = 0.0
    coords[first(1, 0)][1] = 0.0
    coords[last(0, dim - 1)][0] = float(dim)
    coords[last(1, dim - 1)][1] = float(dim)
    coords = np.array(coords, dtype=np.float64)
    assert coords[:, 0].min() == 0.0 and coords[:, 0].max() == float(dim)
    assert coords[:, 1].min() == 0.0 and coords[:, 1].max() == float(dim)
    return coords, np.array(relevance, dtype=np.float64).reshape(-1, 1), pixels


# F-A1 / EX-2 (assigner level): 8x8, empties T1=(3,0), T2=(7,0); losers A=(3,1), B=(0,4), weight 1.5.
EX2_DIM = 8
EX2_EMPTIES = ((3, 0), (7, 0))
EX2_LOSERS = (((3, 1), 1.5), ((0, 4), 1.5))
# F-A2: 4x4, empties (0,3), (3,0), (3,3); losers on (0,0) w=1.0, (1,2) w=2.0, (2,1) w=1.25.
A2_DIM = 4
A2_EMPTIES = ((0, 3), (3, 0), (3, 3))
A2_LOSERS = (((0, 0), 1.0), ((1, 2), 2.0), ((2, 1), 1.25))
# F-A3: 4x4, empties T1=(1,2) (near), T2=(3,3) (far); one pixel (1,1) holds a winner and two losers.
A3_DIM = 4
A3_EMPTIES = ((1, 2), (3, 3))
A3_LOSERS = (((1, 1), 1.5), ((1, 1), 1.0))  # heavy 1.5 and light 1.0 (the winner has 3.0)
# F-E4 (end to end, DeepInsight / Fotomics): 4x4, empties T1=(0,1), T2=(0,0); A=(0,2), B=(3,3), w=1.5.
E4_DIM = 4
E4_EMPTIES = ((0, 1), (0, 0))
E4_LOSERS = (((0, 2), 1.5), ((3, 3), 1.5))
# F-X1 (TINTO): 4 samples x 5 features, pixels=3 (P=9, F=5, 15120 injections).
X1 = np.array(
    [
        [0.0, 1.0, 2.0, 0.0, 3.0],
        [1.0, 0.0, 2.0, 3.0, 1.0],
        [0.0, 2.0, 1.0, 1.0, 0.0],
        [2.0, 0.0, 1.0, 0.0, 1.0],
    ]
)


def features_frame(n_features, n_rows=3):
    """Samples x features table with closed-form values (only its shape matters in the patched runs)."""
    return pd.DataFrame(
        {f"f{j}": [float((i + 1) * (j + 2) % 7 + 1) + 0.25 * j for i in range(n_rows)] for j in range(n_features)}
    )


def x1_frame():
    return pd.DataFrame(X1, columns=[f"g{j}" for j in range(X1.shape[1])])


def relevance_input(dim, empties, losers):
    """Assigner-level input (row, col, relevance): winners have relevance 3.0, above every loser weight."""
    _, relevance, pixels = build_collision_fixture(dim, empties, losers, winner_rev=3.0)
    positions = np.array(pixels, dtype=np.float64)
    return np.hstack((positions, relevance)), pixels


def layout_cost(metric, pixels, moved):
    """Total weighted cost of a layout; ``moved`` = [(feature_index, new_pixel, weight)]."""
    return sum(weight * phi(metric, new[0] - pixels[i][0], new[1] - pixels[i][1]) for i, new, weight in moved)


def exhaustive_losers_min(metric, loser_pixels, weights, empties):
    rows = [
        [w * phi(metric, e[0] - p[0], e[1] - p[1]) for e in empties]
        for p, w in zip(loser_pixels, weights)
    ]
    return exhaustive_min(rows)


def npy_bytes(folder):
    found = {str(p.relative_to(folder)): p.read_bytes() for p in sorted(Path(folder).rglob("*.npy"))}
    assert found, f"no .npy file under {folder}"
    return found


@contextlib.contextmanager
def patched_geometry(cls, coords, relevance):
    """Replace only the feature-coordinate and relevance extraction of ``cls`` by closed-form arrays."""
    with patch.object(cls, "_get_features_coords", lambda self, x: coords.copy()), patch.object(
        cls, "_compute_relevance", lambda self, x=None, features_coord=None: relevance.copy()
    ):
        yield


class FactoryRecorder:
    """Records every ``AssignerFactory.get_assigner`` call (name, keyword arguments) and the relevance input."""

    def __init__(self):
        self.factory_calls = []
        self.assign_inputs = []

    def __enter__(self):
        real_factory = assigner_module.AssignerFactory.get_assigner
        real_assign = assigner_module.RelevanceAssigner.assign
        recorder = self

        def counted_factory(name, *args, **kwargs):
            recorder.factory_calls.append((name, dict(kwargs)))
            return real_factory(name, *args, **kwargs)

        def counted_assign(instance, features_data, dim):
            recorder.assign_inputs.append((np.array(features_data, copy=True), dim))
            return real_assign(instance, features_data, dim)

        self._stack = contextlib.ExitStack()
        self._stack.enter_context(
            patch.object(assigner_module.AssignerFactory, "get_assigner", staticmethod(counted_factory))
        )
        self._stack.enter_context(patch.object(assigner_module.RelevanceAssigner, "assign", counted_assign))
        return self

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)

    def relevance_calls(self):
        return [kw for name, kw in self.factory_calls if name == constants.relevance_assigner]

    def initial_calls(self):
        return [kw for name, kw in self.factory_calls if name != constants.relevance_assigner]


# Passing EXPLICIT_NONE writes relocate_metric=None literally; a plain None omits the keyword.
EXPLICIT_NONE = object()


def metric_kwargs(metric):
    if metric is None:
        return {}
    return {"relocate_metric": None if metric is EXPLICIT_NONE else metric}


def make_param_model(cls, metric=None, relocate="lsa", assignment_method="bin", dim=E4_DIM, **extra):
    kwargs = dict(
        image_dim=dim,
        problem="unsupervised",
        transformer=None,
        assignment_method=assignment_method,
        relocate=relocate,
        format="npy",
        random_seed=1,
    )
    kwargs.update(extra)
    kwargs.update(metric_kwargs(metric))
    return cls(**kwargs)


def make_tinto(metric=None, relocate="lsa", pixels=3, **extra):
    kwargs = dict(
        problem="unsupervised", transformer=None, pixels=pixels, blur=False, format="npy",
        relocate=relocate, random_seed=1,
    )
    kwargs.update(extra)
    kwargs.update(metric_kwargs(metric))
    return TINTO(**kwargs)


def metric_attribute(model):
    return model.relocate_metric if isinstance(model, TINTO) else model._relocate_metric


def tinto_q(model):
    maxi = float(model.vertices[2, 0])
    return np.abs(model.initial_coordinates / (2.0 * maxi) * (model.pixels - 1))


def tinto_layout_cost(metric, q, coords):
    return sum(phi(metric, q[i][0] - coords[i][0], q[i][1] - coords[i][1]) for i in range(len(q)))


def tinto_exhaustive_min(metric, q, pixels):
    cells = [(r, c) for r in range(pixels) for c in range(pixels)]
    rows = [[phi(metric, q[i][0] - r, q[i][1] - c) for (r, c) in cells] for i in range(len(q))]
    return exhaustive_min(rows)


# --------------------------------------------------------------------------------------------------
# Export snapshots (format="both", unsupervised) and structural comparison
# --------------------------------------------------------------------------------------------------
EXPORT_CSVS = ("features_positions.csv", "image_exports.csv", "unsupervised.csv")


def export_snapshot(folder):
    """Every file of one export folder, raw bytes and decoded content: {relative posix path: record}."""
    snapshot = {}
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        data = path.read_bytes()
        record = {"bytes": data, "sha256": hashlib.sha256(data).hexdigest()}
        if path.suffix == ".png":
            with Image.open(path) as image:
                record["mode"], record["size"], record["pixels"] = image.mode, image.size, np.array(image)
        elif path.suffix == ".npy":
            record["array"] = np.load(path, allow_pickle=False)
        elif path.suffix == ".csv":
            record["table"] = pd.read_csv(path)
        snapshot[path.relative_to(folder).as_posix()] = record
    return snapshot


def log_hashes(label, snapshot):
    """Raw SHA-256 of every exported file, kept in the campaign log."""
    for name, record in snapshot.items():
        print(f"RM-SHA256 {label} {name} {record['sha256']}", file=sys.stderr)


def assert_same_value(case, got, want, label="value"):
    """Structural equality that does not hide a difference of type, dtype, order or shape."""
    case.assertIs(type(got), type(want), label)
    if isinstance(want, pd.DataFrame):
        pd.testing.assert_frame_equal(got, want, check_exact=True)
    elif isinstance(want, pd.Series):
        pd.testing.assert_series_equal(got, want, check_exact=True)
    elif isinstance(want, np.ndarray):
        case.assertEqual((got.dtype, got.shape), (want.dtype, want.shape), label)
        np.testing.assert_array_equal(got, want, err_msg=label)
    elif isinstance(want, dict):
        case.assertEqual(list(got), list(want), label)
        for key in want:
            assert_same_value(case, got[key], want[key], f"{label}.{key}")
    elif isinstance(want, (list, tuple)):
        case.assertEqual(len(got), len(want), label)
        for index, (a, b) in enumerate(zip(got, want)):
            assert_same_value(case, a, b, f"{label}[{index}]")
    elif want is None or isinstance(want, (bool, int, float, str, bytes, np.generic)):
        case.assertTrue(got == want or (got != got and want != want), label)


def assert_export_schema(case, snapshot, frame, shape, target):
    """Census and schema of one format="both" unsupervised export of ``frame``: nothing empty or dropped.

    ``target`` is the value written for unsupervised rows: 0.0 by TINTO, empty (``None``) by the others.
    """
    rows = len(frame)
    case.assertGreater(rows, 0)
    pngs = [f"png/images/{i:06d}.png" for i in range(rows)]
    npys = [f"npy/images/{i:06d}.npy" for i in range(rows)]
    case.assertEqual(sorted(snapshot), sorted(pngs + npys + list(EXPORT_CSVS)))
    for name in pngs:
        case.assertEqual(snapshot[name]["size"], (shape[1], shape[0]), name)
        case.assertGreater(snapshot[name]["pixels"].size, 0, name)
    for name in npys:
        array = snapshot[name]["array"]
        case.assertEqual((array.dtype, array.shape), (np.dtype("float64"), shape), name)
    case.assertTrue(any(np.count_nonzero(snapshot[name]["array"]) for name in npys))  # not an empty export
    positions = snapshot["features_positions.csv"]["table"]
    case.assertEqual(list(positions.columns), ["feature", "row", "column"])
    case.assertEqual(positions["feature"].tolist(), list(frame.columns))
    exports = snapshot["image_exports.csv"]["table"]
    case.assertEqual(list(exports.columns), ["sample_index", "png", "npy"])
    case.assertEqual(exports["sample_index"].tolist(), list(range(rows)))
    # Routes are written relative to the export root, so no root normalisation is needed.
    case.assertEqual([Path(v).as_posix() for v in exports["png"]], pngs)
    case.assertEqual([Path(v).as_posix() for v in exports["npy"]], npys)
    problem = snapshot["unsupervised.csv"]["table"]
    case.assertEqual(list(problem.columns), ["images", "values"] + list(frame.columns))
    case.assertEqual([Path(v).as_posix() for v in problem["images"]], pngs)
    if target is None:
        case.assertTrue(problem["values"].isna().all())
    else:
        case.assertEqual(problem["values"].tolist(), [target] * rows)
    np.testing.assert_array_equal(problem[list(frame.columns)].to_numpy(), frame.to_numpy())


def assert_exports_equal(case, got, want, frame, shape, target):
    """Two exports of the same layout: decoded PNG, NPY, CSV tables and raw bytes are all equal."""
    assert_export_schema(case, got, frame, shape, target)
    assert_export_schema(case, want, frame, shape, target)
    for name in sorted(want):
        a, b = got[name], want[name]
        if name.endswith(".png"):
            case.assertEqual((a["mode"], a["size"]), (b["mode"], b["size"]), name)
            assert_same_value(case, a["pixels"], b["pixels"], name)
        elif name.endswith(".npy"):
            assert_same_value(case, a["array"], b["array"], name)
        else:
            assert_same_value(case, a["table"], b["table"], name)
        # Same arrays written by the same environment: the files themselves are equal.
        case.assertEqual(a["bytes"], b["bytes"], name)


# --------------------------------------------------------------------------------------------------
# Rejected hook calls: state capture, configuration edits and forbidden work
# --------------------------------------------------------------------------------------------------
INACTIVE = object()  # relocate switched off while a metric stays configured
HOOK_MUTATIONS = (
    ("unknown_name", "cosine", ValueError),
    ("wrong_type", ["manhattan"], TypeError),
    ("p_out_of_range", ("minkowski", 65), ValueError),
    ("inactive", INACTIVE, ValueError),
)


def edit_selector(model, bad):
    """Edit the stored configuration of ``model``; returns the names of the edited attributes."""
    is_tinto = isinstance(model, TINTO)
    metric_name = "relocate_metric" if is_tinto else "_relocate_metric"
    if bad is INACTIVE:
        mode_name = "relocate" if is_tinto else "_relocate"
        setattr(model, mode_name, None)
        setattr(model, metric_name, "manhattan")
        return {mode_name, metric_name}
    setattr(model, metric_name, bad)
    return {metric_name}


def freeze_state(model):
    """Every attribute as (the very object, a deep copy of its content)."""
    return {key: (value, copy.deepcopy(value)) for key, value in vars(model).items()}


def assert_state_untouched(case, model, frozen):
    current = vars(model)
    case.assertEqual(list(current), list(frozen))
    for key, (reference, content) in frozen.items():
        case.assertIs(current[key], reference, key)
        assert_same_value(case, current[key], content, key)


@contextlib.contextmanager
def forbidden_work():
    """Any extractor, cost or solver reached while this is active fails the test."""
    error = AssertionError("the call must not reach any extractor, relocation cost or solver")
    targets = (
        (tinto_module, "solve_tinto_e2_relocation"),
        (tinto_module, "PCA"),
        (relocate_module, "PCA"),
        (relocate_module, "relocation_cost_matrix"),
        (relocate_module, "linear_sum_assignment"),
        (assigner_module, "relocation_cost_matrix"),
        (assigner_module, "linear_sum_assignment"),
        (assigner_module.AssignerFactory, "get_assigner"),
        (assigner_module.RelevanceAssigner, "assign"),
        (DeepInsight, "_get_features_coords"),
        (DeepInsight, "_compute_relevance"),
        (Fotomics, "_get_features_coords"),
        (Fotomics, "_compute_relevance"),
    )
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            stack.enter_context(patch.object(owner, name, side_effect=error))
        yield


# --------------------------------------------------------------------------------------------------
# RM-S04: algebraic 5 x 5 geometry (rows of S04_Q are features A, B, A', B' as (row, col))
# --------------------------------------------------------------------------------------------------
S04_Q = np.array([[1.8, 1.0], [1.805, 1.15], [2.2, 3.0], [2.195, 2.85]])
S04_Z = np.column_stack(((S04_Q[:, 0] - 2.0) / 2.0, (2.0 - S04_Q[:, 1]) / 2.0))
S04_X = np.array([[0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 3.0, 2.0]])  # only its shape (N=2, F=4) matters
S04_EXPECTED = {
    "euclidean": [(2, 1), (1, 1), (2, 3), (3, 3)],
    "sqeuclidean": [(1, 1), (2, 1), (3, 3), (2, 3)],
}


# ==================================================================================================
# L1: pure helpers
# ==================================================================================================
class RelocateMetricHelperTests(unittest.TestCase):
    def test_rm_h01_accepted_selectors_and_canonical_form(self):
        for source, expected_source in ACCEPTED_TABLE:
            value, expected = _ev(source), _ev(expected_source)
            with self.subTest(value=source):
                result = normalize_relocate_metric(value, context=CONTEXT)
                self.assertEqual(result, expected)
                self.assertIs(type(result), type(expected))
                if isinstance(result, tuple):
                    self.assertIs(type(result[1]), float)
                self.assertEqual(normalize_relocate_metric(result, context=CONTEXT), result)

    def test_rm_h02_type_errors(self):
        for source in TYPE_ERROR_TABLE:
            with self.subTest(value=source):
                with self.assertRaises(TypeError) as caught:
                    normalize_relocate_metric(_ev(source), context=CONTEXT)
                self.assertIn(CONTEXT, str(caught.exception))

    def test_rm_h03_value_errors(self):
        for source in VALUE_ERROR_TABLE:
            with self.subTest(value=source):
                with self.assertRaises(ValueError) as caught:
                    normalize_relocate_metric(_ev(source), context=CONTEXT)
                message = str(caught.exception)
                self.assertIn(CONTEXT, message)
                if "minkowski" in source and ("65" in source or "inf" in source or "1e300" in source or "10**400" in source):
                    self.assertIn("chebyshev", message)

    def test_rm_h04_active_relocate_consistency_matrix(self):
        metrics = (None,) + METRICS
        for mode in (None, "lsa", "greedy"):
            for metric in metrics:
                with self.subTest(mode=mode, metric=metric):
                    if mode is None and metric is not None:
                        with self.assertRaises(ValueError) as caught:
                            require_active_relocate_for_metric(mode, metric, context=CONTEXT)
                        self.assertIn(CONTEXT, str(caught.exception))
                    else:
                        self.assertIsNone(require_active_relocate_for_metric(mode, metric, context=CONTEXT))

    # EX-1: A=(3,0), B=(0,4); T1=(3,0), T2=(7,0). Offsets (row, col):
    #   A->T1 (0,0)  A->T2 (4,0)  B->T1 (3,-4)  B->T2 (7,-4)
    EX1_EXPECTED = {
        "manhattan": [[0.0, 4.0], [7.0, 11.0]],
        "euclidean": [[0.0, 4.0], [5.0, math.sqrt(65.0)]],
        "sqeuclidean": [[0.0, 16.0], [25.0, 65.0]],
        "chebyshev": [[0.0, 4.0], [4.0, 7.0]],
        "minkowski3": [[0.0, 4.0], [91.0 ** (1.0 / 3.0), 407.0 ** (1.0 / 3.0)]],
    }

    def test_rm_h05_hand_oracle_cost_matrix_ex1(self):
        for metric, metric_id in zip(METRICS, METRIC_IDS):
            with self.subTest(metric=metric_id):
                cost = relocation_cost_matrix(EX1_SOURCES, EX1_TARGETS, metric)
                expected = np.array(self.EX1_EXPECTED[metric_id])
                if metric_id in ("manhattan", "sqeuclidean", "chebyshev"):
                    np.testing.assert_array_equal(cost, expected)  # exact integers
                else:
                    np.testing.assert_allclose(cost, expected, rtol=1e-12, atol=0.0)
                    self.assertEqual(cost[0, 0], 0.0)  # an exact zero stays exactly zero

    def test_rm_h06_ex1_optimum_differs_between_euclidean_and_squared(self):
        # P1 = (A->T1, B->T2), P2 = (A->T2, B->T1). Totals: d1 11/11 (tie), d2 8.0623/9, d2^2 65/41,
        # dinf 7/8, p=3 7.411/8.498.
        expected_best = {
            "manhattan": {"P1", "P2"},
            "euclidean": {"P1"},
            "sqeuclidean": {"P2"},
            "chebyshev": {"P1"},
            "minkowski3": {"P1"},
        }
        for metric, metric_id in zip(METRICS, METRIC_IDS):
            with self.subTest(metric=metric_id):
                p1 = phi(metric, 0.0, 0.0) + phi(metric, 7.0 - 0.0, 0.0 - 4.0)
                p2 = phi(metric, 4.0, 0.0) + phi(metric, 3.0, -4.0)
                if metric_id == "manhattan":
                    self.assertEqual((p1, p2), (11.0, 11.0))
                if metric_id == "sqeuclidean":
                    self.assertEqual((p1, p2), (65.0, 41.0))
                if metric_id == "chebyshev":
                    self.assertEqual((p1, p2), (7.0, 8.0))
                oracle_best = {"P1"} if p1 < p2 else {"P2"} if p2 < p1 else {"P1", "P2"}
                self.assertEqual(oracle_best, expected_best[metric_id])
                cost = relocation_cost_matrix(EX1_SOURCES, EX1_TARGETS, metric)
                rows, cols = linear_sum_assignment(cost)
                chosen = float(cost[rows, cols].sum())
                assert_cost_equal(self, chosen, min(p1, p2))
                perm = "P1" if list(cols) == [0, 1] else "P2"
                self.assertIn(perm, expected_best[metric_id])

    def test_rm_h07_minkowski_kernel_stability(self):
        origin = np.array([[0.0, 0.0]])
        mink = ("minkowski", 3.0)

        def one(target, metric=mink, source=origin):
            return float(relocation_cost_matrix(source, np.array([target]), metric)[0, 0])

        self.assertEqual(one([0.0, 0.0]), 0.0)  # m == 0: exact zero
        np.testing.assert_allclose(one([1e200, 1e200]), 1e200 * 2.0 ** (1.0 / 3.0), rtol=1e-14, atol=0.0)
        tiny = one([1e-200, 1e-200])
        self.assertGreater(tiny, 0.0)  # a non-null distance is not lost
        np.testing.assert_allclose(tiny, 1e-200 * 2.0 ** (1.0 / 3.0), rtol=1e-14, atol=0.0)
        self.assertEqual(one([1.0, 1e-300], ("minkowski", 64.0)), 1.0)  # benign underflow of the ratio
        self.assertEqual(one([3.0, 0.0], ("minkowski", 1.5)), 3.0)  # axis-aligned offsets are exact
        near64 = one([1.0, 1.0], ("minkowski", 64.0))
        self.assertGreater(near64, 1.0)  # p=64 is not exactly Chebyshev
        np.testing.assert_allclose(near64, 2.0 ** (1.0 / 64.0), rtol=1e-14, atol=0.0)
        # Not an optimality tolerance: p just above 1 is only close to the Manhattan value 7.
        np.testing.assert_allclose(one([3.0, 4.0], ("minkowski", 1.0000000001)), 7.0, rtol=1e-9, atol=0.0)
        with self.assertRaises(ValueError):
            relocation_cost_matrix(np.array([[-1.7e308, 0.0]]), np.array([[1.7e308, 0.0]]), mink)
        with self.assertRaises(ValueError):
            relocation_cost_matrix(origin, np.array([[1.7e308, 1.7e308]]), mink)  # 2**(1/3) * m overflows
        with self.assertRaises(ValueError):
            relocation_cost_matrix(origin, np.array([[1.7e308, 1.7e308]]), "euclidean")

        # Block traversal (coverage of the algorithm, not a memory benchmark): the block constant is lowered
        # in this test only, so that 7 rows over 3 targets run as full blocks plus a remainder.
        sources = np.array(
            [[0.0, 0.0], [1.0, 3.0], [2.0, 1.0], [4.0, 4.0], [3.0, 0.0], [5.0, 2.0], [1.0, 1.0]]
        )
        targets = np.array([[1.0, 1.0], [0.0, 2.0], [3.0, 3.0]])
        weights = np.array([1.0, 1.5, 2.0, 1.25, 3.0, 1.0, 2.5])
        oracle = np.array(
            [[w * phi(mink, s[0] - t[0], s[1] - t[1]) for t in targets] for s, w in zip(sources, weights)]
        )
        real_maximum = np.maximum
        for elements, block_rows in ((8, [2, 2, 2, 1]), (2, [1, 1, 1, 1, 1, 1, 1]), (1 << 18, [7])):
            with self.subTest(block_elements=elements):
                seen = []

                def observed_maximum(a, b):
                    seen.append(a.shape)
                    return real_maximum(a, b)

                with patch.object(metric_module, "_MINKOWSKI_BLOCK_ELEMENTS", elements), patch.object(
                    metric_module.np, "maximum", observed_maximum
                ):
                    cost = relocation_cost_matrix(sources, targets, mink, weights=weights)
                self.assertEqual(seen, [(rows, 3) for rows in block_rows])
                np.testing.assert_allclose(cost, oracle, rtol=1e-12, atol=0.0)

    def test_rm_h08_aliases_use_the_named_routes_bitwise(self):
        sources = np.array([[0.0, 0.0], [1.0, 3.0], [2.0, 1.0]])
        targets = np.array([[1.0, 1.0], [0.0, 2.0], [3.0, 3.0], [2.0, 0.0]])
        weights = np.array([1.5, 1.25, 2.0])
        for alias, named in ((("minkowski", 1), "manhattan"), (("minkowski", 2.0), "euclidean")):
            with self.subTest(alias=alias):
                for w in (None, weights):
                    np.testing.assert_array_equal(
                        relocation_cost_matrix(sources, targets, alias, weights=w),
                        relocation_cost_matrix(sources, targets, named, weights=w),
                    )

    def test_rm_h09_invariances_hold_bitwise_on_integer_lattices(self):
        # Integer translation keeps the differences exact; a swap of the two axes only commutes an
        # addition/max; a factor 2 is exact in binary floating point (homogeneity of degree 1, or 2
        # for the squared cost). No general IEEE invariance is claimed beyond these constructions.
        sources = np.array([[0.0, 0.0], [1.0, 3.0], [2.0, 1.0]])
        targets = np.array([[1.0, 1.0], [0.0, 2.0], [3.0, 3.0], [2.0, 0.0]])
        shift = np.array([5.0, -2.0])
        for metric, metric_id in zip(METRICS, METRIC_IDS):
            with self.subTest(metric=metric_id):
                base = relocation_cost_matrix(sources, targets, metric)
                np.testing.assert_array_equal(relocation_cost_matrix(sources + shift, targets + shift, metric), base)
                np.testing.assert_array_equal(
                    relocation_cost_matrix(sources[:, ::-1], targets[:, ::-1], metric), base
                )
                degree = 2.0 if metric == "sqeuclidean" else 1.0
                np.testing.assert_array_equal(
                    relocation_cost_matrix(2.0 * sources, 2.0 * targets, metric), (2.0 ** degree) * base
                )

    def test_rm_h10_weights_multiply_once_without_rescaling(self):
        weights = np.array([2.0, 1.0])
        expected = {
            "manhattan": [[0.0, 8.0], [7.0, 11.0]],
            "euclidean": [[0.0, 8.0], [5.0, math.sqrt(65.0)]],
            "sqeuclidean": [[0.0, 32.0], [25.0, 65.0]],
            "chebyshev": [[0.0, 8.0], [4.0, 7.0]],
            "minkowski3": [[0.0, 8.0], [91.0 ** (1.0 / 3.0), 407.0 ** (1.0 / 3.0)]],
        }
        # Weighted totals of (P1, P2): d1 (11, 15), d2 (8.06, 13), d2^2 (65, 57), dinf (7, 12).
        totals = {"manhattan": (11.0, 15.0), "sqeuclidean": (65.0, 57.0), "chebyshev": (7.0, 12.0)}
        for metric, metric_id in zip(METRICS, METRIC_IDS):
            with self.subTest(metric=metric_id):
                weighted = relocation_cost_matrix(EX1_SOURCES, EX1_TARGETS, metric, weights=weights)
                plain = relocation_cost_matrix(EX1_SOURCES, EX1_TARGETS, metric)
                np.testing.assert_array_equal(weighted, plain * weights[:, None])  # exactly one multiplication
                if metric_id in ("manhattan", "sqeuclidean", "chebyshev"):
                    np.testing.assert_array_equal(weighted, np.array(expected[metric_id]))
                    p1 = weighted[0, 0] + weighted[1, 1]
                    p2 = weighted[0, 1] + weighted[1, 0]
                    self.assertEqual((p1, p2), totals[metric_id])
                else:
                    np.testing.assert_allclose(weighted, np.array(expected[metric_id]), rtol=1e-12, atol=0.0)
        # With weights (2, 1) the squared cost still prefers P2 (57 < 65) while d1, d2 and dinf prefer P1.

    def test_rm_h11_input_validation(self):
        for sources, targets, weights, exc_name in KERNEL_INPUT_TABLE:
            with self.subTest(sources=sources, targets=targets, weights=weights):
                exc = {"ValueError": ValueError, "TypeError": TypeError}[exc_name]
                with self.assertRaises(exc):
                    relocation_cost_matrix(_ev(sources), _ev(targets), "euclidean", weights=_ev(weights))
        with self.assertRaises(ValueError) as caught:
            relocation_cost_matrix(np.zeros((1, 2)), np.zeros((1, 2)), None)
        self.assertIn("None", str(caught.exception))
        with self.assertRaises(TypeError):
            relocation_cost_matrix(np.zeros((1, 2)), np.zeros((1, 2)), ["manhattan"])
        with self.assertRaises(ValueError):
            relocation_cost_matrix(np.zeros((1, 2)), np.zeros((1, 2)), "cosine")

    def test_rm_h12_purity_dtype_and_layout(self):
        sources = np.array([[0, 0], [1, 3], [2, 1]], dtype=np.int64)
        targets = np.array([[1, 1], [0, 2], [3, 3], [2, 0]], dtype=np.int64)
        weights = np.array([1.5, 1.25, 2.0])
        snapshot = (sources.copy(), targets.copy(), weights.copy())
        for metric, metric_id in zip(METRICS, METRIC_IDS):
            with self.subTest(metric=metric_id):
                first = relocation_cost_matrix(sources, targets, metric, weights=weights)
                second = relocation_cost_matrix(sources, targets, metric, weights=weights)
                self.assertEqual(first.dtype, np.float64)
                self.assertEqual(first.shape, (3, 4))
                self.assertTrue(first.flags["C_CONTIGUOUS"] and first.flags["WRITEABLE"])
                self.assertIsNot(first, second)
                self.assertFalse(np.shares_memory(first, second))
                self.assertFalse(np.shares_memory(first, sources) or np.shares_memory(first, weights))
                first[0, 0] = -1.0
                self.assertNotEqual(second[0, 0], -1.0)
                self.assertEqual(sources.dtype, np.int64)
                np.testing.assert_array_equal(sources, snapshot[0])
                np.testing.assert_array_equal(targets, snapshot[1])
                np.testing.assert_array_equal(weights, snapshot[2])
        float_sources = sources.astype(np.float64)
        out = relocation_cost_matrix(float_sources, targets, "euclidean")
        self.assertFalse(np.shares_memory(out, float_sources))
        np.testing.assert_array_equal(float_sources, snapshot[0].astype(np.float64))

    def test_rm_h13_common_origin_gives_the_heaviest_source_the_nearest_target(self):
        # Equal sources make C[i, j] = w_i * d_j (rank one). Offsets (0,1), (2,2), (3,4) give strictly
        # increasing distances for every metric: d1 1/4/7, d2 1/2.83/5, d2^2 1/8/25, dinf 1/2/4.
        sources = np.array([[2.0, 2.0]] * 3)
        targets = np.array([[2.0, 3.0], [4.0, 4.0], [5.0, 6.0]])
        weights = np.array([3.0, 2.0, 1.0])
        for metric, metric_id in zip(METRICS, METRIC_IDS):
            with self.subTest(metric=metric_id):
                cost = relocation_cost_matrix(sources, targets, metric, weights=weights)
                unit = relocation_cost_matrix(sources[:1], targets, metric)[0]
                np.testing.assert_allclose(cost / weights[:, None], np.tile(unit, (3, 1)), rtol=1e-14, atol=0.0)
                self.assertTrue(np.all(np.diff(unit) > 0))
                rows, cols = linear_sum_assignment(cost)
                self.assertEqual(list(cols), [0, 1, 2])  # heaviest -> nearest, strictly unique optimum

    def test_rm_h14_lattice_ties_are_exact_and_not_perturbed(self):
        source = np.array([[0.0, 0.0]])
        targets = np.array([[1.0, 2.0], [2.0, 1.0], [0.0, 3.0]])
        expected = {
            "manhattan": [3.0, 3.0, 3.0],
            "sqeuclidean": [5.0, 5.0, 9.0],
            "chebyshev": [2.0, 2.0, 3.0],
        }
        for metric, values in expected.items():
            with self.subTest(metric=metric):
                np.testing.assert_array_equal(relocation_cost_matrix(source, targets, metric)[0], np.array(values))
        euclid = relocation_cost_matrix(source, targets, "euclidean")[0]
        self.assertEqual(euclid[0], euclid[1])  # (1,2) and (2,1) are mirror images: bitwise equal
        mink = relocation_cost_matrix(source, targets, ("minkowski", 3.0))[0]
        self.assertEqual(mink[0], mink[1])


# ==================================================================================================
# L1b/L1c: RelevanceAssigner (DeepInsight/Fotomics) and the TINTO solver
# ==================================================================================================
def run_relevance(features_data, dim, metric=None, algorithm="lsa"):
    assigner = assigner_module.AssignerFactory.get_assigner(
        constants.relevance_assigner, algorithm=algorithm, relocate_metric=metric
    )
    return assigner, np.asarray(assigner.assign(features_data.copy(), dim))


def cost_table_of(assigner, features_data, dim):
    empty = assigner._get_empty_pixels(features_data, dim)
    return assigner._compute_cost_table(features_data, empty)


def positions_as_pixels(array):
    return [tuple(int(v) for v in row) for row in array]


class RelocateMetricAssignerTests(unittest.TestCase):
    def test_rm_a02_explicit_manhattan_equals_native_cost_and_layout(self):
        for dim, empties, losers in ((EX2_DIM, EX2_EMPTIES, EX2_LOSERS), (A2_DIM, A2_EMPTIES, A2_LOSERS)):
            data, _ = relevance_input(dim, empties, losers)
            native, native_positions = run_relevance(data, dim, None)
            explicit, explicit_positions = run_relevance(data, dim, "manhattan")
            with self.subTest(dim=dim):
                native_cost = cost_table_of(native, data, dim)
                explicit_cost = cost_table_of(explicit, data, dim)
                self.assertEqual(native_cost.dtype, explicit_cost.dtype)
                self.assertEqual(native_cost.flags["C_CONTIGUOUS"], explicit_cost.flags["C_CONTIGUOUS"])
                np.testing.assert_array_equal(native_cost, explicit_cost)  # same bits: no double weighting
                np.testing.assert_array_equal(native_positions, explicit_positions)
                alias, alias_positions = run_relevance(data, dim, ("minkowski", 1))
                np.testing.assert_array_equal(cost_table_of(alias, data, dim), native_cost)
                np.testing.assert_array_equal(alias_positions, native_positions)

    def test_rm_a03_ex2_costs_and_layouts_by_metric(self):
        # Losers A=(3,1) (index 62) and B=(0,4) (index 63), weight 1.5; empties T1=(3,0), T2=(7,0).
        # Offsets: A->T1 (0,-1) A->T2 (4,-1) B->T1 (3,-4) B->T2 (7,-4).
        # Unweighted totals of P1=(A->T1,B->T2) / P2=(A->T2,B->T1):
        #   d1 12/12 tie, d2 9.0623/9.1231, d2^2 66/42, dinf 8/8 tie, p=3 8.4108/8.5186.
        data, pixels = relevance_input(EX2_DIM, EX2_EMPTIES, EX2_LOSERS)
        self.assertEqual(data.shape, (64, 3))
        self.assertEqual((pixels[62], pixels[63]), ((3, 1), (0, 4)))
        p1_layout = {62: (3, 0), 63: (7, 0)}
        p2_layout = {62: (7, 0), 63: (3, 0)}
        for metric, metric_id in zip(METRICS, METRIC_IDS):
            with self.subTest(metric=metric_id):
                assigner, positions = run_relevance(data, EX2_DIM, metric)
                cost = cost_table_of(assigner, data, EX2_DIM)
                expected_cost = np.array(
                    [[1.5 * phi(metric, 0.0, -1.0), 1.5 * phi(metric, 4.0, -1.0)],
                     [1.5 * phi(metric, 3.0, -4.0), 1.5 * phi(metric, 7.0, -4.0)]]
                )
                np.testing.assert_allclose(cost, expected_cost, rtol=1e-12, atol=0.0)
                got = positions_as_pixels(positions)
                self.assertEqual(got[:62], pixels[:62])  # the winners never move
                self.assertEqual(len(set(got)), 64)
                moved = {62: got[62], 63: got[63]}
                p1 = layout_cost(metric, pixels, [(i, p, 1.5) for i, p in p1_layout.items()])
                p2 = layout_cost(metric, pixels, [(i, p, 1.5) for i, p in p2_layout.items()])
                self.assertIn(moved, (p1_layout, p2_layout))
                produced = layout_cost(metric, pixels, [(i, p, 1.5) for i, p in moved.items()])
                assert_cost_equal(self, produced, min(p1, p2))
                if metric_id == "euclidean":
                    self.assertEqual(moved, p1_layout)
                if metric_id == "sqeuclidean":
                    self.assertEqual(moved, p2_layout)
                if metric_id == "minkowski3":
                    self.assertEqual(moved, p1_layout)
                if metric_id == "manhattan":
                    self.assertEqual((p1, p2), (18.0, 18.0))

    def test_rm_a04_optimum_matches_the_exhaustive_minimum_per_metric(self):
        data, pixels = relevance_input(A2_DIM, A2_EMPTIES, A2_LOSERS)
        n_winners = 13
        loser_pixels = pixels[n_winners:]
        weights = [1.0, 2.0, 1.25]
        for metric, metric_id in zip((None,) + METRICS, ("native",) + METRIC_IDS):
            with self.subTest(metric=metric_id):
                effective = "manhattan" if metric is None else metric
                assigner, positions = run_relevance(data, A2_DIM, metric)
                got = positions_as_pixels(positions)
                self.assertEqual(got[:n_winners], pixels[:n_winners])
                self.assertEqual(len(set(got)), 16)
                self.assertEqual(set(got[n_winners:]), set(A2_EMPTIES))
                produced = layout_cost(
                    effective, pixels, [(n_winners + k, got[n_winners + k], weights[k]) for k in range(3)]
                )
                best = exhaustive_losers_min(effective, loser_pixels, weights, list(A2_EMPTIES))
                assert_cost_equal(self, produced, best)

    def test_rm_a05_weights_decide_the_contested_pixel_in_every_metric(self):
        # Pixel (1,1) holds the winner (3.0) and two losers, heavy (1.5) and light (1.0). T1=(1,2) is
        # adjacent and T2=(3,3) is far; phi(T1) < phi(T2) strictly, so the heavy loser always takes T1:
        # Option 1 - Option 2 = (1.5 - 1.0) * (phi1 - phi2) < 0.
        data, pixels = relevance_input(A3_DIM, A3_EMPTIES, A3_LOSERS)
        self.assertEqual(data.shape, (16, 3))
        heavy, light = 14, 15
        self.assertEqual((data[heavy, 2], data[light, 2]), (1.5, 1.0))
        for metric, metric_id in zip((None,) + METRICS, ("native",) + METRIC_IDS):
            with self.subTest(metric=metric_id):
                _, positions = run_relevance(data, A3_DIM, metric)
                got = positions_as_pixels(positions)
                self.assertEqual(got[heavy], (1, 2))
                self.assertEqual(got[light], (3, 3))
                self.assertEqual(got[:14], pixels[:14])

    def test_rm_a06_failures_are_unchanged_under_an_explicit_metric(self):
        data, _ = relevance_input(A2_DIM, A2_EMPTIES, A2_LOSERS)
        for metric in (None, "euclidean"):
            with self.subTest(metric=metric, case="invalid solver output"):
                with patch.object(assigner_module, "linear_sum_assignment", lambda cost: (np.array([0, 0, 1]), np.array([0, 1, 2]))):
                    assigner = assigner_module.AssignerFactory.get_assigner(
                        constants.relevance_assigner, algorithm="lsa", relocate_metric=metric
                    )
                    with self.assertRaises(RuntimeError) as caught:
                        assigner.assign(data.copy(), A2_DIM)
                    self.assertIn("invalid", str(caught.exception))
        overflowing = data.copy()
        overflowing[:, 2] = 1e308  # every row ties on relevance (winners keep their pixel); a displacement >= 2 overflows float64
        for metric in (None, "chebyshev"):
            with self.subTest(metric=metric, case="non-finite cost"):
                with patch.object(assigner_module, "linear_sum_assignment", side_effect=AssertionError("solver must not run")):
                    assigner = assigner_module.AssignerFactory.get_assigner(
                        constants.relevance_assigner, algorithm="lsa", relocate_metric=metric
                    )
                    with self.assertRaises(ValueError):
                        assigner.assign(overflowing, A2_DIM)
        non_positive = data.copy()
        non_positive[13, 2] = 0.0
        with self.assertRaises(ValueError):  # an explicit metric requires strictly positive weights
            run_relevance(non_positive, A2_DIM, "manhattan")

    def test_rm_a07_factory_routes_the_metric_only_to_the_relevance_assigner(self):
        for name in (
            constants.bin_assigner,
            constants.bin_digitize_assigner,
            constants.quantile_assigner,
            constants.pixel_centroids_assigner,
        ):
            with self.subTest(name=name):
                self.assertIsNotNone(assigner_module.AssignerFactory.get_assigner(name, algorithm="lsa"))
                self.assertIsNotNone(
                    assigner_module.AssignerFactory.get_assigner(name, algorithm="lsa", relocate_metric=None)
                )
                with self.assertRaises(ValueError):
                    assigner_module.AssignerFactory.get_assigner(name, algorithm="lsa", relocate_metric="manhattan")
        with self.assertRaises(TypeError):
            assigner_module.AssignerFactory.get_assigner(constants.relevance_assigner, "lsa", 23, "manhattan")
        with self.assertRaises(TypeError):
            assigner_module.RelevanceAssigner("relevance_assigner", "lsa", "manhattan")
        with self.assertRaises(ValueError):
            assigner_module.RelevanceAssigner("relevance_assigner", "lsa", metric="cosine")


class RelocateMetricSolverTests(unittest.TestCase):
    def solve(self, metric=None, solver="lsa", pixels=3, X=X1):
        kwargs = dict(pixels=pixels, random_seed=1, solver=solver)
        if metric is not None:
            kwargs["metric"] = metric
        return relocate_module.solve_tinto_e2_relocation(X, **kwargs)

    def test_rm_s02_explicit_sqeuclidean_equals_native_bitwise(self):
        for pixels in (3, 4):
            with self.subTest(pixels=pixels):
                native = self.solve(None, pixels=pixels)
                explicit = self.solve("sqeuclidean", pixels=pixels)
                explicit_none = relocate_module.solve_tinto_e2_relocation(
                    X1, pixels=pixels, random_seed=1, solver="lsa", metric=None
                )
                self.assertEqual(len(native), len(explicit))
                self.assertEqual(len(native), len(explicit_none))
                for a, b, c in zip(native, explicit, explicit_none):
                    self.assertEqual(np.asarray(a).dtype, np.asarray(b).dtype)
                    self.assertEqual(np.asarray(a).dtype, np.asarray(c).dtype)
                    np.testing.assert_array_equal(a, b)
                    np.testing.assert_array_equal(a, c)

    def test_rm_s02b_native_call_is_the_historical_cdist_call(self):
        # With metric=None the cost matrix is built by cdist(q, grid, metric="sqeuclidean") and the
        # explicit "sqeuclidean" feeds the very same arrays to the same call.
        seen = []
        real_cdist = relocate_module.cdist

        def spy(a, b, metric="euclidean"):
            seen.append((np.array(a, copy=True), np.array(b, copy=True), metric))
            return real_cdist(a, b, metric=metric)

        with patch.object(relocate_module, "cdist", spy), patch.object(metric_module, "cdist", spy):
            self.solve(None)
            self.solve("sqeuclidean")
        self.assertEqual(len(seen), 2)
        np.testing.assert_array_equal(seen[0][0], seen[1][0])
        np.testing.assert_array_equal(seen[0][1], seen[1][1])
        self.assertEqual((seen[0][2], seen[1][2]), ("sqeuclidean", "sqeuclidean"))

    def test_rm_s03_optimum_matches_the_exhaustive_minimum_per_metric(self):
        for metric, metric_id in zip((None,) + METRICS, ("native",) + METRIC_IDS):
            with self.subTest(metric=metric_id):
                effective = "sqeuclidean" if metric is None else metric
                coords, m_matrix, shifted, vertices, _ = self.solve(metric)
                maxi = float(vertices[2, 0])
                q = np.abs(shifted / (2.0 * maxi) * 2)  # pixels - 1 == 2
                self.assertEqual(coords.shape, (5, 2))
                self.assertEqual(len({tuple(row) for row in coords.tolist()}), 5)  # injective
                self.assertEqual(float(m_matrix.sum()), 5.0)  # F ones over the P = 9 cells
                produced = tinto_layout_cost(effective, q, coords.tolist())
                best = tinto_exhaustive_min(effective, q.tolist(), 3)
                assert_cost_equal(self, produced, best)

    def test_rm_s04_algebraic_geometry_separates_euclidean_from_squared(self):
        # The real global solver (cost, grid, assignment, postconditions) on an injected projection. It
        # is not a run of the real PCA: S04_Z is the matrix that the solver's own shift and scale map to
        # S04_Q for pixels = 5. The optimum of each pair is unique (see the fixture specification).
        seen = []

        class InjectedProjection:
            def __init__(self, n_components, random_state):
                self.arguments = (n_components, random_state)

            def fit(self, matrix):
                self.fitted_shape = matrix.shape
                return self

            def transform(self, matrix):
                seen.append((self.arguments, self.fitted_shape, matrix.shape))
                return S04_Z.copy()

        results = {}
        with patch.object(relocate_module, "PCA", InjectedProjection):
            for metric in ("euclidean", "sqeuclidean"):
                results[metric] = relocate_module.solve_tinto_e2_relocation(
                    S04_X, pixels=5, random_seed=1, solver="lsa", metric=metric
                )
        self.assertEqual(seen, [((2, 1), (4, 2), (4, 2))] * 2)
        cells = [(r, c) for r in range(5) for c in range(5)]
        layouts = {}
        for metric, (coords, m_matrix, shifted, vertices, projection) in results.items():
            with self.subTest(metric=metric):
                np.testing.assert_array_equal(projection, S04_Z)
                maxi = float(vertices[2, 0])
                self.assertEqual(maxi, 1.0)
                q = np.abs(shifted / (2.0 * maxi) * 4)  # pixels - 1 == 4
                np.testing.assert_allclose(q, S04_Q, rtol=0.0, atol=1e-12)
                got = positions_as_pixels(coords)
                layouts[metric] = got
                self.assertEqual(got, S04_EXPECTED[metric])
                self.assertEqual(len(set(got)), 4)
                self.assertEqual(m_matrix.shape, (5, 5))
                self.assertEqual(float(m_matrix.sum()), 4.0)
                self.assertTrue(all(m_matrix[r, c] == 1.0 for r, c in got))
                # Independent enumeration of the 25 * 24 * 23 * 22 injections into the full grid.
                best = exhaustive_min([[phi(metric, q_row - r, q_col - c) for r, c in cells] for q_row, q_col in S04_Q])
                assert_cost_equal(self, tinto_layout_cost(metric, S04_Q, got), best)
        self.assertNotEqual(layouts["euclidean"], layouts["sqeuclidean"])
        for metric, other in (("euclidean", "sqeuclidean"), ("sqeuclidean", "euclidean")):
            self.assertGreater(
                tinto_layout_cost(metric, S04_Q, layouts[other]),
                tinto_layout_cost(metric, S04_Q, layouts[metric]) + 1e-3,
            )

    def test_rm_s05_domain_errors_keep_precedence_and_precede_cost_work(self):
        def forbidden(*args, **kwargs):
            raise AssertionError("must not be reached")

        cases = (
            (np.array([[0.0, np.nan], [1.0, 2.0]]), 3, ValueError),  # non-finite X
            (np.zeros((4, 12)), 3, ValueError),  # F=12 > P=9: CAPACITY_EXCEEDED
            (X1, 1, ValueError),  # pixels < 2
        )
        for X, pixels, exc in cases:
            with self.subTest(pixels=pixels, shape=X.shape):
                with self.assertRaises(exc) as native:
                    self.solve(None, pixels=pixels, X=X)
                with patch.object(relocate_module, "relocation_cost_matrix", forbidden), patch.object(
                    relocate_module, "PCA", forbidden
                ):
                    with self.assertRaises(exc) as explicit:
                        self.solve("chebyshev", pixels=pixels, X=X)
                    with self.assertRaises(exc) as bad_metric:  # earlier errors win over a bad metric
                        self.solve("cosine", pixels=pixels, X=X)
                self.assertEqual(str(native.exception), str(explicit.exception))
                self.assertEqual(str(native.exception), str(bad_metric.exception))
        with patch.object(relocate_module, "PCA", forbidden):  # a bad metric alone fails before the PCA
            with self.assertRaises(ValueError):
                self.solve("cosine")
            with self.assertRaises(TypeError):
                self.solve(["manhattan"])

    def test_rm_s06_greedy_backend_absence_is_the_same_lazy_error_with_a_metric(self):
        messages = []
        from TINTOlib.utils import _greedy_assignment

        for metric in (None, "euclidean"):
            with (
                patch.object(_greedy_assignment, "_numba_kernels", _greedy_assignment._numba_kernels.__wrapped__),
                patch.dict(sys.modules, {"numba": None}),
            ):
                with self.assertRaises(ImportError) as caught:
                    self.solve(metric, solver="greedy")
            messages.append(str(caught.exception))
        self.assertEqual(messages[0], messages[1])
        self.assertIn("TINTOlib[greedy]", messages[0])


# ==================================================================================================
# L2: encoders
# ==================================================================================================
def build_model(cls, metric=None, relocate="lsa"):
    return make_tinto(metric, relocate=relocate) if cls is TINTO else make_param_model(cls, metric, relocate)


class _EncoderFixtures(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def fit_param(self, cls, metric=None, losers=E4_LOSERS, empties=E4_EMPTIES, **extra):
        """Fit DeepInsight/Fotomics on the closed-form collision geometry; returns (model, recorder, pixels)."""
        coords, relevance, pixels = build_collision_fixture(E4_DIM, empties, losers)
        frame = features_frame(len(pixels))
        model = make_param_model(cls, metric, **extra)
        with patched_geometry(cls, coords, relevance), FactoryRecorder() as recorder:
            model.fit(frame)
        return model, recorder, pixels


class RelocateMetricEncoderTests(_EncoderFixtures):
    def test_rm_e01_signature_inventory(self):
        import inspect

        expected = {
            TINTO: ["png_clip", "relocate", "relocate_metric", "image_size", "png_channels", "target"],
            ParamImageMethod: ["png_clip", "relocate_metric", "png_channels", "target"],
            DeepInsight: ["png_clip", "relocate_metric", "image_size", "png_channels", "target"],
            Fotomics: ["png_clip", "relocate_metric", "image_size", "png_channels", "target"],
        }
        for cls, names in expected.items():
            with self.subTest(cls=cls.__name__):
                parameters = inspect.signature(cls.__init__).parameters
                keyword_only = [p.name for p in parameters.values() if p.kind == p.KEYWORD_ONLY]
                self.assertEqual(keyword_only, names)
                self.assertIsNone(parameters["relocate_metric"].default)
                positional = [p.name for p in parameters.values() if p.kind == p.POSITIONAL_OR_KEYWORD]
                self.assertNotIn("relocate_metric", positional)
        others = (IGTD, REFINED, BIE, Clusters, FeatureWrap, SuperTML, DistanceMatrix, BarGraph, Combination)
        for cls in others + (MappingMethod, AbstractImageMethod):
            with self.subTest(cls=cls.__name__):
                self.assertNotIn("relocate_metric", inspect.signature(cls.__init__).parameters)
        for cls in others:
            with self.subTest(cls=cls.__name__, case="rejects the keyword"):
                with self.assertRaises(TypeError):
                    cls(relocate_metric="manhattan")

    def test_rm_e02_constructors_accept_every_canonical_selector_and_store_it(self):
        selectors = (
            ("manhattan", "manhattan"), ("euclidean", "euclidean"), ("sqeuclidean", "sqeuclidean"),
            ("chebyshev", "chebyshev"), (("minkowski", 3), ("minkowski", 3.0)),
            (("minkowski", 1), "manhattan"), (("minkowski", 2), "euclidean"),
        )
        for metric, canonical in selectors:
            for cls in (TINTO, DeepInsight, Fotomics):
                for relocate in ("lsa", "greedy"):
                    with self.subTest(cls=cls.__name__, metric=metric, relocate=relocate):
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            model = build_model(cls, metric, relocate)
                        self.assertEqual(without_size_notices(caught), [])
                        self.assertEqual(metric_attribute(model), canonical)
        for cls in (DeepInsight, Fotomics):  # the legacy boolean stays accepted where it already was
            with self.subTest(cls=cls.__name__, legacy=True):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model = make_param_model(cls, "chebyshev", relocate=True)
                self.assertEqual([w.category for w in without_size_notices(caught)], [FutureWarning])
                self.assertEqual(model._relocate, "lsa")
                self.assertEqual(model._relocate_metric, "chebyshev")
        for cls in (TINTO, DeepInsight, Fotomics):  # the attribute is always present and None by default
            model = build_model(cls)
            self.assertIsNone(metric_attribute(model))
            self.assertIn("relocate_metric" if cls is TINTO else "_relocate_metric", vars(model))
            for relocate in ("lsa", None):  # an explicit None is accepted with relocate on or off
                with self.subTest(cls=cls.__name__, explicit_none=True, relocate=relocate):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        model = build_model(cls, EXPLICIT_NONE, relocate)
                    self.assertEqual(without_size_notices(caught), [])
                    self.assertIsNone(metric_attribute(model))

    def test_rm_e03_inactive_relocate_with_a_metric_is_rejected(self):
        for metric in ("manhattan", ("minkowski", 3)):
            with self.subTest(cls="TINTO", metric=metric):
                with self.assertRaises(ValueError) as caught:
                    make_tinto(metric, relocate=None)
                self.assertIn("relocate", str(caught.exception))
            for cls in (DeepInsight, Fotomics):
                for relocate in (None, False):
                    with self.subTest(cls=cls.__name__, metric=metric, relocate=relocate):
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            with self.assertRaises(ValueError):
                                make_param_model(cls, metric, relocate=relocate)
                        self.assertEqual(caught, [])  # an invalid call emits no migration warning

    def test_rm_e04_invalid_values_are_rejected_with_the_helper_error_types(self):
        for cls in (TINTO, DeepInsight, Fotomics):
            for source in ("'cosine'", "('minkowski', 65)", "('minkowski',)"):
                with self.subTest(cls=cls.__name__, value=source):
                    with self.assertRaises(ValueError):
                        build_model(cls, _ev(source))
            for source in ("['manhattan']", "1", "True", "('minkowski', '3')"):
                with self.subTest(cls=cls.__name__, value=source):
                    with self.assertRaises(TypeError):
                        build_model(cls, _ev(source))

    def test_rm_e05_existing_relocate_errors_keep_precedence(self):
        def outcome(make):
            try:
                make()
            except Exception as exc:  # noqa: BLE001 - the type and the message are compared
                return type(exc), str(exc)
            raise AssertionError("no error raised")

        # Only cases whose pre-existing check provably runs before the selector is validated
        # (TINTO: relocate config and algorithm; DeepInsight: algorithm_rd and relocate normalization).
        # Fotomics is excluded on purpose: its own outliers_treatment check runs after the selector.
        cases = {
            "tinto_algorithm": lambda m: make_tinto(m, algorithm="bogus"),
            "tinto_relocate_type": lambda m: make_tinto(m, relocate=1),
            "di_algorithm_rd": lambda m: make_param_model(DeepInsight, m, algorithm_rd="bogus"),
            "di_relocate_value": lambda m: make_param_model(DeepInsight, m, relocate="nearest"),
        }
        for name, make in cases.items():
            with self.subTest(case=name):
                reference = outcome(lambda: make(None))
                self.assertEqual(outcome(lambda: make("manhattan")), reference)
                self.assertEqual(outcome(lambda: make("cosine")), reference)

        # Fotomics, ratified exception: its own outliers_treatment check runs after the selector, so only
        # a call that combines both new and old errors (no old call could) reports the selector first.
        def quiet_outcome(metric):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = outcome(lambda: make_param_model(Fotomics, metric, outliers_treatment="bogus"))
            self.assertEqual(caught, [])
            return result

        legacy = quiet_outcome(None)
        self.assertIs(legacy[0], ValueError)
        self.assertIn("outliers treatment", legacy[1])
        self.assertEqual(quiet_outcome(EXPLICIT_NONE), legacy)
        self.assertEqual(quiet_outcome("manhattan"), legacy)  # a valid selector leaves the old error
        dual = quiet_outcome("cosine")
        self.assertIs(dual[0], ValueError)
        self.assertIn("relocate_metric", dual[1])
        self.assertNotIn("outliers treatment", dual[1])

    def test_rm_e06_tinto_fit_per_selector_keeps_the_invariants(self):
        reference = None
        for metric, metric_id in zip((None,) + METRICS, ("native",) + METRIC_IDS):
            with self.subTest(metric=metric_id):
                effective = "sqeuclidean" if metric is None else metric
                model = make_tinto(metric)
                model.fit(x1_frame())
                coords = model.pos_pixel_caract
                self.assertEqual(len({tuple(row) for row in coords.tolist()}), 5)
                self.assertEqual(float(model.m.sum()), 5.0)
                self.assertEqual(model._relocate_fit_mode, "lsa")
                q = tinto_q(model)
                best = tinto_exhaustive_min(effective, q.tolist(), 3)
                assert_cost_equal(self, tinto_layout_cost(effective, q, coords.tolist()), best)
                columns = list(model.coordinates_.columns)
                if reference is None:
                    reference = (columns, model.obtain_coord.copy(), model.initial_coordinates.copy())
                self.assertEqual(columns, reference[0])  # the public schema does not expose the metric
                np.testing.assert_array_equal(model.obtain_coord, reference[1])  # same embedding
                np.testing.assert_array_equal(model.initial_coordinates, reference[2])

    def test_rm_e07_tinto_explicit_sqeuclidean_equals_native(self):
        data = x1_frame()
        outputs = {}
        for label, metric in (("omitted", None), ("explicit_none", EXPLICIT_NONE), ("sqeuclidean", "sqeuclidean")):
            folder = self.root / label
            self.assertFalse(folder.exists())
            model = make_tinto(metric, format="both")
            model.fit_transform(data, str(folder))
            self.assertEqual(model.relocate_metric, "sqeuclidean" if label == "sqeuclidean" else None)
            outputs[label] = (model.pos_pixel_caract.copy(), model.m.copy(), export_snapshot(folder))
            log_hashes(f"E07/TINTO/{label}", outputs[label][2])
        for label in ("explicit_none", "sqeuclidean"):
            with self.subTest(variant=label):
                np.testing.assert_array_equal(outputs[label][0], outputs["omitted"][0])
                np.testing.assert_array_equal(outputs[label][1], outputs["omitted"][1])
                assert_exports_equal(self, outputs[label][2], outputs["omitted"][2], data, (3, 3), 0.0)

    def check_param_layout(self, metric, model, pixels):
        n_winners = 14
        got = positions_as_pixels(model._features_positions)
        self.assertEqual(got[:n_winners], pixels[:n_winners])  # only the losers move
        self.assertEqual(len(set(got)), 16)
        self.assertEqual(set(got[n_winners:]), set(E4_EMPTIES))
        effective = "manhattan" if metric is None else metric
        weights = [1.5, 1.5]
        produced = layout_cost(
            effective, pixels, [(n_winners + k, got[n_winners + k], weights[k]) for k in range(2)]
        )
        best = exhaustive_losers_min(effective, pixels[n_winners:], weights, list(E4_EMPTIES))
        assert_cost_equal(self, produced, best)
        return got

    def test_rm_e08_e09_param_encoders_per_selector_on_the_collision_fixture(self):
        # F-E4: A=(0,2) and B=(3,3) lose their pixels; T1=(0,1), T2=(0,0). Unweighted totals of
        # P1=(A->T1,B->T2) / P2=(A->T2,B->T1): d1 7/7 tie, d2 5.2426/5.6056, d2^2 19/17, dinf 4/5,
        # p=3 4.7798/5.2711. So d2, dinf and p=3 choose P1; d2^2 chooses P2; d1 is a tie.
        p1 = {14: (0, 1), 15: (0, 0)}
        p2 = {14: (0, 0), 15: (0, 1)}
        reference = {}
        for cls in (DeepInsight, Fotomics):
            for metric, metric_id in zip((None,) + METRICS, ("native",) + METRIC_IDS):
                with self.subTest(cls=cls.__name__, metric=metric_id):
                    model, recorder, pixels = self.fit_param(cls, metric)
                    got = self.check_param_layout(metric, model, pixels)
                    moved = {14: got[14], 15: got[15]}
                    if metric_id in ("euclidean", "chebyshev", "minkowski3"):
                        self.assertEqual(moved, p1)
                    if metric_id == "sqeuclidean":
                        self.assertEqual(moved, p2)
                    if metric_id in ("manhattan", "native"):
                        self.assertIn(moved, (p1, p2))
                    # one relevance assigner, with the canonical metric; the initial assigner gets none
                    self.assertEqual(recorder.relevance_calls(), [{"algorithm": "lsa", "relocate_metric": metric}])
                    self.assertEqual(len(recorder.initial_calls()), 1)
                    self.assertNotIn("relocate_metric", recorder.initial_calls()[0])
                    self.assertEqual(len(recorder.assign_inputs), 1)
                    # the relocation input (initial positions + relevance), the embedding, the relevance
                    # and the public schema do not depend on the metric
                    snapshot = (
                        recorder.assign_inputs[0][0],
                        model._features_coord.copy(),
                        model._features_relevance.copy(),
                    )
                    columns = list(model.coordinates_.columns)
                    if cls not in reference:
                        reference[cls] = (snapshot, columns)
                    for got_array, want_array in zip(snapshot, reference[cls][0]):
                        np.testing.assert_array_equal(got_array, want_array)
                    self.assertEqual(columns, reference[cls][1])

    def test_rm_e10_param_encoders_explicit_manhattan_equals_native(self):
        variants = (
            ("omitted", None, None),
            ("explicit_none", EXPLICIT_NONE, None),
            ("manhattan", "manhattan", "manhattan"),
            ("alias", ("minkowski", 1), "manhattan"),
        )
        for cls in (DeepInsight, Fotomics):
            coords, relevance, pixels = build_collision_fixture(E4_DIM, E4_EMPTIES, E4_LOSERS)
            frame = features_frame(len(pixels))
            outputs = {}
            for label, metric, canonical in variants:
                folder = self.root / f"{cls.__name__}_{label}"
                self.assertFalse(folder.exists())
                model = make_param_model(cls, metric, format="both")
                with patched_geometry(cls, coords, relevance):
                    model.fit_transform(frame, str(folder))
                self.assertEqual(model._relocate_metric, canonical)
                outputs[label] = (model._features_positions.copy(), export_snapshot(folder))
                log_hashes(f"E10/{cls.__name__}/{label}", outputs[label][1])
            for label in ("explicit_none", "manhattan", "alias"):
                with self.subTest(cls=cls.__name__, variant=label):
                    np.testing.assert_array_equal(outputs[label][0], outputs["omitted"][0])
                    assert_exports_equal(self, outputs[label][1], outputs["omitted"][1], frame, (E4_DIM, E4_DIM), None)

    def test_rm_e11_without_collisions_the_metric_is_configured_but_never_used(self):
        for cls in (DeepInsight, Fotomics):
            for metric in (None, "chebyshev"):
                with self.subTest(cls=cls.__name__, metric=metric):
                    model, recorder, pixels = self.fit_param(cls, metric, losers=(), empties=())
                    self.assertEqual(recorder.relevance_calls(), [])  # no RelevanceAssigner is created
                    self.assertEqual(recorder.assign_inputs, [])
                    self.assertEqual(positions_as_pixels(model._features_positions), pixels)
                    self.assertEqual(model._relocate_metric, metric)  # still stored and persistable

    def test_rm_e12_pixel_centroids_initial_assignment_does_not_receive_the_metric(self):
        # 16 features on 16 pixels: the initial assigner runs its real direct assignment (no clustering),
        # whose unique optimum is one feature per pixel, so there is no collision to relocate.
        real_init = assigner_module.RelevanceAssigner.__init__
        real_table = assigner_module.RelevanceAssigner._compute_cost_table
        for cls in (DeepInsight, Fotomics):
            for metric in (None, "chebyshev"):
                with self.subTest(cls=cls.__name__, metric=metric):
                    built, costed = [], []

                    def counted_init(instance, *args, **kwargs):
                        built.append(instance)
                        real_init(instance, *args, **kwargs)

                    def counted_table(instance, *args, **kwargs):
                        costed.append(instance)
                        return real_table(instance, *args, **kwargs)

                    with patch.object(assigner_module.RelevanceAssigner, "__init__", counted_init), patch.object(
                        assigner_module.RelevanceAssigner, "_compute_cost_table", counted_table
                    ), patch.object(
                        assigner_module, "relocation_cost_matrix", side_effect=AssertionError("no relocation cost")
                    ), patch.object(
                        assigner_module, "BisectingKMeans", side_effect=AssertionError("no clustering")
                    ):
                        model, recorder, pixels = self.fit_param(
                            cls, metric, losers=(), empties=(), assignment_method="pixel_centroids_assigner"
                        )
                    got = positions_as_pixels(model._features_positions)
                    self.assertEqual(len(set(got)), 16)  # injective
                    self.assertEqual(got, pixels)
                    self.assertEqual(built, [])  # no RelevanceAssigner is constructed
                    self.assertEqual(costed, [])  # no relocation cost, native or selected
                    self.assertEqual(recorder.relevance_calls(), [])
                    self.assertEqual(recorder.assign_inputs, [])
                    initial = recorder.initial_calls()
                    self.assertEqual(len(initial), 1)
                    self.assertNotIn("relocate_metric", initial[0])
                    self.assertEqual(model._relocate_metric, metric)

    def test_rm_e13_fit_hooks_revalidate_a_mutated_selector_without_touching_the_state(self):
        # The hooks are called directly: the lifecycle of AbstractImageMethod.fit changes bookkeeping
        # attributes before _fitAlg and no global atomicity of fit is claimed.
        for cls in (TINTO, DeepInsight, Fotomics):
            data = x1_frame() if cls is TINTO else features_frame(16)
            for label, bad, error in HOOK_MUTATIONS:
                with self.subTest(cls=cls.__name__, mutation=label, fitted=False):
                    model = build_model(cls)
                    edit_selector(model, bad)
                    frozen = freeze_state(model)
                    with forbidden_work():
                        with self.assertRaises(error):
                            model._fitAlg(data, None)
                    assert_state_untouched(self, model, frozen)
        # Previously fitted models in a consistent state.
        cases = [(cls, label, bad, error, "lsa") for cls in (TINTO, DeepInsight, Fotomics)
                 for label, bad, error in HOOK_MUTATIONS]
        # A fitted TINTO whose recorded solver is "greedy": the marker is written by the test over an lsa
        # layout, because the optional backend is never run.
        cases.append((TINTO, "unknown_name", "cosine", ValueError, "greedy"))
        for index, (cls, label, bad, error, solver) in enumerate(cases):
            with self.subTest(cls=cls.__name__, mutation=label, fitted=True, solver=solver):
                if cls is TINTO:
                    model, data = make_tinto("euclidean"), x1_frame()
                    model.fit(data)
                    if solver == "greedy":
                        model.relocate = model._relocate_fit_mode = "greedy"
                else:
                    model, _, _ = self.fit_param(cls, "euclidean")
                    data = features_frame(16)
                folder = self.root / f"hook_{index}"
                model.transform(data, str(folder / "before"))
                public = copy.deepcopy((model.coordinates_, model.spatial_metadata_))
                fitted_values = dict(vars(model))  # state before the edit
                edited = edit_selector(model, bad)
                self.assertEqual({k for k, v in vars(model).items() if v is not fitted_values[k]}, edited)
                frozen = freeze_state(model)  # state before the call
                with forbidden_work():
                    with self.assertRaises(error):
                        model._fitAlg(data, None)
                assert_state_untouched(self, model, frozen)
                if cls is TINTO:
                    self.assertEqual(model._relocate_fit_mode, solver)
                # The test (not the product) undoes its own edit: the fitted model is still usable.
                for name in edited:
                    setattr(model, name, fitted_values[name])
                assert_same_value(self, (model.coordinates_, model.spatial_metadata_), public)
                model.transform(data, str(folder / "after"))
                self.assertEqual(npy_bytes(folder / "before"), npy_bytes(folder / "after"))

    def test_rm_e13b_a_rejected_relocate_configuration_still_drops_the_fit_marker(self):
        # Pre-existing behaviour of the TINTO hook, kept: its own configuration error comes first and
        # invalidates the marker, even when the selector is invalid too.
        for label, name, value in (("relocate_value", "relocate", "nearest"), ("algorithm", "algorithm", "t-SNE")):
            for metric in ("euclidean", "cosine"):
                with self.subTest(case=label, metric=metric):
                    model, data = make_tinto("euclidean"), x1_frame()
                    model.fit(data)
                    setattr(model, name, value)
                    model.relocate_metric = metric
                    frozen = freeze_state(model)
                    with forbidden_work():
                        with self.assertRaises(ValueError) as caught:
                            model._fitAlg(data, None)
                    self.assertNotIn("relocate_metric", str(caught.exception))
                    self.assertIsNone(model._relocate_fit_mode)
                    changed = [k for k, (reference, _) in frozen.items() if vars(model)[k] is not reference]
                    self.assertEqual(changed, ["_relocate_fit_mode"])

    def test_rm_e14_greedy_without_the_backend_fails_the_same_way_with_a_metric(self):
        from TINTOlib.utils import _greedy_assignment

        for cls in (DeepInsight, Fotomics):
            messages = []
            for metric in (None, "euclidean"):
                with self.subTest(cls=cls.__name__, metric=metric):
                    with (
                        patch.object(_greedy_assignment, "_numba_kernels", _greedy_assignment._numba_kernels.__wrapped__),
                        patch.dict(sys.modules, {"numba": None}),
                    ):
                        with self.assertRaises(ImportError) as caught:
                            self.fit_param(cls, metric, relocate="greedy")
                    messages.append(str(caught.exception))
            self.assertEqual(messages[0], messages[1])
            self.assertIn("TINTOlib[greedy]", messages[0])

    def test_rm_e15_transform_is_independent_of_the_configured_metric_after_fit(self):
        # P0: the metric is a fit setting, not the provenance of the layout. Changing it after fit changes
        # nothing until the next fit, runs no solver and evaluates no relocation cost.
        for cls in (TINTO, DeepInsight, Fotomics):
            with self.subTest(cls=cls.__name__):
                if cls is TINTO:
                    model, data = make_tinto("euclidean"), x1_frame()
                    model.fit(data)
                else:
                    model, _, _ = self.fit_param(cls, "euclidean")
                    data = features_frame(16)
                first, second = self.root / f"{cls.__name__}_before", self.root / f"{cls.__name__}_after"
                layout_before = (model.pos_pixel_caract if cls is TINTO else model._features_positions).copy()
                model.transform(data, str(first))
                public = copy.deepcopy((model.coordinates_, model.spatial_metadata_))
                if cls is TINTO:
                    model.relocate_metric = ("minkowski", 3.0)
                else:
                    model._relocate_metric = ("minkowski", 3.0)
                with forbidden_work(), patch.object(cls, "_fitAlg", side_effect=AssertionError("no refit")):
                    model.transform(data, str(second))
                    layout_after = model.pos_pixel_caract if cls is TINTO else model._features_positions
                    np.testing.assert_array_equal(layout_after, layout_before)
                    coordinates, metadata = model.coordinates_, model.spatial_metadata_
                assert_same_value(self, coordinates, public[0], "coordinates_")
                assert_same_value(self, metadata, public[1], "spatial_metadata_")
                self.assertFalse([key for key in list(metadata) + list(coordinates.columns) if "metric" in key])
                self.assertEqual(npy_bytes(first), npy_bytes(second))
                for name in ("features_positions.csv", "unsupervised.csv"):
                    self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)


# ==================================================================================================
# L3: persistence
# ==================================================================================================
def state_without(path, *drop):
    with open(path, "rb") as handle:
        state = pickle.load(handle)
    for key in drop:
        state.pop(key, None)
    return state


def write_state(path, state):
    with open(path, "wb") as handle:
        pickle.dump(state, handle)


def metric_key(cls):
    return "relocate_metric" if cls is TINTO else "_relocate_metric"


class RelocateMetricPersistenceTests(_EncoderFixtures):
    def load_into(self, receiver, path):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            receiver.loadHyperparameters(str(path))
        self.assertEqual(caught, [])

    def fitted_donor(self, cls, metric):
        if cls is TINTO:
            donor = make_tinto(metric)
            donor.fit(x1_frame())
            return donor, x1_frame()
        donor, _, _ = self.fit_param(cls, metric)
        return donor, features_frame(16)

    def test_rm_p01_unfitted_round_trip(self):
        for cls in (TINTO, DeepInsight, Fotomics):
            for index, (metric, canonical) in enumerate(
                ((None, None), ("chebyshev", "chebyshev"), (("minkowski", 3), ("minkowski", 3.0)))
            ):
                with self.subTest(cls=cls.__name__, metric=metric):
                    donor = build_model(cls, metric)
                    path = self.root / f"{cls.__name__}_{index}.pkl"
                    donor.saveHyperparameters(str(path))
                    receiver = build_model(cls, "euclidean")  # preconfigured with another metric
                    self.load_into(receiver, path)
                    self.assertEqual(metric_attribute(receiver), canonical)

    def test_rm_p02_fitted_round_trip_and_transform_equality(self):
        for cls in (TINTO, DeepInsight, Fotomics):
            with self.subTest(cls=cls.__name__):
                donor, data = self.fitted_donor(cls, "euclidean")
                path = self.root / f"{cls.__name__}_fitted.pkl"
                donor.saveHyperparameters(str(path))
                receiver = build_model(cls, "chebyshev")
                self.load_into(receiver, path)
                self.assertEqual(metric_attribute(receiver), "euclidean")
                with patch.object(tinto_module, "solve_tinto_e2_relocation", side_effect=AssertionError), patch.object(
                    assigner_module.AssignerFactory, "get_assigner", side_effect=AssertionError
                ):
                    donor.transform(data, str(self.root / f"{cls.__name__}_donor"))
                    receiver.transform(data, str(self.root / f"{cls.__name__}_receiver"))
                self.assertEqual(
                    npy_bytes(self.root / f"{cls.__name__}_donor"), npy_bytes(self.root / f"{cls.__name__}_receiver")
                )

    def test_rm_p03_states_without_the_key_load_as_none_and_do_not_inherit(self):
        for cls in (TINTO, DeepInsight, Fotomics):
            for fitted in (False, True):
                with self.subTest(cls=cls.__name__, fitted=fitted):
                    if fitted:
                        donor, _ = self.fitted_donor(cls, "euclidean")
                    else:
                        donor = build_model(cls, "euclidean")
                    path = self.root / f"{cls.__name__}_{fitted}.pkl"
                    donor.saveHyperparameters(str(path))
                    legacy_path = self.root / f"{cls.__name__}_{fitted}_legacy.pkl"
                    write_state(legacy_path, state_without(path, metric_key(cls)))
                    receiver = build_model(cls, "sqeuclidean")
                    self.load_into(receiver, legacy_path)
                    self.assertIsNone(metric_attribute(receiver))
                    self.assertIn(metric_key(cls), vars(receiver))
        # A TINTO state that lost its mode never inherits the receiver's mode: a metric without any
        # recorded mode is inconsistent, and a modeless state without a metric keeps the legacy migration.
        donor = make_tinto("euclidean")
        path = self.root / "tinto_modeless.pkl"
        donor.saveHyperparameters(str(path))
        write_state(self.root / "tinto_modeless_dropped.pkl", state_without(path, "relocate"))
        receiver = make_tinto("chebyshev")
        with self.assertRaises(ValueError):
            receiver.loadHyperparameters(str(self.root / "tinto_modeless_dropped.pkl"))
        write_state(self.root / "tinto_legacy_none.pkl", state_without(path, "relocate", "relocate_metric"))
        receiver = make_tinto("chebyshev")
        self.load_into(receiver, self.root / "tinto_legacy_none.pkl")
        self.assertIsNone(receiver.relocate)
        self.assertIsNone(receiver.relocate_metric)

    def test_rm_p04_invalid_states_are_rejected_before_any_receiver_mutation(self):
        for cls in (TINTO, DeepInsight, Fotomics):
            donor = build_model(cls, "euclidean")
            path = self.root / f"{cls.__name__}_donor.pkl"
            donor.saveHyperparameters(str(path))
            mode_key = "relocate" if cls is TINTO else "_relocate"
            mutations = {
                "unknown_name": {metric_key(cls): "cosine"},
                "wrong_type": {metric_key(cls): ["manhattan"]},
                "bad_p": {metric_key(cls): ("minkowski", 65)},
                "metric_without_active_relocate": {mode_key: None},
            }
            for label, changes in mutations.items():
                with self.subTest(cls=cls.__name__, case=label):
                    state = state_without(path)
                    state.update(changes)
                    bad = self.root / f"{cls.__name__}_{label}.pkl"
                    write_state(bad, state)
                    receiver = build_model(cls, "sqeuclidean")
                    before = dict(vars(receiver))
                    with self.assertRaises((ValueError, TypeError)):
                        receiver.loadHyperparameters(str(bad))
                    after = dict(vars(receiver))
                    self.assertEqual(set(before), set(after))
                    for key in before:
                        self.assertIs(before[key], after[key], key)

            # A fitted receiver that holds a certified relevance view: a rejected load leaves every attribute,
            # identity and view untouched, and reads the saved state exactly once.
            fitted, _ = self.fitted_donor(cls, "sqeuclidean")
            rejected = dict(mutations)
            rejected["bad_fitted_type"] = {"_fitted": "yes"}
            rejected["bad_format_type"] = {"format": 5}
            rejected["png_clip_with_npy"] = {"png_clip": (0.0, 1.0), "format": "npy"}
            if cls is DeepInsight:
                rejected["unknown_algorithm_rd"] = {"_DeepInsight__algorithm_rd": "UMAP"}
            for label, changes in rejected.items():
                with self.subTest(cls=cls.__name__, case=label, receiver="fitted"):
                    state = state_without(path)
                    state.update(changes)
                    bad = self.root / f"{cls.__name__}_{label}_onto_fitted.pkl"
                    write_state(bad, state)
                    view = None
                    if cls is not TINTO:
                        self.assertEqual(fitted._coord02_relevance_provenance, (1, "lsa", "avg"))
                        view = fitted.feature_relevance_
                        self.assertIsNotNone(view)
                    before = dict(vars(fitted))
                    with patch.object(
                        image_io_module, "_load_hyperparameters_dict",
                        wraps=image_io_module._load_hyperparameters_dict,
                    ) as reads:
                        with self.assertRaises((ValueError, TypeError)):
                            fitted.loadHyperparameters(str(bad))
                    self.assertEqual(reads.call_count, 1)
                    self.assertEqual(list(vars(fitted)), list(before))
                    for key in before:
                        self.assertIs(before[key], vars(fitted)[key], key)
                    if view is not None:
                        pd.testing.assert_frame_equal(view, fitted.feature_relevance_)

            # A failure after the overlay has started is different: the exception passes through unchanged
            # and the relevance view is withdrawn.
            if cls is not TINTO:
                with self.subTest(cls=cls.__name__, case="late_overlay_failure"):
                    good = self.root / f"{cls.__name__}_fitted_receiver.pkl"
                    fitted.saveHyperparameters(str(good))
                    boom = RuntimeError("late overlay")
                    with patch.object(coordinates_module, "check_persisted_coord_flag", side_effect=boom):
                        with self.assertRaises(RuntimeError) as raised:
                            fitted.loadHyperparameters(str(good))
                    self.assertIs(raised.exception, boom)
                    self.assertIsNone(fitted._coord02_relevance_provenance)
                    self.assertIsNone(fitted.feature_relevance_)

    def test_rm_p05_png_bridge_coexists_with_the_metric_key(self):
        for cls in (TINTO, DeepInsight, Fotomics):
            donor = build_model(cls, "chebyshev")
            path = self.root / f"{cls.__name__}_png.pkl"
            donor.saveHyperparameters(str(path))
            single = state_without(path)
            self.assertIn("png_clip", single)
            self.assertNotIn("png_range", single)
            two_field = dict(single, png_clip=False, png_range=None)
            for label, state in (("single_parameter", single), ("two_field", two_field)):
                with self.subTest(cls=cls.__name__, schema=label):
                    target = self.root / f"{cls.__name__}_{label}.pkl"
                    write_state(target, state)
                    receiver = build_model(cls, None)
                    self.load_into(receiver, target)
                    self.assertEqual(metric_attribute(receiver), "chebyshev")
                    self.assertIsNone(receiver.png_clip)
                    self.assertNotIn("png_range", vars(receiver))

    def test_rm_p06_fitted_tinto_state_without_the_key_passes_the_required_keys_check(self):
        self.assertNotIn("relocate_metric", relocate_module.REQUIRED_TINTO_ACTIVE_PIPELINE_KEYS)
        donor = make_tinto("euclidean")
        donor.fit(x1_frame())
        path = self.root / "tinto_fitted.pkl"
        donor.saveHyperparameters(str(path))
        write_state(self.root / "tinto_fitted_legacy.pkl", state_without(path, "relocate_metric"))
        receiver = make_tinto("chebyshev")
        self.load_into(receiver, self.root / "tinto_fitted_legacy.pkl")
        self.assertIsNone(receiver.relocate_metric)
        self.assertEqual(receiver.relocate, "lsa")
        np.testing.assert_array_equal(receiver.pos_pixel_caract, donor.pos_pixel_caract)

    def test_rm_p07_unfitted_tinto_keeps_its_configured_metric_through_save(self):
        donor = make_tinto(("minkowski", 3))
        self.assertFalse(donor._is_model_fitted())
        path = self.root / "tinto_unfitted.pkl"
        donor.saveHyperparameters(str(path))
        receiver = make_tinto(None)
        self.load_into(receiver, path)
        self.assertEqual(receiver.relocate_metric, ("minkowski", 3.0))
        self.assertEqual(receiver.relocate, "lsa")
        self.assertIsNone(receiver._relocate_fit_mode)


# ==================================================================================================
# Differential against the authenticated BASE tree (new fixtures, isolated subprocess)
# ==================================================================================================
_BASE_WORKER = r'''
import hashlib, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

payload = json.loads(sys.stdin.read())
base = Path(payload["base"]).resolve(strict=True)
sys.path.insert(0, str(base))
task = payload["task"]
out = {"task": task}


def collect_npy(folder):
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(folder).rglob("*.npy"))
    }


if task == "assigner":
    import TINTOlib.utils.assigner as assigner_module
    data = np.array(payload["features_data"], dtype=np.float64)
    assigner = assigner_module.RelevanceAssigner("relevance_assigner", payload["algorithm"])
    out["positions"] = np.asarray(assigner.assign(data, payload["dim"])).tolist()
elif task == "solver":
    from TINTOlib.utils.relocate import solve_tinto_e2_relocation
    result = solve_tinto_e2_relocation(
        np.array(payload["X"], dtype=np.float64), pixels=payload["pixels"], random_seed=1, solver=payload["solver"]
    )
    out["arrays"] = [np.asarray(a).tolist() for a in result]
    out["dtypes"] = [str(np.asarray(a).dtype) for a in result]
elif task in ("encode", "legacy_states"):
    from TINTOlib.deepInsight import DeepInsight
    from TINTOlib.fotomics import Fotomics
    from TINTOlib.tinto import TINTO
    classes = {"DeepInsight": DeepInsight, "Fotomics": Fotomics, "TINTO": TINTO}
    if task == "encode":
        cls = classes[payload["cls"]]
        if payload.get("coords") is not None:
            coords = np.array(payload["coords"], dtype=np.float64)
            relevance = np.array(payload["relevance"], dtype=np.float64)
            cls._get_features_coords = lambda self, x: coords.copy()
            cls._compute_relevance = lambda self, x=None, features_coord=None: relevance.copy()
        model = cls(**payload["kwargs"])
        frame = pd.DataFrame(payload["data"], columns=payload["columns"])
        model.fit_transform(frame, payload["folder"])
        out["layout"] = np.asarray(
            model.pos_pixel_caract if payload["cls"] == "TINTO" else model._features_positions
        ).tolist()
        out["npy"] = collect_npy(payload["folder"])
    else:
        frame = pd.DataFrame(payload["data"], columns=payload["columns"])
        tinto = TINTO(**payload["tinto_kwargs"])
        tinto.fit(frame)
        tinto.saveHyperparameters(os.path.join(payload["dir"], "tinto_fitted.pkl"))
        tinto.transform(frame, payload["tinto_folder"])
        out["npy"] = collect_npy(payload["tinto_folder"])
        out["layout"] = np.asarray(tinto.pos_pixel_caract).tolist()
        for name in ("DeepInsight", "Fotomics"):
            model = classes[name](**payload["param_kwargs"])
            model.saveHyperparameters(os.path.join(payload["dir"], name + "_unfitted.pkl"))
out["modules_outside_base"] = sorted(
    str(Path(m.__file__).resolve())
    for name, m in sys.modules.items()
    if (name == "TINTOlib" or name.startswith("TINTOlib.")) and getattr(m, "__file__", None)
    and base not in Path(m.__file__).resolve().parents
)
print(json.dumps(out))
'''


BASE_WORKER_TIMEOUT_S = 600  # hang guard of one BASE subprocess, not an execution budget


def x1_tinto_optimum(pixels):
    """Independent E2 cost table of F-X1, its exhaustive minimum and whether only one injection reaches it."""
    z = PCA(n_components=2, random_state=1).fit(X1.T).transform(X1.T)
    centered = z - z.mean(axis=0, keepdims=True)
    maxi = math.ceil(float(np.sqrt((centered * centered).sum(axis=1)).max()))
    q = np.abs((centered - np.array([-maxi, maxi], dtype=np.float64)) / (2.0 * maxi) * (pixels - 1))
    cells = np.array([(r, c) for r in range(pixels) for c in range(pixels)], dtype=np.float64)
    table = ((q[:, None, :] - cells[None, :, :]) ** 2).sum(axis=2)
    costs = [float(sum(table[i, j] for i, j in enumerate(chosen)))
             for chosen in itertools.permutations(range(pixels * pixels), X1.shape[1])]
    best = min(costs)
    optima = sum(math.isclose(c, best, rel_tol=1e-12, abs_tol=1e-12) for c in costs)
    return table, best, optima == 1


def assert_tinto_tie_exports(case, got, want, got_layout, want_layout, frame, shape):
    """Two different optimal TINTO layouts of the same data: each export must follow its own layout."""
    assert_export_schema(case, got, frame, shape, 0.0)
    assert_export_schema(case, want, frame, shape, 0.0)
    values = frame.to_numpy()
    for snapshot, layout in ((got, got_layout), (want, want_layout)):
        positions = snapshot["features_positions.csv"]["table"]
        case.assertEqual(positions[["row", "column"]].values.tolist(), layout)
        for index in range(len(frame)):
            raster = np.zeros(shape, dtype=np.float64)
            for feature, (r, c) in enumerate(layout):
                raster[r, c] = values[index, feature]
            np.testing.assert_array_equal(snapshot[f"npy/images/{index:06d}.npy"]["array"], raster)
    cells = [(r, c) for r in range(shape[0]) for c in range(shape[1])]
    free_got = [cell for cell in cells if list(cell) not in got_layout]
    free_want = [cell for cell in cells if list(cell) not in want_layout]
    for index in range(len(frame)):
        name = f"png/images/{index:06d}.png"
        a, b = got[name], want[name]
        case.assertEqual((a["mode"], a["size"]), (b["mode"], b["size"]), name)
        for (r, c), (u, v) in zip(got_layout, want_layout):
            np.testing.assert_array_equal(a["pixels"][r, c], b["pixels"][u, v], err_msg=name)
        for r, c in free_got:
            np.testing.assert_array_equal(a["pixels"][r, c], b["pixels"][free_want[0]], err_msg=name)
        for r, c in free_want:
            np.testing.assert_array_equal(b["pixels"][r, c], b["pixels"][free_want[0]], err_msg=name)
    for name in ("image_exports.csv", "unsupervised.csv"):
        case.assertEqual(got[name]["bytes"], want[name]["bytes"], name)


class RelocateMetricBaseDifferentialTests(unittest.TestCase):
    def setUp(self):
        raw = os.environ.get(BASE_ENV, "").strip()
        if not raw:
            if STRICT:
                self.fail(f"{BASE_ENV} is required in a strict campaign")
            self.skipTest(f"{BASE_ENV} not provided")
        self.base = Path(raw).resolve(strict=True)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        # The candidate must not be BASE itself, and no output may land inside BASE.
        self.assertNotIn(self.base, Path(tinto_module.__file__).resolve().parents)
        self.assertNotIn(self.base, self.root.resolve().parents)

    def run_base(self, payload):
        payload = dict(payload, base=str(self.base))
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _BASE_WORKER],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=False,
            timeout=BASE_WORKER_TIMEOUT_S,  # TimeoutExpired is a test error
        )
        self.assertEqual(proc.returncode, 0, f"BASE worker failed:\n{proc.stdout}\n{proc.stderr}")
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(result["modules_outside_base"], [])
        return result

    def test_rm_a01_default_assigner_equals_base(self):
        for dim, empties, losers in ((EX2_DIM, EX2_EMPTIES, EX2_LOSERS), (A2_DIM, A2_EMPTIES, A2_LOSERS)):
            data, _ = relevance_input(dim, empties, losers)
            with self.subTest(dim=dim):
                base = self.run_base(
                    {"task": "assigner", "features_data": data.tolist(), "dim": dim, "algorithm": "lsa"}
                )
                _, candidate = run_relevance(data, dim, None)
                self.assertEqual(candidate.tolist(), base["positions"])

    def test_rm_s01_default_solver_equals_base(self):
        for pixels in (3, 4):
            with self.subTest(pixels=pixels):
                base = self.run_base(
                    {"task": "solver", "X": X1.tolist(), "pixels": pixels, "solver": "lsa"}
                )
                candidate = relocate_module.solve_tinto_e2_relocation(X1, pixels=pixels, random_seed=1, solver="lsa")
                for got, want, dtype in zip(candidate, base["arrays"], base["dtypes"]):
                    self.assertEqual(str(np.asarray(got).dtype), dtype)
                    self.assertEqual(np.asarray(got).tolist(), want)

    def candidate_encode(self, cls, kwargs, frame, folder, geometry=None):
        model = (TINTO if cls == "TINTO" else DeepInsight if cls == "DeepInsight" else Fotomics)(**kwargs)
        context = contextlib.nullcontext()
        if geometry is not None:
            context = patched_geometry(type(model), *geometry)
        with context:
            model.fit_transform(frame, str(folder))
        layout = model.pos_pixel_caract if cls == "TINTO" else model._features_positions
        return np.asarray(layout).tolist(), export_snapshot(folder)

    def test_rm_d01_default_encoders_equal_base_on_new_fixtures(self):
        # Three encoders, relocate on and off. BASE has no relocate_metric (omitted); the candidate runs
        # with the keyword omitted and with an explicit None.
        coords, relevance, pixels = build_collision_fixture(E4_DIM, E4_EMPTIES, E4_LOSERS)
        frame = features_frame(len(pixels))
        cases = []
        for relocate in ("lsa", None):
            cases.append(
                ("TINTO", dict(problem="unsupervised", transformer=None, pixels=3, blur=False,
                               format="both", relocate=relocate, random_seed=1), x1_frame(), None, (3, 3))
            )
            for cls in ("DeepInsight", "Fotomics"):
                kwargs = dict(image_dim=E4_DIM, problem="unsupervised", transformer=None, assignment_method="bin",
                              relocate=relocate, format="both", random_seed=1)
                cases.append((cls, kwargs, frame, (coords, relevance), (E4_DIM, E4_DIM)))
        for cls, kwargs, data, geometry, shape in cases:
            relocate = kwargs["relocate"]
            with self.subTest(cls=cls, relocate=relocate):
                base_folder = self.root / f"base_{cls}_{relocate}"
                payload = {
                    "task": "encode", "cls": cls, "kwargs": kwargs, "data": data.values.tolist(),
                    "columns": list(data.columns), "folder": str(base_folder),
                    "coords": None if geometry is None else geometry[0].tolist(),
                    "relevance": None if geometry is None else geometry[1].tolist(),
                }
                base = self.run_base(payload)
                base_exports = export_snapshot(base_folder)
                log_hashes(f"D01/{cls}/{relocate}/base", base_exports)
                candidates = {}
                for label, extra in (("omitted", {}), ("explicit_none", {"relocate_metric": None})):
                    layout, exports = self.candidate_encode(
                        cls, dict(kwargs, **extra), data, self.root / f"cand_{cls}_{relocate}_{label}", geometry
                    )
                    log_hashes(f"D01/{cls}/{relocate}/{label}", exports)
                    candidates[label] = (layout, exports)
                target = 0.0 if cls == "TINTO" else None
                # Omitted and explicit None are the same configuration: always exact, ties included.
                self.assertEqual(candidates["explicit_none"][0], candidates["omitted"][0])
                assert_exports_equal(self, candidates["explicit_none"][1], candidates["omitted"][1], data, shape,
                                     target)
                # Only the active TINTO route can legitimately leave the BASE layout: it now solves in canonical
                # content order, so a non-unique optimum may be broken differently. DI/FT keep exact parity here
                # (winners are strict and the two losers keep their relative order under the canonical one).
                table, best, unique = (x1_tinto_optimum(3) if cls == "TINTO" and relocate == "lsa"
                                       else (None, None, True))
                for label, (layout, exports) in candidates.items():
                    if unique:
                        self.assertEqual(layout, base["layout"])
                        assert_exports_equal(self, exports, base_exports, data, shape, target)
                        continue
                    for side in (layout, base["layout"]):
                        self.assertEqual(len({tuple(p) for p in side}), X1.shape[1])
                        self.assertTrue(all(0 <= r < 3 and 0 <= c < 3 for r, c in side))
                        cost = float(sum(table[i, r * 3 + c] for i, (r, c) in enumerate(side)))
                        self.assertTrue(math.isclose(cost, best, rel_tol=1e-12, abs_tol=1e-12), (label, cost, best))
                    assert_tinto_tie_exports(self, exports, base_exports, layout, base["layout"], data, shape)

    def test_rm_p03b_states_saved_by_base_load_with_a_none_metric(self):
        state_dir = self.root / "base_states"
        state_dir.mkdir()
        tinto_kwargs = dict(problem="unsupervised", transformer=None, pixels=3, blur=False, format="npy",
                            relocate="lsa", random_seed=1)
        param_kwargs = dict(image_dim=E4_DIM, problem="unsupervised", transformer=None, assignment_method="bin",
                            relocate="lsa", format="npy", random_seed=1)
        base = self.run_base({
            "task": "legacy_states", "data": X1.tolist(), "columns": list(x1_frame().columns),
            "dir": str(state_dir), "tinto_folder": str(self.root / "base_tinto_out"),
            "tinto_kwargs": tinto_kwargs, "param_kwargs": param_kwargs,
        })
        receiver = make_tinto("chebyshev")
        receiver.loadHyperparameters(str(state_dir / "tinto_fitted.pkl"))
        self.assertIsNone(receiver.relocate_metric)
        self.assertEqual(receiver.pos_pixel_caract.tolist(), base["layout"])
        receiver.transform(x1_frame(), str(self.root / "cand_tinto_out"))
        got = {k: hashlib.sha256(v).hexdigest() for k, v in npy_bytes(self.root / "cand_tinto_out").items()}
        self.assertEqual(got, base["npy"])
        for name, cls in (("DeepInsight", DeepInsight), ("Fotomics", Fotomics)):
            with self.subTest(cls=name):
                receiver = make_param_model(cls, "chebyshev")
                receiver.loadHyperparameters(str(state_dir / f"{name}_unfitted.pkl"))
                self.assertIsNone(receiver._relocate_metric)
                self.assertEqual(receiver._relocate, "lsa")


if __name__ == "__main__":
    unittest.main()
