"""Prospective unit tests for TINTOlib 1.4.2 Phase R (RELOCATE-TIE-01).

Covers canonical feature-identity ordering for active relocation tie-breaking in
``TINTO`` (E2 global assignment), ``DeepInsight``, and ``Fotomics`` (``RelevanceAssigner``):

- R1: Ephemeral canonical identity helper (content SHA-256 primary, typed label secondary,
  fallbacks, endianness, signed zero, heterogeneous dtypes, exact large integers).
- R2: Bound ``RelevanceAssigner`` (multi-group collisions, exact vs 1-ULP near-tie keeper
  selection, metrics, exhaustive brute-force LSA oracle, permutation equivariance,
  out-of-order solver indices, atomicity, legacy unbound preservation).
- R3: ``solve_tinto_e2_relocation`` with internal ``_feature_order`` (PCA stub geometry
  preservation, exact/near/unique-optimum matrices, exhaustive brute-force LSA oracle,
  rectangular grids, permutation equivariance, solver remapping, direct legacy fallback).
- R4: Effective encoder integration in ``DeepInsight``, ``Fotomics``, and ``TINTO``
  (post-transformer ``x`` binding, no-collision / ``relocate=None`` isolation,
  ``PixelsCentroidsAssigner`` isolation, unchanged signatures, lazy greedy guard,
  zero persisted hash/order attributes).
- R5: Native greedy backend (optional ``numba`` guard, permutation equivariance under fixed
  seed, repeatability, global NumPy/Python RNG invariance, role/seed preservation, and
  pre-fixed uncanonicalized vs canonicalized ``COST_COMPARISON`` fixtures).
- R6: Persistence and export (save/load into fresh and pre-fitted receivers without helper,
  hashing, solver, fit, or JIT; NPY/PNG/both/CSV/``coordinates_`` parity; refit freshness;
  synthetic legacy state compatibility; active TINTO transform schema order guard).

Self-contained with small synthetic fixtures only; zero external datasets, zero private
A/B artifacts, and zero third-party greedy solvers.
"""

from __future__ import annotations

import inspect
import itertools
import json
import math
import os
import pickle
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import MinMaxScaler

from TINTOlib import paramImageMethod as param_module
from TINTOlib import tinto as tinto_module
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.fotomics import Fotomics
from TINTOlib.paramImageMethod import ParamImageMethod
from TINTOlib.tinto import TINTO
from TINTOlib.utils import _greedy_assignment as greedy_module
from TINTOlib.utils import assigner as assigner_module
from TINTOlib.utils import constants
from TINTOlib.utils import relocate as relocate_module
from TINTOlib.utils.assigner import AssignerFactory, RelevanceAssigner
from TINTOlib.utils.relocate import (
    _canonical_column_content_digest,
    _canonical_feature_order,
    _canonical_label_key,
    _validate_canonical_feature_order,
    solve_tinto_e2_relocation,
)

# --------------------------------------------------------------------------------------------------
# Independent mathematical oracles and fixed synthetic fixtures (defined up front, no cherry-picking)
# --------------------------------------------------------------------------------------------------

ALL_METRICS = (
    None,
    "manhattan",
    "euclidean",
    "sqeuclidean",
    "chebyshev",
    ("minkowski", 3),
)

# Fixed 10 permutations for 6-feature fixtures (deterministic, non-cherry-picked).
PERMS_6 = (
    (0, 1, 2, 3, 4, 5),
    (5, 4, 3, 2, 1, 0),
    (2, 0, 4, 1, 5, 3),
    (3, 5, 1, 4, 0, 2),
    (1, 3, 5, 0, 2, 4),
    (4, 2, 0, 5, 3, 1),
    (0, 5, 1, 4, 2, 3),
    (5, 0, 4, 1, 3, 2),
    (2, 3, 0, 5, 1, 4),
    (4, 1, 3, 2, 5, 0),
)

# Fixed 10 permutations for 5-feature fixtures.
PERMS_5 = (
    (0, 1, 2, 3, 4),
    (4, 3, 2, 1, 0),
    (2, 0, 4, 1, 3),
    (3, 1, 4, 0, 2),
    (1, 4, 0, 3, 2),
    (4, 0, 3, 2, 1),
    (0, 4, 1, 3, 2),
    (2, 4, 3, 1, 0),
    (3, 2, 0, 4, 1),
    (1, 2, 3, 4, 0),
)


def _numba_available() -> bool:
    try:
        import numba  # noqa: F401
        return True
    except ImportError:
        return False


def _phi(metric, dr: float, dc: float) -> float:
    adr, adc = abs(float(dr)), abs(float(dc))
    if metric == "manhattan":
        return adr + adc
    if metric == "euclidean":
        return math.hypot(adr, adc)
    if metric == "sqeuclidean":
        return adr * adr + adc * adc
    if metric == "chebyshev":
        return max(adr, adc)
    if isinstance(metric, tuple) and metric[0] == "minkowski":
        p = float(metric[1])
        m = max(adr, adc)
        if m == 0.0:
            return 0.0
        return m * (((adr / m) ** p + (adc / m) ** p) ** (1.0 / p))
    raise ValueError(f"Unsupported oracle metric: {metric!r}")


def _bruteforce_min_cost(cost_rows) -> float:
    """Independent exhaustive injective assignment minimum over all P(E, L) injections."""
    n_rows = len(cost_rows)
    if n_rows == 0:
        return 0.0  # nothing to place: the empty assignment is the only one and costs nothing
    n_cols = len(cost_rows[0])
    return float(
        min(
            sum(cost_rows[i][perm[i]] for i in range(n_rows))
            for perm in itertools.permutations(range(n_cols), n_rows)
        )
    )


def _bruteforce_optimum_summary(cost_rows, *, tol: float = 1e-12):
    """Return ``(best_cost, count_at_min, first_assignment)`` via exhaustive enumeration."""
    n_rows = len(cost_rows)
    if n_rows == 0:
        return 0.0, 1, ()
    n_cols = len(cost_rows[0])
    best = math.inf
    count = 0
    best_perm = None
    for perm in itertools.permutations(range(n_cols), n_rows):
        total = float(sum(cost_rows[i][perm[i]] for i in range(n_rows)))
        if total < best - tol:
            best = total
            count = 1
            best_perm = perm
        elif abs(total - best) <= tol:
            count += 1
    return best, count, best_perm


def _independent_relevance_keepers_and_losers(positions, relevances, canonical_order):
    """Independent oracle for colliding-pixel keeper selection and canonical loser order."""
    groups = {}
    for orig_idx in canonical_order:
        pix = (int(positions[orig_idx][0]), int(positions[orig_idx][1]))
        groups.setdefault(pix, []).append(int(orig_idx))
    keepers = set()
    for members in groups.values():
        if len(members) > 1:
            best_idx = members[0]
            best_rev = relevances[best_idx]
            for idx in members[1:]:
                if relevances[idx] > best_rev:
                    best_idx = idx
                    best_rev = relevances[idx]
            keepers.add(best_idx)
    losers = [
        int(orig_idx)
        for orig_idx in canonical_order
        if len(groups[(int(positions[orig_idx][0]), int(positions[orig_idx][1]))]) > 1
        and int(orig_idx) not in keepers
    ]
    return keepers, losers


def _relevance_layout_cost(initial_positions, final_positions, relevances, metric) -> float:
    eff = "manhattan" if metric is None else metric
    return float(
        sum(
            float(w) * _phi(eff, fp[0] - ip[0], fp[1] - ip[1])
            for ip, fp, w in zip(initial_positions, final_positions, relevances)
        )
    )


def _relevance_bruteforce_min(initial_positions, relevances, dim: int, metric, canonical_order) -> float:
    eff = "manhattan" if metric is None else metric
    _, losers = _independent_relevance_keepers_and_losers(initial_positions, relevances, canonical_order)
    occupied = {(int(r), int(c)) for r, c in initial_positions}
    empty = [(r, c) for r in range(dim) for c in range(dim) if (r, c) not in occupied]
    cost_rows = [
        [float(relevances[i]) * _phi(eff, er - initial_positions[i][0], ec - initial_positions[i][1]) for er, ec in empty]
        for i in losers
    ]
    return _bruteforce_min_cost(cost_rows)


def _tinto_q_from_z(Z: np.ndarray, pixels: int) -> np.ndarray:
    centered = Z - Z.mean(axis=0, keepdims=True)
    maxi = math.ceil(float(np.sqrt((centered * centered).sum(axis=1)).max()))
    v0 = np.array([-maxi, maxi], dtype=np.float64)
    shifted = centered - v0
    return np.abs((shifted / (2.0 * maxi)) * (pixels - 1))


def _tinto_layout_cost(q: np.ndarray, coords: np.ndarray, metric) -> float:
    eff = "sqeuclidean" if metric is None else metric
    return float(
        sum(_phi(eff, q[i, 0] - coords[i, 0], q[i, 1] - coords[i, 1]) for i in range(len(q)))
    )


def _tinto_bruteforce_min(q: np.ndarray, pixels: int, metric) -> float:
    eff = "sqeuclidean" if metric is None else metric
    cells = [(r, c) for r in range(pixels) for c in range(pixels)]
    rows = [[_phi(eff, q[i, 0] - r, q[i, 1] - c) for r, c in cells] for i in range(len(q))]
    return _bruteforce_min_cost(rows)


def _make_distinct_frame(n_rows: int, n_cols: int, prefix: str = "f") -> pd.DataFrame:
    """Create a deterministic rectangular TRAIN DataFrame with strictly distinct finite columns."""
    data = {}
    for j in range(n_cols):
        data[f"{prefix}{j}"] = [
            float((i + 1) * (j + 3) + ((i * j + 1) % 7) * 0.125 + 0.01 * j)
            for i in range(n_rows)
        ]
    return pd.DataFrame(data)


def _permute_frame(df: pd.DataFrame, perm) -> pd.DataFrame:
    return df.iloc[:, list(perm)].copy()


def _pixels_by_label(positions: np.ndarray, labels) -> dict:
    return {label: (int(pos[0]), int(pos[1])) for label, pos in zip(labels, np.asarray(positions))}


def _rng_snapshot():
    """Capture both NumPy legacy global RNG state and Python stdlib random state."""
    np_state = np.random.get_state()
    return (
        np_state[0],
        np_state[1].copy(),
        np_state[2],
        np_state[3],
        np_state[4],
        random.getstate(),
    )


def _assert_rng_unchanged(case: unittest.TestCase, before, after) -> None:
    case.assertEqual(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    case.assertEqual(before[2:5], after[2:5])
    case.assertEqual(before[5], after[5])


# Fixed geometric Z matrices for TINTO E2 PCA stubs (zero mean, maxi == 1).
# 1) Exact tie matrix (pixels=3, F=4 < P=9): q = [(0.5, 0.5), (0.5, 0.5), (1.5, 1.5), (1.5, 1.5)].
Z_TINTO_TIE_4F = np.array(
    [
        [-0.5, 0.5],
        [-0.5, 0.5],
        [0.5, -0.5],
        [0.5, -0.5],
    ],
    dtype=np.float64,
)

# 2) Strictly unique optimum across every metric (pixels=3, F=4 < P=9):
#    q = [(0.3, 0.4), (0.4, 1.7), (1.7, 0.3), (1.6, 1.6)] -> (0,0), (0,2), (2,0), (2,2).
Z_TINTO_UNIQUE_4F = np.array(
    [
        [-0.7, 0.6],
        [-0.6, -0.7],
        [0.7, 0.7],
        [0.6, -0.6],
    ],
    dtype=np.float64,
)

# 3) Representable near-tie (pixels=2, F=4 == P=4), separated by 1e-12 (<< 1e-9):
#    q = [(0.5 - 5e-13, 0.1), (0.5 + 5e-13, 0.1), (0.2, 0.9), (0.8, 0.9)].
#    Unique optimum: f0->(0,0), f1->(1,0), f2->(0,1), f3->(1,1).
Z_TINTO_NEARTIE_4F = np.array(
    [
        [-1e-12, 0.8],
        [1e-12, 0.8],
        [-0.6, -0.8],
        [0.6, -0.8],
    ],
    dtype=np.float64,
)

# 4) 5-feature rectangular tie matrix (pixels=3, F=5 < P=9), mean=(0,0), maxi=1.
Z_TINTO_TIE_5F = np.array(
    [
        [-0.5, 0.5],
        [-0.5, 0.5],
        [0.5, -0.5],
        [0.5, -0.5],
        [0.0, 0.0],
    ],
    dtype=np.float64,
)


def _make_pca_stub(Z_for_order: np.ndarray):
    """Return a PCA stand-in that records input shapes and yields ``Z_for_order`` verbatim."""
    calls = []

    class _StubPCA:
        def __init__(self, n_components, random_state):
            self.n_components = n_components
            self.random_state = random_state

        def fit(self, X_t):
            self.fit_shape = X_t.shape
            return self

        def transform(self, X_t):
            calls.append((self.n_components, self.random_state, self.fit_shape, X_t.shape))
            return Z_for_order.copy()

    return _StubPCA, calls


# ==================================================================================================
# R1: Canonical feature-identity helper
# ==================================================================================================
class TestR1CanonicalIdentityHelper(unittest.TestCase):
    def test_r1_rectangular_permutation_correspondence_and_content_priority(self):
        df = _make_distinct_frame(n_rows=7, n_cols=6, prefix="feat_")
        orig_snapshot = df.copy(deep=True)
        order_orig = _canonical_feature_order(df)
        self.assertEqual(order_orig.dtype, np.int64)
        self.assertEqual(order_orig.shape, (6,))
        self.assertEqual(sorted(order_orig.tolist()), list(range(6)))
        # Must not collapse to trivial input order for general content.
        self.assertFalse(
            all(_canonical_feature_order(_permute_frame(df, p)).tolist() == list(range(6)) for p in PERMS_6)
        )
        canonical_labels = [df.columns[i] for i in order_orig]
        canonical_matrix = df.to_numpy()[:, order_orig]

        for perm in PERMS_6:
            with self.subTest(perm=perm):
                df_p = _permute_frame(df, perm)
                order_p = _canonical_feature_order(df_p)
                self.assertEqual([df_p.columns[i] for i in order_p], canonical_labels)
                np.testing.assert_array_equal(df_p.to_numpy()[:, order_p], canonical_matrix)

        # Content priority: renaming columns with distinct content does NOT change canonical order.
        renamed = df.copy()
        renamed.columns = ["z_last", "a_first", "m_mid", "b_two", "y_four", "c_five"]
        np.testing.assert_array_equal(_canonical_feature_order(renamed), order_orig)
        pd.testing.assert_frame_equal(df, orig_snapshot)

    def test_r1_identical_content_uses_typed_secondary_label_key(self):
        base_col = np.array([1.0, 2.5, -3.25, 4.0], dtype=np.float64)
        labels = [
            None,
            False,
            True,
            np.bool_(True),
            0,
            1,
            np.int64(2),
            0.0,
            1.5,
            np.float64(2.5),
            "0",
            "1",
            np.str_("a"),
            b"0",
            np.bytes_(b"b"),
            (1, "a"),
            ("1", 1),
        ]
        # Distinct typed labels (drop the duplicate True / np.bool_(True) for bijection check).
        unique_labels = [lbl for i, lbl in enumerate(labels) if i != 3]
        X = np.column_stack([base_col for _ in unique_labels])
        order_orig = _canonical_feature_order(X, labels=unique_labels)
        canonical_keys = [_canonical_label_key(unique_labels[i]) for i in order_orig]
        self.assertEqual(canonical_keys, sorted(canonical_keys))

        # No type confusion: bool vs int vs float vs str vs bytes vs tuple all distinct.
        self.assertEqual(len(set(canonical_keys)), len(unique_labels))
        self.assertNotEqual(_canonical_label_key(1), _canonical_label_key(True))
        self.assertNotEqual(_canonical_label_key(1), _canonical_label_key("1"))
        self.assertNotEqual(_canonical_label_key(1), _canonical_label_key(1.0))
        self.assertNotEqual(_canonical_label_key("1"), _canonical_label_key(b"1"))
        self.assertNotEqual(_canonical_label_key(1), _canonical_label_key((1,)))
        self.assertEqual(_canonical_label_key(np.int64(1)), _canonical_label_key(1))
        self.assertEqual(_canonical_label_key(np.bool_(True)), _canonical_label_key(True))
        self.assertEqual(_canonical_label_key(np.str_("x")), _canonical_label_key("x"))

        # Permuting columns + labels preserves exact canonical label sequence.
        rng = np.random.default_rng(12345)
        for _ in range(10):
            perm = rng.permutation(len(unique_labels)).tolist()
            X_p = X[:, perm]
            lbl_p = [unique_labels[i] for i in perm]
            order_p = _canonical_feature_order(X_p, labels=lbl_p)
            self.assertEqual([_canonical_label_key(lbl_p[i]) for i in order_p], canonical_keys)

    def test_r1_endianness_signed_zero_heterogeneous_dtypes_and_exact_large_ints(self):
        # Endianness invariance: big-endian vs little-endian must produce identical digest.
        vals_f64 = np.array([-0.0, 0.0, 1.5, -42.25], dtype="<f8")
        vals_f64_be = vals_f64.astype(">f8")
        vals_f64_poszero = np.array([0.0, 0.0, 1.5, -42.25], dtype="<f8")
        d1 = _canonical_column_content_digest(vals_f64)
        d2 = _canonical_column_content_digest(vals_f64_be)
        d3 = _canonical_column_content_digest(vals_f64_poszero)
        self.assertIsInstance(d1, bytes)
        self.assertEqual(len(d1), 32)
        self.assertEqual(d1, d2)
        self.assertEqual(d1, d3)

        # Signed zero and endianness for float32 and float16.
        for dt_le, dt_be in (("<f4", ">f4"), ("<f2", ">f2")):
            a = np.array([-0.0, 1.25], dtype=dt_le)
            b = np.array([+0.0, 1.25], dtype=dt_be)
            self.assertEqual(_canonical_column_content_digest(a), _canonical_column_content_digest(b))

        # Integer endianness invariance.
        i64_le = np.array([-(1 << 62), 0, (1 << 62) + 1], dtype="<i8")
        i64_be = i64_le.astype(">i8")
        self.assertEqual(_canonical_column_content_digest(i64_le), _canonical_column_content_digest(i64_be))

        # Exact large integers MUST NOT collapse via float64 conversion.
        big_a = np.array([1 << 53, (1 << 53) + 1], dtype=np.int64)
        big_b = np.array([1 << 53, (1 << 53) + 2], dtype=np.int64)
        self.assertNotEqual(
            _canonical_column_content_digest(big_a),
            _canonical_column_content_digest(big_b),
        )
        big_u1 = np.array([(1 << 63) + 1, (1 << 63) + 2], dtype=np.uint64)
        big_u2 = np.array([(1 << 63) + 1, (1 << 63) + 3], dtype=np.uint64)
        self.assertNotEqual(
            _canonical_column_content_digest(big_u1),
            _canonical_column_content_digest(big_u2),
        )

        # 1-ULP float64 difference MUST NOT collapse.
        u0 = np.array([1.0, 1.0], dtype=np.float64)
        u1 = np.array([1.0, np.nextafter(1.0, 2.0)], dtype=np.float64)
        self.assertNotEqual(_canonical_column_content_digest(u0), _canonical_column_content_digest(u1))

        # Heterogeneous DataFrame preserves per-column dtypes without silent upcast.
        df_het = pd.DataFrame(
            {
                "c_big1": pd.Series([1 << 53, (1 << 53) + 1], dtype=np.int64),
                "c_big2": pd.Series([1 << 53, (1 << 53) + 2], dtype=np.int64),
                "c_u64": pd.Series([(1 << 63) + 1, (1 << 63) + 2], dtype=np.uint64),
                "c_f32": pd.Series([1.0, -0.0], dtype=np.float32),
                "c_f64": pd.Series([1.0, 0.0], dtype=np.float64),
                "c_i16": pd.Series([1, 2], dtype=np.int16),
                "c_bool": pd.Series([True, False], dtype=np.bool_),
                "c_ext": pd.Series([7, 8], dtype="Int64"),
            }
        )
        order_het = _canonical_feature_order(df_het)
        expected_names = [df_het.columns[i] for i in order_het]
        rev_df = df_het.iloc[:, ::-1]
        order_rev = _canonical_feature_order(rev_df)
        self.assertEqual([rev_df.columns[i] for i in order_rev], expected_names)

    def test_r1_duplicates_none_and_unsupported_fallbacks(self):
        class _Opaque:
            pass

        o1, o2 = _Opaque(), _Opaque()
        self.assertIsNone(_canonical_label_key(o1))
        self.assertIsNone(_canonical_label_key(float("nan")))
        self.assertIsNone(_canonical_label_key(float("inf")))

        # Duplicate column names with distinct content: content still distinguishes invariantly!
        df_dup_diff = pd.DataFrame(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            columns=["dup", "dup", None],
        )
        ord_a = _canonical_feature_order(df_dup_diff)
        df_dup_diff_rev = df_dup_diff.iloc[:, [2, 0, 1]]
        ord_b = _canonical_feature_order(df_dup_diff_rev)
        np.testing.assert_array_equal(
            df_dup_diff.to_numpy()[:, ord_a],
            df_dup_diff_rev.to_numpy()[:, ord_b],
        )

        # Supported content + unsupported label: content distinguishes invariantly without error.
        df_unsup_lbl = pd.DataFrame(
            [[1.0, 2.0], [3.0, 4.0]],
            columns=[o1, o2],
        )
        ord_u1 = _canonical_feature_order(df_unsup_lbl)
        ord_u2 = _canonical_feature_order(df_unsup_lbl.iloc[:, [1, 0]])
        np.testing.assert_array_equal(
            df_unsup_lbl.to_numpy()[:, ord_u1],
            df_unsup_lbl.iloc[:, [1, 0]].to_numpy()[:, ord_u2],
        )

        # Unsupported content (object dtype / complex / NA extension) falls back to typed label key.
        self.assertIsNone(_canonical_column_content_digest(np.array([o1, o2], dtype=object)))
        self.assertIsNone(_canonical_column_content_digest(np.array([1 + 2j, 3 + 4j], dtype=np.complex128)))
        self.assertIsNone(_canonical_column_content_digest(pd.Series([1, pd.NA], dtype="Int64")))

        df_obj = pd.DataFrame(
            {"beta": pd.Series([o1, o2], dtype=object), "alpha": pd.Series([o2, o1], dtype=object)}
        )
        ord_obj_1 = _canonical_feature_order(df_obj)
        ord_obj_2 = _canonical_feature_order(df_obj[["alpha", "beta"]])
        self.assertEqual([df_obj.columns[i] for i in ord_obj_1], ["alpha", "beta"])
        self.assertEqual([df_obj[["alpha", "beta"]].columns[i] for i in ord_obj_2], ["alpha", "beta"])

        # Truly indistinguishable class (identical content AND identical/unsupported labels):
        # preserves relative input order stably without crashing or inventing IDs.
        df_indist = pd.DataFrame(
            [[5.0, 5.0, 1.0], [6.0, 6.0, 2.0]],
            columns=["same", "same", "other"],
        )
        ord_indist = _canonical_feature_order(df_indist)
        same_positions = [pos for pos, orig_idx in enumerate(ord_indist.tolist()) if orig_idx in (0, 1)]
        self.assertEqual(len(same_positions), 2)
        # Relative order of indistinguishable columns (0 before 1) is preserved stably.
        self.assertLess(
            ord_indist.tolist().index(0),
            ord_indist.tolist().index(1),
        )

        # Neither content nor label supported: still succeeds stably without raising.
        df_neither = pd.DataFrame(
            {o1: pd.Series([o1, o2], dtype=object), o2: pd.Series([o2, o1], dtype=object)}
        )
        self.assertEqual(_canonical_feature_order(df_neither).tolist(), [0, 1])

    def test_r1_validate_canonical_feature_order_guards(self):
        np.testing.assert_array_equal(_validate_canonical_feature_order([2, 0, 1], 3), np.array([2, 0, 1], dtype=np.int64))
        for empty in ([], (), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.uint8)):
            result = _validate_canonical_feature_order(empty, 0)
            self.assertEqual((result.shape, result.dtype), ((0,), np.dtype(np.int64)))
        np.testing.assert_array_equal(
            _validate_canonical_feature_order([np.int64(2), 0, np.uint8(1)], 3), np.array([2, 0, 1], dtype=np.int64)
        )
        for bad_empty, length in (
            (np.empty(0, dtype=np.float64), 0),
            (np.empty(0, dtype=object), 0),
            (np.empty(0, dtype=bool), 0),
            (np.empty((0, 1), dtype=np.int64), 0),
            ([[]], 0),
            ([0], 0),
            ([], 3),
            ((), 1),
        ):
            with self.subTest(bad_empty=repr(bad_empty), length=length):
                with self.assertRaises(ValueError):
                    _validate_canonical_feature_order(bad_empty, length)
        for bad in (
            True,
            False,
            "012",
            b"012",
            [True, False],
            np.array([True, False], dtype=bool),
            [0.0, 1.0, 2.0],
            [[0, 1, 2]],
            [0, 1],
            [0, 1, 2, 3],
            [0, 0, 1],
            [-1, 0, 1],
            [0, 1, 3],
            np.array([0, 1, (1 << 63)], dtype=np.uint64),
            np.array([0, 1, 2], dtype=object),
            [True, 0, 2],
            (0, True, 2),
            [np.bool_(False), 1, 2],
            [np.array(True), 0, 2],
        ):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    _validate_canonical_feature_order(bad, 3)


# ==================================================================================================
# R2: Bound RelevanceAssigner (DeepInsight / Fotomics relocation operator)
# ==================================================================================================
class TestR2BoundRelevanceAssigner(unittest.TestCase):
    def test_r2_all_24_permutations_exact_tie_keeper_and_cost_across_metrics(self):
        # dim=2 (P=4): (0,0) shared by f0(rev=2.0), f1(rev=2.0), f2(rev=1.0); (1,1) singleton f3(rev=1.5).
        # Empties (0,1), (1,0) equidistant from (0,0) -> tie on both keeper and destination assignment.
        df = _make_distinct_frame(n_rows=5, n_cols=4, prefix="v")
        base_data = np.array(
            [
                [0, 0, 2.0],
                [0, 0, 2.0],
                [0, 0, 1.0],
                [1, 1, 1.5],
            ],
            dtype=np.float64,
        )
        base_order = _canonical_feature_order(df)
        for metric in ALL_METRICS:
            with self.subTest(metric=metric):
                ref_assigner = RelevanceAssigner(constants.relevance_assigner, "lsa", metric=metric)
                ref_assigner._bind_feature_order(base_order)
                ref_pos = ref_assigner.assign(base_data.copy(), 2)
                ref_map = _pixels_by_label(ref_pos, df.columns)
                # Independent brute-force minimum cost and independent keeper oracle.
                keepers, _ = _independent_relevance_keepers_and_losers(
                    base_data[:, :2], base_data[:, 2], base_order.tolist()
                )
                self.assertEqual(len(keepers), 1)
                keeper_label = df.columns[next(iter(keepers))]
                self.assertEqual(ref_map[keeper_label], (0, 0))
                self.assertEqual(ref_map["v3"], (1, 1))
                bf_min = _relevance_bruteforce_min(base_data[:, :2], base_data[:, 2], 2, metric, base_order.tolist())
                got_cost = _relevance_layout_cost(base_data[:, :2], ref_pos, base_data[:, 2], metric)
                self.assertTrue(math.isclose(got_cost, bf_min, rel_tol=1e-12, abs_tol=1e-12))

                for perm in itertools.permutations(range(4)):
                    df_p = _permute_frame(df, perm)
                    data_p = base_data[list(perm)].copy()
                    ord_p = _canonical_feature_order(df_p)
                    assigner = RelevanceAssigner(constants.relevance_assigner, "lsa", metric=metric)
                    assigner._bind_feature_order(ord_p)
                    pos_p = assigner.assign(data_p, 2)
                    self.assertEqual(_pixels_by_label(pos_p, df_p.columns), ref_map)

    def test_r2_multigroup_rectangular_10_perms_exact_cost_and_empty_pixels(self):
        # dim=3 (P=9), F=6: two colliding groups + 1 singleton -> 3 losers, 6 empties (rectangular L=3 < E=6).
        df = _make_distinct_frame(n_rows=6, n_cols=6, prefix="m")
        base_data = np.array(
            [
                [0, 0, 3.0],  # group 1 exact tie
                [0, 0, 3.0],  # group 1 exact tie
                [0, 0, 1.5],  # group 1 loser
                [2, 2, 2.0],  # group 2 exact tie
                [2, 2, 2.0],  # group 2 exact tie
                [1, 1, 1.0],  # singleton
            ],
            dtype=np.float64,
        )
        base_order = _canonical_feature_order(df)
        expected_empties = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]

        for metric in ALL_METRICS:
            with self.subTest(metric=metric):
                seen_tables = []
                real_lsa = assigner_module.linear_sum_assignment

                def spy_lsa(cost_table):
                    seen_tables.append(np.array(cost_table, copy=True))
                    return real_lsa(cost_table)

                ref_map = None
                with patch.object(assigner_module, "linear_sum_assignment", spy_lsa):
                    for perm in PERMS_6:
                        df_p = _permute_frame(df, perm)
                        data_p = base_data[list(perm)].copy()
                        ord_p = _canonical_feature_order(df_p)
                        assigner = RelevanceAssigner(constants.relevance_assigner, "lsa", metric=metric)
                        assigner._bind_feature_order(ord_p)
                        empties = assigner._get_empty_pixels(data_p, 3)
                        self.assertEqual([tuple(int(v) for v in row) for row in empties], expected_empties)
                        # assign() writes its destinations into the array it receives; the oracle below
                        # needs the initial anchors.
                        pos_p = assigner.assign(data_p.copy(), 3)
                        cur_map = _pixels_by_label(pos_p, df_p.columns)
                        if ref_map is None:
                            ref_map = cur_map
                            _, losers = _independent_relevance_keepers_and_losers(
                                data_p[:, :2], data_p[:, 2], ord_p.tolist()
                            )
                            self.assertEqual(len(losers), 3)
                            bf_min = _relevance_bruteforce_min(
                                data_p[:, :2], data_p[:, 2], 3, metric, ord_p.tolist()
                            )
                            self.assertGreater(bf_min, 0.0)
                            got_cost = _relevance_layout_cost(data_p[:, :2], pos_p, data_p[:, 2], metric)
                            self.assertTrue(math.isclose(got_cost, bf_min, rel_tol=1e-12, abs_tol=1e-12))
                        else:
                            self.assertEqual(cur_map, ref_map)
                # Every permutation MUST present the exact same canonical cost_table to LSA.
                self.assertEqual(len(seen_tables), len(PERMS_6))
                self.assertEqual(seen_tables[0].shape, (3, 6))
                for table in seen_tables[1:]:
                    np.testing.assert_array_equal(table, seen_tables[0])

    def test_r2_near_tie_strict_relevance_wins_without_quantization(self):
        # Even when canonical rank prefers the lower-weight feature (rank 0), a 1-ULP or +1 int64
        # strictly higher relevance MUST ALWAYS keep the contested pixel.
        # 1) float64 1-ULP near tie:
        lo_rev = 1.0
        hi_rev = float(np.nextafter(1.0, 2.0))
        self.assertGreater(hi_rev, lo_rev)
        for order in ([0, 1, 2], [1, 0, 2]):
            data = np.array([[0, 0, lo_rev], [0, 0, hi_rev], [1, 1, 1.0]], dtype=np.float64)
            assigner = RelevanceAssigner(constants.relevance_assigner, "lsa")
            assigner._bind_feature_order(order)
            out = assigner.assign(data, 2)
            self.assertEqual(tuple(int(v) for v in out[1]), (0, 0))
            self.assertIn(tuple(int(v) for v in out[0]), {(0, 1), (1, 0)})

        # 2) int64 exact large weight near tie (2**62 + 1 vs 2**62):
        big = 1 << 62
        for order in ([0, 1], [1, 0]):
            data_i = np.array([[0, 0, big], [0, 0, big + 1]], dtype=np.int64)
            assigner = RelevanceAssigner(constants.relevance_assigner, "lsa")
            assigner._bind_feature_order(order)
            out = assigner.assign(data_i, 2)
            self.assertEqual(out.dtype, np.int64)
            self.assertEqual(tuple(int(v) for v in out[1]), (0, 0))
            self.assertIn(tuple(int(v) for v in out[0]), {(0, 1), (1, 0)})

    def test_r2_unordered_solver_rows_atomicity_no_collision_and_unbound_legacy(self):
        # Unordered row_idx from a valid test double solver maps accurately back to original indices.
        data = np.array(
            [
                [0, 0, 5.0],  # keeper
                [0, 0, 3.0],  # loser (orig 1)
                [0, 0, 2.0],  # loser (orig 2)
                [0, 0, 1.0],  # loser (orig 3)
            ],
            dtype=np.float64,
        )
        # Canonical order reverses losers: orig 3 -> canonical loser 0, orig 2 -> 1, orig 1 -> 2.
        order = [0, 3, 2, 1]
        # Empties row-major in 2x2 excluding (0,0): idx 0=(0,1), idx 1=(1,0), idx 2=(1,1).
        # Test double returns unordered canonical rows [2, 0, 1] -> pixels [0, 2, 1]:
        #   canonical 2 (orig 1) -> (0,1), canonical 0 (orig 3) -> (1,1), canonical 1 (orig 2) -> (1,0).
        with patch.object(
            assigner_module,
            "linear_sum_assignment",
            lambda cost: (np.array([2, 0, 1]), np.array([0, 2, 1])),
        ):
            assigner = RelevanceAssigner(constants.relevance_assigner, "lsa")
            assigner._bind_feature_order(order)
            out = assigner.assign(data.copy(), 2)
        self.assertEqual(
            [tuple(int(v) for v in r) for r in out],
            [(0, 0), (0, 1), (1, 0), (1, 1)],
        )

        # Atomicity on invalid solver output: input array untouched.
        before = data.copy()
        with patch.object(
            assigner_module,
            "linear_sum_assignment",
            lambda cost: (np.array([0, 0, 1]), np.array([0, 1, 2])),
        ):
            assigner = RelevanceAssigner(constants.relevance_assigner, "lsa")
            assigner._bind_feature_order(order)
            with self.assertRaises(RuntimeError):
                assigner.assign(before, 2)
        np.testing.assert_array_equal(before, data)

        # No collisions: returns view of original array with zero solver calls.
        no_col = np.array([[0, 0, 1.0], [0, 1, 2.0], [1, 0, 3.0]], dtype=np.float64)
        with patch.object(
            assigner_module, "linear_sum_assignment", side_effect=AssertionError("solver must not run")
        ):
            assigner = RelevanceAssigner(constants.relevance_assigner, "lsa")
            assigner._bind_feature_order([2, 0, 1])
            out = assigner.assign(no_col, 2)
        self.assertTrue(np.shares_memory(out, no_col))
        np.testing.assert_array_equal(out, no_col[:, :2])

        # Capacity error and bound-order length mismatch fail without solver or mutation.
        over = np.array([[0, 0, 1.0]] * 5, dtype=np.float64)
        assigner = RelevanceAssigner(constants.relevance_assigner, "lsa")
        assigner._bind_feature_order([4, 3, 2, 1, 0])
        with self.assertRaisesRegex(ValueError, "CAPACITY_EXCEEDED"):
            assigner.assign(over, 2)

        assigner_bad = RelevanceAssigner(constants.relevance_assigner, "lsa")
        assigner_bad._bind_feature_order([1, 0])  # length 2 != 3
        with self.assertRaises(ValueError):
            assigner_bad.assign(no_col, 2)
        with self.assertRaises(ValueError):
            assigner_bad._bind_feature_order([0, 0])

        # Legacy unbound direct call (no _bind_feature_order) keeps lowest-index tie-breaker.
        tie_data = np.array([[1, 1, 2.0], [1, 1, 2.0]], dtype=np.float64)
        unbound = RelevanceAssigner(constants.relevance_assigner, "lsa")
        out_unbound = unbound.assign(tie_data.copy(), 3)
        self.assertEqual(tuple(int(v) for v in out_unbound[0]), (1, 1))


# ==================================================================================================
# R3: TINTO E2 (solve_tinto_e2_relocation with internal _feature_order)
# ==================================================================================================
class TestR3TintoE2Relocation(unittest.TestCase):
    def test_r3_pca_stub_exact_tie_unique_and_neartie_all_24_perms(self):
        df4 = _make_distinct_frame(n_rows=5, n_cols=4, prefix="t")

        configs = (
            ("exact_tie_rect", Z_TINTO_TIE_4F, 3, ALL_METRICS),
            ("unique_opt_rect", Z_TINTO_UNIQUE_4F, 3, ALL_METRICS),
            ("near_tie_1e12", Z_TINTO_NEARTIE_4F, 2, ALL_METRICS),
        )
        for name, Z_base, pixels, metrics in configs:
            q_base = _tinto_q_from_z(Z_base, pixels)
            for metric in metrics:
                with self.subTest(case=name, metric=metric):
                    bf_min = _tinto_bruteforce_min(q_base, pixels, metric)
                    ref_map = None
                    for perm in itertools.permutations(range(4)):
                        df_p = _permute_frame(df4, perm)
                        Z_p = Z_base[list(perm)].copy()
                        ord_p = _canonical_feature_order(df_p)
                        stub_pca, _ = _make_pca_stub(Z_p)
                        with patch.object(relocate_module, "PCA", stub_pca):
                            coords, m_mat, shifted, vertices, pca_out = solve_tinto_e2_relocation(
                                df_p.to_numpy(dtype=np.float64),
                                pixels=pixels,
                                random_seed=1,
                                solver="lsa",
                                metric=metric,
                                _feature_order=ord_p,
                            )
                        # Z and geometry MUST remain in the original input column order (not canonical).
                        np.testing.assert_array_equal(pca_out, Z_p)
                        q_p = _tinto_q_from_z(Z_p, pixels)
                        self.assertEqual(coords.shape, (4, 2))
                        self.assertEqual(coords.dtype, np.int64)
                        self.assertEqual(len({tuple(r) for r in coords.tolist()}), 4)
                        self.assertEqual(float(m_mat.sum()), 4.0)
                        for r, c in coords.tolist():
                            self.assertEqual(m_mat[r, c], 1.0)
                        got_cost = _tinto_layout_cost(q_p, coords, metric)
                        self.assertTrue(math.isclose(got_cost, bf_min, rel_tol=1e-11, abs_tol=1e-11))

                        cur_map = _pixels_by_label(coords, df_p.columns)
                        if ref_map is None:
                            ref_map = cur_map
                        else:
                            self.assertEqual(cur_map, ref_map)

                        if name == "unique_opt_rect":
                            self.assertEqual(
                                cur_map,
                                {"t0": (0, 0), "t1": (0, 2), "t2": (2, 0), "t3": (2, 2)},
                            )
                        elif name == "near_tie_1e12":
                            # Near-tie of 1e-12 is preserved without rounding/perturbation.
                            self.assertEqual(
                                cur_map,
                                {"t0": (0, 0), "t1": (1, 0), "t2": (0, 1), "t3": (1, 1)},
                            )

    def test_r3_cost_row_permutation_remapping_rectangular_5f_and_legacy_direct(self):
        df5 = _make_distinct_frame(n_rows=6, n_cols=5, prefix="u")
        seen_costs = []
        real_lsa = relocate_module.linear_sum_assignment

        def spy_lsa(cost):
            seen_costs.append(np.array(cost, copy=True))
            return real_lsa(cost)

        ref_map = None
        for perm in PERMS_5:
            df_p = _permute_frame(df5, perm)
            Z_p = Z_TINTO_TIE_5F[list(perm)].copy()
            ord_p = _canonical_feature_order(df_p)
            stub_pca, _ = _make_pca_stub(Z_p)
            with patch.object(relocate_module, "PCA", stub_pca), patch.object(
                relocate_module, "linear_sum_assignment", spy_lsa
            ):
                coords, _, _, _, _ = solve_tinto_e2_relocation(
                    df_p.to_numpy(dtype=np.float64),
                    pixels=3,
                    random_seed=1,
                    solver="lsa",
                    metric=None,
                    _feature_order=ord_p,
                )
            cur_map = _pixels_by_label(coords, df_p.columns)
            if ref_map is None:
                ref_map = cur_map
            else:
                self.assertEqual(cur_map, ref_map)

        # Canonical cost matrix passed to LSA is identical across all 10 permutations,
        # and equals the uncanonicalized cost matrix permuted by base_order.
        self.assertEqual(len(seen_costs), len(PERMS_5))
        self.assertEqual(seen_costs[0].shape, (5, 9))
        for c in seen_costs[1:]:
            np.testing.assert_array_equal(c, seen_costs[0])

        q_base = _tinto_q_from_z(Z_TINTO_TIE_5F, 3)
        grid = np.array([(r, c) for r in range(3) for c in range(3)], dtype=np.float64)
        base_order = _canonical_feature_order(df5)
        expected_uncanon_cost = np.sum((q_base[:, None, :] - grid[None, :, :]) ** 2, axis=2)
        np.testing.assert_allclose(seen_costs[0], expected_uncanon_cost[base_order], rtol=0.0, atol=1e-14)

        # Out-of-order row_idx returned by solver test double maps back without double permutation.
        order = np.array([2, 0, 3, 1], dtype=np.int64)
        stub_pca, _ = _make_pca_stub(Z_TINTO_TIE_4F)
        # Canonical rows [3, 1, 0, 2] -> original features [1, 0, 2, 3] assigned flat cols [8, 4, 2, 0].
        with patch.object(relocate_module, "PCA", stub_pca), patch.object(
            relocate_module,
            "linear_sum_assignment",
            lambda cost: (np.array([3, 1, 0, 2]), np.array([8, 4, 2, 0])),
        ):
            coords, m_mat, _, _, _ = solve_tinto_e2_relocation(
                df5.iloc[:, :4].to_numpy(dtype=np.float64),
                pixels=3,
                random_seed=1,
                solver="lsa",
                _feature_order=order,
            )
        # grid[8]=(2,2), grid[4]=(1,1), grid[2]=(0,2), grid[0]=(0,0)
        self.assertEqual(
            [tuple(r) for r in coords.tolist()],
            [(1, 1), (2, 2), (0, 2), (0, 0)],
        )
        self.assertEqual(float(m_mat.sum()), 4.0)

        # Invalid _feature_order fails BEFORE PCA.
        with patch.object(relocate_module, "PCA", side_effect=AssertionError("PCA must not run")):
            with self.assertRaises(ValueError):
                solve_tinto_e2_relocation(
                    df5.iloc[:, :4].to_numpy(dtype=np.float64),
                    pixels=3,
                    random_seed=1,
                    solver="lsa",
                    _feature_order=[0, 0, 1, 2],
                )

    def test_r3_synthetic_end_to_end_smoke_without_pca_invariance_claim(self):
        # Smoke test with real PCA in TINTO(relocate='lsa'): checks validity, injectivity, schema.
        # Does NOT assert column-order invariance of real PCA embeddings.
        df = _make_distinct_frame(n_rows=10, n_cols=5, prefix="s")
        model = TINTO(problem="unsupervised", transformer=MinMaxScaler(), pixels=4, blur=False, relocate="lsa", random_seed=1)
        model.fit(df)
        self.assertEqual(model.pos_pixel_caract.shape, (5, 2))
        self.assertEqual(len({tuple(r) for r in model.pos_pixel_caract.tolist()}), 5)
        self.assertEqual(model.coordinates_["feature"].tolist(), list(df.columns))


# ==================================================================================================
# R4: Effective encoder integration (DeepInsight, Fotomics, TINTO)
# ==================================================================================================
class TestR4EncoderIntegration(unittest.TestCase):
    def test_r4_deepinsight_and_fotomics_mapping_features_binds_post_transformer_order(self):
        # 4x4 grid, 6 features: two colliding groups at (0,0) and (3,3) with exact relevance ties,
        # plus anchors at (0,3) and (3,0) so BinAssigner/BinDigitizeAssigner map deterministically.
        df = _make_distinct_frame(n_rows=8, n_cols=6, prefix="k")
        base_coords = np.array(
            [
                [0.0, 0.0],  # collides at (0,0), exact tie rev 2.0
                [0.0, 0.0],  # collides at (0,0), exact tie rev 2.0
                [0.0, 0.0],  # collides at (0,0), rev 1.2
                [3.0, 3.0],  # collides at (3,3), exact tie rev 1.8
                [3.0, 3.0],  # collides at (3,3), exact tie rev 1.8
                [0.0, 3.0],  # singleton at (0,3), rev 1.5
            ],
            dtype=np.float64,
        )
        base_rel = np.array([[2.0], [2.0], [1.2], [1.8], [1.8], [1.5]], dtype=np.float64)

        for cls, assign_method, use_scaler in (
            (DeepInsight, "bin", True),
            (Fotomics, "bin_digitize", True),
            (DeepInsight, "bin", False),
            (Fotomics, "bin_digitize", False),
        ):
            with self.subTest(cls=cls.__name__, use_scaler=use_scaler):
                ref_map = None
                captured_x_info = []
                real_order = param_module._canonical_feature_order

                def spy_order(x_in, labels=None):
                    vals = x_in.to_numpy(dtype=np.float64)
                    captured_x_info.append(
                        (type(x_in), list(x_in.columns), float(vals.min()), float(vals.max()))
                    )
                    return real_order(x_in, labels=labels)

                for perm in PERMS_6:
                    df_p = _permute_frame(df, perm)
                    c_p = base_coords[list(perm)].copy()
                    r_p = base_rel[list(perm)].copy()
                    kwargs = dict(
                        image_dim=4,
                        problem="unsupervised",
                        assignment_method=assign_method,
                        relocate="lsa",
                        format="npy",
                        random_seed=1,
                    )
                    if not use_scaler:
                        kwargs["transformer"] = None
                    model = cls(**kwargs)
                    with patch.object(cls, "_get_features_coords", lambda self, x: c_p.copy()), patch.object(
                        cls, "_compute_relevance", lambda self, x=None, features_coord=None: r_p.copy()
                    ), patch.object(param_module, "_canonical_feature_order", spy_order):
                        model.fit(df_p)
                    self.assertEqual(model.coordinates_["feature"].tolist(), list(df_p.columns))
                    cur_map = _pixels_by_label(model._features_positions, df_p.columns)
                    self.assertEqual(len(set(cur_map.values())), 6)
                    if ref_map is None:
                        ref_map = cur_map
                    else:
                        self.assertEqual(cur_map, ref_map)
                    # No canonical order, digest, or raw column stored on fitted model.
                    self.assertFalse(
                        [k for k in vars(model) if "order" in k or "digest" in k or "hash" in k]
                    )
                self.assertEqual(len(captured_x_info), len(PERMS_6))
                self.assertTrue(all(t is pd.DataFrame for t, _, _, _ in captured_x_info))
                if use_scaler:
                    # Confirm post-transformer values (MinMaxScaler/LogScaler in [0, 1]), not raw TRAIN (> 3).
                    self.assertTrue(
                        all(lo >= -1e-12 and hi <= 1.0 + 1e-12 for _, _, lo, hi in captured_x_info)
                    )
                else:
                    self.assertTrue(all(hi > 3.0 for _, _, _, hi in captured_x_info))

    def test_r4_no_collision_relocate_none_and_centroids_skip_canonical_helper(self):
        df = _make_distinct_frame(n_rows=6, n_cols=4, prefix="nc")
        distinct_coords = np.array([[0.0, 0.0], [0.0, 3.0], [3.0, 0.0], [3.0, 3.0]], dtype=np.float64)
        colliding_coords = np.array([[0.0, 0.0], [0.0, 0.0], [3.0, 0.0], [3.0, 3.0]], dtype=np.float64)
        rel = np.array([[2.0], [2.0], [1.5], [1.5]], dtype=np.float64)

        for cls in (DeepInsight, Fotomics):
            # 1) Active relocate + NO collisions -> neither helper nor RelevanceAssigner runs.
            with self.subTest(cls=cls.__name__, case="no_collision"):
                model = cls(image_dim=4, problem="unsupervised", transformer=None, assignment_method="bin", relocate="lsa")
                with patch.object(cls, "_get_features_coords", lambda self, x: distinct_coords.copy()), patch.object(
                    cls, "_compute_relevance", lambda self, x=None, features_coord=None: rel.copy()
                ), patch.object(
                    param_module, "_canonical_feature_order", side_effect=AssertionError("must not run")
                ), patch.object(
                    assigner_module.RelevanceAssigner, "assign", side_effect=AssertionError("must not run")
                ):
                    model.fit(df)

            # 2) relocate=None even WITH collisions -> neither helper nor RelevanceAssigner runs.
            with self.subTest(cls=cls.__name__, case="relocate_none"):
                model = cls(image_dim=4, problem="unsupervised", transformer=None, assignment_method="bin", relocate=None)
                with patch.object(cls, "_get_features_coords", lambda self, x: colliding_coords.copy()), patch.object(
                    param_module, "_canonical_feature_order", side_effect=AssertionError("must not run")
                ), patch.object(
                    assigner_module.RelevanceAssigner, "assign", side_effect=AssertionError("must not run")
                ):
                    model.fit(df)

            # 3) PixelsCentroidsAssigner with relocate=None (initial assigner only) -> helper untouched.
            with self.subTest(cls=cls.__name__, case="centroids_initial"):
                model = cls(
                    image_dim=4,
                    problem="unsupervised",
                    transformer=None,
                    assignment_method="pixel_centroids_assigner",
                    relocate=None,
                )
                with patch.object(cls, "_get_features_coords", lambda self, x: distinct_coords.copy()), patch.object(
                    param_module, "_canonical_feature_order", side_effect=AssertionError("must not run")
                ):
                    model.fit(df)

    def test_r4_tinto_active_vs_inactive_and_public_signatures_and_lazy_greedy(self):
        df = _make_distinct_frame(n_rows=6, n_cols=4, prefix="ta")
        # TINTO relocate=None must NOT call _canonical_feature_order or solve_tinto_e2_relocation.
        m_none = TINTO(problem="unsupervised", transformer=None, pixels=4, blur=False, relocate=None, random_seed=1)
        with patch.object(
            tinto_module, "_canonical_feature_order", side_effect=AssertionError("must not run")
        ), patch.object(
            tinto_module, "solve_tinto_e2_relocation", side_effect=AssertionError("must not run")
        ):
            m_none.fit(df)

        # TINTO relocate="lsa" calls _canonical_feature_order and passes _feature_order to E2.
        recorded_orders = []
        real_solve = tinto_module.solve_tinto_e2_relocation

        def spy_solve(*args, **kwargs):
            recorded_orders.append(kwargs.get("_feature_order"))
            return real_solve(*args, **kwargs)

        m_act = TINTO(problem="unsupervised", transformer=None, pixels=4, blur=False, relocate="lsa", random_seed=1)
        with patch.object(tinto_module, "solve_tinto_e2_relocation", spy_solve):
            m_act.fit(df)
        self.assertEqual(len(recorded_orders), 1)
        self.assertIsNotNone(recorded_orders[0])
        np.testing.assert_array_equal(recorded_orders[0], _canonical_feature_order(df))
        self.assertFalse([k for k in vars(m_act) if "order" in k or "digest" in k or "hash" in k])

        # Public API signatures unchanged (no new public parameters).
        self.assertEqual(
            [p.name for p in inspect.signature(TINTO.__init__).parameters.values() if p.kind == p.KEYWORD_ONLY],
            ["png_clip", "relocate", "relocate_metric", "image_size", "png_channels", "target"],
        )
        for cls in (ParamImageMethod, DeepInsight, Fotomics):
            self.assertEqual(
                [p.name for p in inspect.signature(cls.__init__).parameters.values() if p.kind == p.KEYWORD_ONLY],
                ["png_clip", "relocate_metric"] + ([] if cls is ParamImageMethod else ["image_size"])
                + ["png_channels", "target"],
            )
        self.assertEqual(
            list(inspect.signature(AssignerFactory.get_assigner).parameters),
            ["name", "algorithm", "random_state", "relocate_metric"],
        )
        self.assertEqual(
            list(inspect.signature(RelevanceAssigner.__init__).parameters),
            ["self", "name", "algorithm", "metric"],
        )
        self.assertEqual(
            list(inspect.signature(RelevanceAssigner.assign).parameters),
            ["self", "features_data", "dim"],
        )

        # Lazy greedy guard: blocking numba does not break LSA or no-collision greedy.
        distinct_coords = np.array([[0.0, 0.0], [0.0, 3.0], [3.0, 0.0], [3.0, 3.0]], dtype=np.float64)
        rel = np.array([[2.0], [2.0], [1.5], [1.5]], dtype=np.float64)
        with patch.dict(sys.modules, {"numba": None}):
            TINTO(problem="unsupervised", transformer=None, pixels=4, blur=False, relocate="lsa", random_seed=1).fit(df)
            di_nocol = DeepInsight(image_dim=4, problem="unsupervised", transformer=None, assignment_method="bin", relocate="greedy")
            with patch.object(DeepInsight, "_get_features_coords", lambda self, x: distinct_coords.copy()), patch.object(
                DeepInsight, "_compute_relevance", lambda self, x=None, features_coord=None: rel.copy()
            ):
                di_nocol.fit(df)


# ==================================================================================================
# R5: Native greedy backend (optional numba guard + pre-fixed COST_COMPARISON)
# ==================================================================================================
class TestR5NativeGreedyBackend(unittest.TestCase):
    def test_r5_lazy_import_error_without_numba_preserved(self):
        df = _make_distinct_frame(n_rows=5, n_cols=4, prefix="g")
        with (
            patch.object(greedy_module, "_numba_kernels", greedy_module._numba_kernels.__wrapped__),
            patch.dict(sys.modules, {"numba": None}),
        ):
            with self.assertRaises(ImportError) as ctx:
                solve_tinto_e2_relocation(
                    df.to_numpy(dtype=np.float64),
                    pixels=3,
                    random_seed=1,
                    solver="greedy",
                    _feature_order=_canonical_feature_order(df),
                )
            self.assertIn("TINTOlib[greedy]", str(ctx.exception))

    def test_r5_greedy_permutation_equivariance_repeatability_rng_and_roles(self):
        if not _numba_available():
            self.skipTest("Optional dependency 'numba' is not installed in the active profile.")

        # 1) Bound RelevanceAssigner with native greedy: 6-feature multi-group fixture x 10 perms.
        df6 = _make_distinct_frame(n_rows=6, n_cols=6, prefix="rg")
        base_ra = np.array(
            [
                [0, 0, 3.0],
                [0, 0, 3.0],
                [0, 0, 1.5],
                [2, 2, 2.0],
                [2, 2, 2.0],
                [1, 1, 1.0],
            ],
            dtype=np.float64,
        )
        rng_before = _rng_snapshot()
        ref_ra_map = None
        for perm in PERMS_6:
            df_p = _permute_frame(df6, perm)
            data_p = base_ra[list(perm)].copy()
            ord_p = _canonical_feature_order(df_p)
            a1 = RelevanceAssigner(constants.relevance_assigner, "greedy")
            a1._bind_greedy_seed(7, allow_legacy_seed=False)
            a1._bind_feature_order(ord_p)
            pos1 = a1.assign(data_p.copy(), 3)

            # Exact repeatability on identical canonical input + seed.
            a2 = RelevanceAssigner(constants.relevance_assigner, "greedy")
            a2._bind_greedy_seed(7, allow_legacy_seed=False)
            a2._bind_feature_order(ord_p)
            pos2 = a2.assign(data_p.copy(), 3)
            np.testing.assert_array_equal(pos1, pos2)

            cur_map = _pixels_by_label(pos1, df_p.columns)
            self.assertEqual(len(set(cur_map.values())), 6)
            if ref_ra_map is None:
                ref_ra_map = cur_map
            else:
                self.assertEqual(cur_map, ref_ra_map)
        _assert_rng_unchanged(self, rng_before, _rng_snapshot())

        # 2) TINTO E2 with PCA stub and native greedy: 4-feature exact tie x all 24 perms.
        df4 = _make_distinct_frame(n_rows=5, n_cols=4, prefix="tg")
        rng_before = _rng_snapshot()
        ref_tinto_map = None
        for perm in itertools.permutations(range(4)):
            df_p = _permute_frame(df4, perm)
            Z_p = Z_TINTO_TIE_4F[list(perm)].copy()
            ord_p = _canonical_feature_order(df_p)
            stub_pca, _ = _make_pca_stub(Z_p)
            with patch.object(relocate_module, "PCA", stub_pca):
                coords, m_mat, _, _, _ = solve_tinto_e2_relocation(
                    df_p.to_numpy(dtype=np.float64),
                    pixels=3,
                    random_seed=7,
                    solver="greedy",
                    _feature_order=ord_p,
                )
            self.assertEqual(len({tuple(r) for r in coords.tolist()}), 4)
            self.assertEqual(float(m_mat.sum()), 4.0)
            cur_map = _pixels_by_label(coords, df_p.columns)
            if ref_tinto_map is None:
                ref_tinto_map = cur_map
            else:
                self.assertEqual(cur_map, ref_tinto_map)
        _assert_rng_unchanged(self, rng_before, _rng_snapshot())

        # 3) Role & seed wiring intact for TINTO, DeepInsight, and Fotomics.
        seen_calls = []
        real_reloc_greedy = relocate_module._greedy_minimize
        real_assign_greedy = assigner_module._greedy_minimize

        def spy_reloc_greedy(cost, **kwargs):
            seen_calls.append(("tinto", dict(kwargs)))
            return real_reloc_greedy(cost, **kwargs)

        def spy_assign_greedy(cost, **kwargs):
            seen_calls.append(("param", dict(kwargs)))
            return real_assign_greedy(cost, **kwargs)

        with patch.object(relocate_module, "_greedy_minimize", spy_reloc_greedy), patch.object(
            assigner_module, "_greedy_minimize", spy_assign_greedy
        ):
            TINTO(problem="unsupervised", transformer=None, pixels=3, blur=False, relocate="greedy", random_seed=11).fit(df4)
            c4 = np.array([[0.0, 0.0], [0.0, 0.0], [2.0, 0.0], [2.0, 2.0]], dtype=np.float64)
            r4 = np.array([[2.0], [2.0], [1.5], [1.5]], dtype=np.float64)
            for cls in (DeepInsight, Fotomics):
                m = cls(image_dim=3, problem="unsupervised", transformer=None, assignment_method="bin", relocate="greedy", random_seed=11)
                with patch.object(cls, "_get_features_coords", lambda self, x: c4.copy()), patch.object(
                    cls, "_compute_relevance", lambda self, x=None, features_coord=None: r4.copy()
                ):
                    m.fit(df4)
        self.assertEqual(seen_calls[0], ("tinto", {"random_seed": 11, "role": greedy_module._TINTO_E2}))
        self.assertEqual(
            seen_calls[1],
            ("param", {"random_seed": 11, "role": greedy_module._PARAM_RELEVANCE, "allow_legacy_seed": False}),
        )
        self.assertEqual(
            seen_calls[2],
            ("param", {"random_seed": 11, "role": greedy_module._PARAM_RELEVANCE, "allow_legacy_seed": True}),
        )

    def test_r5_prefixed_cost_comparison_canonical_vs_uncanonicalized(self):
        """Measure and report greedy objective delta on pre-fixed fixtures without hiding differences.

        Compares uncanonicalized (input order) vs canonicalized (canonical order) on the exact same
        cost matrix, seed, and solver, alongside the exact LSA optimum (including unique-optimum
        LSA fixtures, without claiming greedy optimality or cost parity).
        """
        if not _numba_available():
            self.skipTest("Optional dependency 'numba' is not installed in the active profile.")

        records = []

        # Fixture 1 & 2: RelevanceAssigner multi-group tie (native Manhattan & Euclidean).
        df6 = _make_distinct_frame(n_rows=6, n_cols=6, prefix="cc")
        ra_tie = np.array(
            [[0, 0, 3.0], [0, 0, 3.0], [0, 0, 1.5], [2, 2, 2.0], [2, 2, 2.0], [1, 1, 1.0]],
            dtype=np.float64,
        )
        ord6 = _canonical_feature_order(df6)
        for label, metric in (("RA_MULTI_TIE_native", None), ("RA_MULTI_TIE_euclidean", "euclidean")):
            lsa_opt = _relevance_bruteforce_min(ra_tie[:, :2], ra_tie[:, 2], 3, metric, ord6.tolist())
            a_unc = RelevanceAssigner(constants.relevance_assigner, "greedy", metric=metric)
            a_unc._bind_greedy_seed(1, allow_legacy_seed=False)
            pos_unc = a_unc.assign(ra_tie.copy(), 3)
            c_unc = _relevance_layout_cost(ra_tie[:, :2], pos_unc, ra_tie[:, 2], metric)

            a_can = RelevanceAssigner(constants.relevance_assigner, "greedy", metric=metric)
            a_can._bind_greedy_seed(1, allow_legacy_seed=False)
            a_can._bind_feature_order(ord6)
            pos_can = a_can.assign(ra_tie.copy(), 3)
            c_can = _relevance_layout_cost(ra_tie[:, :2], pos_can, ra_tie[:, 2], metric)

            self.assertEqual(len({tuple(r) for r in pos_unc.tolist()}), 6)
            self.assertEqual(len({tuple(r) for r in pos_can.tolist()}), 6)
            self.assertGreaterEqual(c_unc, lsa_opt - 1e-12)
            self.assertGreaterEqual(c_can, lsa_opt - 1e-12)
            records.append(
                {
                    "fixture": label,
                    "metric": metric or "native",
                    "seed": 1,
                    "lsa_optimum": lsa_opt,
                    "greedy_uncanonicalized": c_unc,
                    "greedy_canonicalized": c_can,
                    "delta_canonical_minus_uncanonical": c_can - c_unc,
                }
            )

        # Fixture 3: RelevanceAssigner with strictly unique LSA optimum (dim=2, P=4, F=4).
        # (0,0) has keeper 10.0, losers 5.0 and 1.0; (0,1) occupied by 2.0.
        # Empties: (1,0) dist=1, (1,1) dist=2 -> unique optimum cost = 5*1 + 1*2 = 7.0 (vs 11.0).
        df4 = _make_distinct_frame(n_rows=5, n_cols=4, prefix="cu")
        ra_uniq = np.array([[0, 0, 10.0], [0, 0, 5.0], [0, 0, 1.0], [0, 1, 2.0]], dtype=np.float64)
        ord4 = _canonical_feature_order(df4)
        uniq_cost_rows = [[5.0 * 1.0, 5.0 * 2.0], [1.0 * 1.0, 1.0 * 2.0]]
        lsa_opt_u, uniq_count, _ = _bruteforce_optimum_summary(uniq_cost_rows)
        self.assertEqual(uniq_count, 1)
        a_unc = RelevanceAssigner(constants.relevance_assigner, "greedy")
        a_unc._bind_greedy_seed(1, allow_legacy_seed=False)
        pos_unc = a_unc.assign(ra_uniq.copy(), 2)
        c_unc = _relevance_layout_cost(ra_uniq[:, :2], pos_unc, ra_uniq[:, 2], None)

        a_can = RelevanceAssigner(constants.relevance_assigner, "greedy")
        a_can._bind_greedy_seed(1, allow_legacy_seed=False)
        a_can._bind_feature_order(ord4)
        pos_can = a_can.assign(ra_uniq.copy(), 2)
        c_can = _relevance_layout_cost(ra_uniq[:, :2], pos_can, ra_uniq[:, 2], None)
        self.assertGreaterEqual(c_unc, lsa_opt_u - 1e-12)
        self.assertGreaterEqual(c_can, lsa_opt_u - 1e-12)
        records.append(
            {
                "fixture": "RA_UNIQUE_OPT_native",
                "metric": "native",
                "seed": 1,
                "lsa_optimum": lsa_opt_u,
                "greedy_uncanonicalized": c_unc,
                "greedy_canonicalized": c_can,
                "delta_canonical_minus_uncanonical": c_can - c_unc,
            }
        )

        # Fixture 4 & 5: TINTO E2 exact tie + unique-optimum LSA fixtures.
        for label, Z_mat, metric in (
            ("TINTO_TIE_4F_native", Z_TINTO_TIE_4F, None),
            ("TINTO_UNIQUE_4F_native", Z_TINTO_UNIQUE_4F, None),
            ("TINTO_UNIQUE_4F_euclidean", Z_TINTO_UNIQUE_4F, "euclidean"),
        ):
            q_mat = _tinto_q_from_z(Z_mat, 3)
            lsa_opt_t = _tinto_bruteforce_min(q_mat, 3, metric)
            stub_pca, _ = _make_pca_stub(Z_mat)
            with patch.object(relocate_module, "PCA", stub_pca):
                coords_unc, _, _, _, _ = solve_tinto_e2_relocation(
                    df4.to_numpy(dtype=np.float64), pixels=3, random_seed=1, solver="greedy", metric=metric
                )
                coords_can, _, _, _, _ = solve_tinto_e2_relocation(
                    df4.to_numpy(dtype=np.float64),
                    pixels=3,
                    random_seed=1,
                    solver="greedy",
                    metric=metric,
                    _feature_order=ord4,
                )
            c_unc = _tinto_layout_cost(q_mat, coords_unc, metric)
            c_can = _tinto_layout_cost(q_mat, coords_can, metric)
            self.assertEqual(len({tuple(r) for r in coords_unc.tolist()}), 4)
            self.assertEqual(len({tuple(r) for r in coords_can.tolist()}), 4)
            self.assertGreaterEqual(c_unc, lsa_opt_t - 1e-12)
            self.assertGreaterEqual(c_can, lsa_opt_t - 1e-12)
            records.append(
                {
                    "fixture": label,
                    "metric": metric or "native",
                    "seed": 1,
                    "lsa_optimum": lsa_opt_t,
                    "greedy_uncanonicalized": c_unc,
                    "greedy_canonicalized": c_can,
                    "delta_canonical_minus_uncanonical": c_can - c_unc,
                }
            )

        self.assertEqual(len(records), 6)
        out_path = os.environ.get("RELOCATE_TIE_COST_REPORT_JSON", "").strip()
        if out_path:
            Path(out_path).write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


# ==================================================================================================
# R6: Persistence, export, refit freshness, and synthetic historical state compatibility
# ==================================================================================================
class TestR6PersistenceAndExport(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _export_bytes(self, folder: Path) -> dict:
        return {
            p.relative_to(folder).as_posix(): p.read_bytes()
            for p in sorted(p for p in folder.rglob("*") if p.is_file())
        }

    def test_r6_save_load_prefitted_receiver_and_exports_without_solver_or_hashing(self):
        df_train = _make_distinct_frame(n_rows=8, n_cols=5, prefix="p")
        df_other = _make_distinct_frame(n_rows=8, n_cols=5, prefix="q") * 2.0 + 3.0
        coords5 = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [3.0, 0.0], [3.0, 3.0]], dtype=np.float64)
        rel5 = np.array([[2.0], [2.0], [1.2], [1.5], [1.5]], dtype=np.float64)

        specs = (
            (
                "TINTO",
                lambda fmt: TINTO(
                    problem="unsupervised", transformer=MinMaxScaler(), pixels=4, blur=False,
                    format=fmt, relocate="lsa", random_seed=1,
                ),
                None,
            ),
            (
                "DeepInsight",
                lambda fmt: DeepInsight(
                    image_dim=4, problem="unsupervised", assignment_method="bin",
                    format=fmt, relocate="lsa", random_seed=1,
                ),
                (DeepInsight, coords5, rel5),
            ),
            (
                "Fotomics",
                lambda fmt: Fotomics(
                    image_dim=4, problem="unsupervised", assignment_method="bin_digitize",
                    format=fmt, relocate="lsa", random_seed=1,
                ),
                (Fotomics, coords5, rel5),
            ),
        )

        for name, build, patch_spec in specs:
            with self.subTest(encoder=name):
                donor = build("both")
                if patch_spec is None:
                    donor.fit(df_train)
                else:
                    cls, c_arr, r_arr = patch_spec
                    with patch.object(cls, "_get_features_coords", lambda self, x: c_arr.copy()), patch.object(
                        cls, "_compute_relevance", lambda self, x=None, features_coord=None: r_arr.copy()
                    ):
                        donor.fit(df_train)

                pkl_path = self.root / f"{name}_donor.pkl"
                donor.saveHyperparameters(str(pkl_path))

                # Inspect raw pickle dictionary: ZERO hashes, digests, canonical orders, or raw TRAIN matrices.
                with open(pkl_path, "rb") as fh:
                    saved_state = pickle.load(fh)
                self.assertIsInstance(saved_state, dict)
                self.assertFalse(
                    [k for k in saved_state if "order" in k or "digest" in k or "hash" in k]
                )

                donor_out = self.root / f"{name}_donor_both"
                donor.transform(df_train, str(donor_out))

                # Receiver 1: fresh; Receiver 2: pre-fitted on a DIFFERENT dataset/layout!
                fresh_rx = build("png")
                prefit_rx = build("npy")
                if patch_spec is None:
                    prefit_rx.fit(df_other)
                else:
                    cls, c_arr, r_arr = patch_spec
                    with patch.object(cls, "_get_features_coords", lambda self, x: c_arr.copy()), patch.object(
                        cls, "_compute_relevance", lambda self, x=None, features_coord=None: r_arr.copy()
                    ):
                        prefit_rx.fit(df_other)

                for rx_label, receiver in (("fresh", fresh_rx), ("prefitted", prefit_rx)):
                    rx_out = self.root / f"{name}_{rx_label}_both"
                    with (
                        patch.object(relocate_module, "_canonical_feature_order", side_effect=AssertionError("no helper")),
                        patch.object(relocate_module, "_canonical_column_content_digest", side_effect=AssertionError("no hashing")),
                        patch.object(param_module, "_canonical_feature_order", side_effect=AssertionError("no helper")),
                        patch.object(tinto_module, "_canonical_feature_order", side_effect=AssertionError("no helper")),
                        patch.object(assigner_module.RelevanceAssigner, "_bind_feature_order", side_effect=AssertionError("no bind")),
                        patch.object(tinto_module, "solve_tinto_e2_relocation", side_effect=AssertionError("no solve")),
                        patch.object(assigner_module.AssignerFactory, "get_assigner", side_effect=AssertionError("no assigner")),
                        patch.object(assigner_module, "linear_sum_assignment", side_effect=AssertionError("no lsa")),
                        patch.object(relocate_module, "linear_sum_assignment", side_effect=AssertionError("no lsa")),
                        patch.object(greedy_module, "_greedy_minimize", side_effect=AssertionError("no greedy")),
                        patch.dict(sys.modules, {"numba": None}),
                    ):
                        receiver.loadHyperparameters(str(pkl_path))
                        receiver.transform(df_train, str(rx_out))

                    pd.testing.assert_frame_equal(receiver.coordinates_, donor.coordinates_, check_exact=True)
                    self.assertEqual(receiver.coordinates_["feature"].tolist(), list(df_train.columns))
                    self.assertEqual(self._export_bytes(rx_out), self._export_bytes(donor_out))
                    # Verify PNG decodes, NPY loads, and features_positions.csv matches donor.
                    pos_csv = pd.read_csv(rx_out / "features_positions.csv")
                    self.assertEqual(pos_csv["feature"].tolist(), list(df_train.columns))
                    with Image.open(rx_out / "png" / "images" / "000000.png") as im:
                        self.assertGreater(im.size[0], 0)
                    arr = np.load(rx_out / "npy" / "images" / "000000.npy", allow_pickle=False)
                    self.assertEqual(arr.dtype, np.float64)

                # Refit with identical TRAIN/seed reproduces identical layout; refit on new TRAIN
                # recomputes fresh canonical order (no stale key/rank reused).
                refit_model = build("npy")
                if patch_spec is None:
                    refit_model.fit(df_train)
                    np.testing.assert_array_equal(refit_model.pos_pixel_caract, donor.pos_pixel_caract)
                    # Active TINTO transform rejects permuted column order (schema alignment contract).
                    with self.assertRaises(ValueError):
                        refit_model.transform(_permute_frame(df_train, PERMS_5[1]), str(self.root / "tinto_bad_order"))
                    refit_model.fit(df_other)
                    self.assertEqual(refit_model.coordinates_["feature"].tolist(), list(df_other.columns))
                else:
                    cls, c_arr, r_arr = patch_spec
                    with patch.object(cls, "_get_features_coords", lambda self, x: c_arr.copy()), patch.object(
                        cls, "_compute_relevance", lambda self, x=None, features_coord=None: r_arr.copy()
                    ):
                        refit_model.fit(df_train)
                    np.testing.assert_array_equal(refit_model._features_positions, donor._features_positions)
                    with patch.object(cls, "_get_features_coords", lambda self, x: c_arr.copy()), patch.object(
                        cls, "_compute_relevance", lambda self, x=None, features_coord=None: r_arr.copy()
                    ):
                        refit_model.fit(df_other)
                    self.assertEqual(refit_model.coordinates_["feature"].tolist(), list(df_other.columns))

    def test_r6_synthetic_compatible_historical_layout_loads_without_re_solving(self):
        # Construct synthetic compatible historical pickles (without optional new keys such as
        # relocate_metric or _coord02_relevance_provenance, and with a custom pre-existing layout)
        # and confirm load + transform preserve the stored layout without re-solving or hashing.
        df = _make_distinct_frame(n_rows=6, n_cols=4, prefix="h")

        # 1) Synthetic historical TINTO active-relocate state with a custom valid injective layout.
        tinto_donor = TINTO(
            problem="unsupervised", transformer=None, pixels=3, blur=False, format="npy", relocate="lsa", random_seed=1
        )
        tinto_donor.fit(df)
        custom_coords = np.array([[2, 2], [2, 1], [1, 2], [0, 2]], dtype=np.int64)
        tinto_donor.pos_pixel_caract = custom_coords.copy()
        m_custom = np.zeros((3, 3), dtype=np.float64)
        m_custom[custom_coords[:, 0], custom_coords[:, 1]] = 1.0
        tinto_donor.m = m_custom
        tinto_donor._features_mapping = pd.DataFrame(
            {"feature": list(df.columns), "row": custom_coords[:, 0], "column": custom_coords[:, 1]}
        )
        tinto_pkl = self.root / "hist_tinto.pkl"
        tinto_donor.saveHyperparameters(str(tinto_pkl))
        with open(tinto_pkl, "rb") as fh:
            state = pickle.load(fh)
        state.pop("relocate_metric", None)
        with open(tinto_pkl, "wb") as fh:
            pickle.dump(state, fh)

        rx_tinto = TINTO(problem="unsupervised", transformer=None, pixels=3, blur=False, format="npy", relocate="lsa")
        with (
            patch.object(tinto_module, "solve_tinto_e2_relocation", side_effect=AssertionError("no solve")),
            patch.object(relocate_module, "_canonical_feature_order", side_effect=AssertionError("no helper")),
            patch.object(relocate_module, "_canonical_column_content_digest", side_effect=AssertionError("no hashing")),
        ):
            rx_tinto.loadHyperparameters(str(tinto_pkl))
            rx_tinto.transform(df, str(self.root / "hist_tinto_out"))
        np.testing.assert_array_equal(rx_tinto.pos_pixel_caract, custom_coords)

        # 2) Synthetic historical DeepInsight state without relocate_metric / provenance marker.
        di_donor = DeepInsight(image_dim=3, problem="unsupervised", transformer=None, format="npy", relocate="lsa")
        c4 = np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 0.0], [2.0, 2.0]], dtype=np.float64)
        r4 = np.array([[2.0], [1.5], [1.5], [1.0]], dtype=np.float64)
        with patch.object(DeepInsight, "_get_features_coords", lambda self, x: c4.copy()), patch.object(
            DeepInsight, "_compute_relevance", lambda self, x=None, features_coord=None: r4.copy()
        ):
            di_donor.fit(df)
        custom_di_pos = np.array([[2, 2], [2, 0], [0, 2], [0, 0]], dtype=np.float64)
        di_donor._features_positions = custom_di_pos.copy()
        di_donor._features_mapping = pd.DataFrame(
            {"feature": list(df.columns), "row": [2, 2, 0, 0], "column": [2, 0, 2, 0]}
        )
        di_pkl = self.root / "hist_di.pkl"
        di_donor.saveHyperparameters(str(di_pkl))
        with open(di_pkl, "rb") as fh:
            di_state = pickle.load(fh)
        di_state.pop("_relocate_metric", None)
        di_state.pop("_coord02_relevance_provenance", None)
        with open(di_pkl, "wb") as fh:
            pickle.dump(di_state, fh)

        rx_di = DeepInsight(image_dim=3, problem="unsupervised", transformer=None, format="npy", relocate="lsa")
        with (
            patch.object(assigner_module.AssignerFactory, "get_assigner", side_effect=AssertionError("no assigner")),
            patch.object(param_module, "_canonical_feature_order", side_effect=AssertionError("no helper")),
            patch.object(relocate_module, "_canonical_column_content_digest", side_effect=AssertionError("no hashing")),
        ):
            rx_di.loadHyperparameters(str(di_pkl))
            rx_di.transform(df, str(self.root / "hist_di_out"))
        np.testing.assert_array_equal(rx_di._features_positions, custom_di_pos)


if __name__ == "__main__":
    unittest.main()
