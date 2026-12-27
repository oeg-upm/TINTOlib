"""Prospective Phase S contract test suite (`fitted_state_` & `intensity_bounds_`).

Covers S1-S8 from DESIGN/TEST_PLAN.md adapted to Master Amendments D-S1..D-S6 and M1..M3:
- S1: Read-only property API, signature preservation, COORD boundaries, lifecycle & refit hygiene,
      fitted transformer descriptor immunity to post-fit mutation.
- S2: Method/family schemas and independent mathematical oracles across all 12 concrete encoders
      (TINTO, IGTD, REFINED, DeepInsight, Fotomics, Clusters, BarGraph, DistanceMatrix,
      Combination, BIE/cBIE, SuperTML-EF/VF, FeatureWrap).
- S3: Encoder-learned TRAIN intensity bounds (`IGTD` global `(lo, hi)` and `Clusters`
      per-active-channel pre-scale score bounds across all 7 modes, `ordenClusters`,
      non-consecutive `aggloKNN` classes, padding/empty-channel exclusion, prescribed `sigma==0`,
      coherent TRAIN `partial` GMM+RBF, degenerate `lo==hi`, missing vs corrupt scaler extrema,
      and post-fit mode-mutation guard).
- S4: Deep defensive isolation (including `copy_label` isolation across fields for mutable labels,
      no live estimators/scalers/raw TRAIN exposure) and pure read-only zero-side-effect invariant.
- S5: IGTD single-payload consolidation (`_build_coordinates_payload` called 1x when available,
      0x when `_coord_layout_available is False`, strict error parity).
- S6: Persistence roundtrips (fresh & distinct pre-fitted receivers), legacy/partial pickles,
      historical M1 compatibility locks (`_coord_layout_available="true"`, fractional medoids,
      missing `n_samples_seen_`, `ParamImageMethod` late-overlay vs pre-mutation S errors,
      `png_clip` unfitted fallback, resave non-revival), and pre-mutation corruption rejection.
- S7: Focal raster parity (in-process queried vs unqueried twin parity + optional standalone
      authenticated candidate_R fixture comparison via `TINTOLIB_R_PARITY_FIXTURE_DIR`).
- S8: Bounded snapshot graph invariant with respect to `N_train` (zero `O(N_train)` containers).
"""

from __future__ import annotations

import builtins
import copy
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import pickle
import platform
import random
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import PIL
from PIL import Image
import scipy
from scipy.spatial.distance import cdist
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler, normalize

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
from TINTOlib.refined import REFINED
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO
from TINTOlib.utils import coordinates as coord_utils
from TINTOlib.utils.LogScaler import LogScaler


ALL_TWELVE_ENCODERS = (
    TINTO,
    IGTD,
    REFINED,
    DeepInsight,
    Fotomics,
    Clusters,
    BarGraph,
    DistanceMatrix,
    Combination,
    BIE,
    SuperTML,
    FeatureWrap,
)

UNIVERSAL_CORE_KEYS = frozenset(
    {
        "method",
        "transformer_type",
        "feature_names",
        "spatial_metadata",
        "grid_shape",
        "layout_status",
        "layout_unavailable_reason",
        "intensity_bounds",
        "intensity_bounds_status",
    }
)

EXPECTED_KEY_COUNTS = {
    "FeatureWrap": 9,
    "BarGraph": 10,
    "DistanceMatrix": 10,
    "Combination": 10,
    "REFINED": 11,
    "TINTO": 12,
    "DeepInsight": 13,
    "Fotomics": 13,
    "BIE": 13,
    "IGTD": 14,
    "Clusters": 14,
    "SuperTML": 14,
}

EXPECTED_INIT_PARAM_NAMES = {
    "TINTO": (
        "problem", "transformer", "verbose", "pixels", "algorithm", "blur",
        "submatrix", "amplification", "distance", "steps", "option", "times",
        "train_m", "zoom", "format", "cmap", "random_seed", "png_clip",
        "relocate", "relocate_metric", "image_size", "png_channels", "target",
    ),
    "IGTD": (
        "problem", "transformer", "verbose", "scale", "fea_dist_method",
        "image_dist_method", "error", "max_step", "val_step", "switch_t",
        "min_gain", "zoom", "format", "cmap", "random_seed", "png_clip",
        "image_size", "png_channels", "target",
    ),
    "REFINED": (
        "problem", "transformer", "verbose", "hcIterations", "n_processors",
        "zoom", "format", "cmap", "random_seed", "png_clip", "image_size",
        "png_channels", "target",
    ),
    "DeepInsight": (
        "image_dim", "problem", "transformer", "verbose", "algorithm_rd",
        "assignment_method", "relocate", "algorithm_opt", "group_method",
        "zoom", "format", "cmap", "random_seed", "png_clip", "relocate_metric",
        "image_size", "png_channels", "target",
    ),
    "Fotomics": (
        "image_dim", "problem", "transformer", "verbose", "outliers",
        "min_percentile", "max_percentile", "outliers_treatment",
        "assignment_method", "relocate", "algorithm_opt", "group_method",
        "zoom", "format", "cmap", "random_seed", "png_clip", "relocate_metric",
        "image_size", "png_channels", "target",
    ),
    "Clusters": (
        "problem", "normalize", "verbose", "algorithm", "n_clusters",
        "random_seed", "n_init", "max_iter", "algorithmMethod",
        "covariance_type", "ensamMethod", "bandwidth", "kernel", "metric",
        "RBFMethod", "format", "npy_dtype", "image_size", "target",
    ),
    "BarGraph": (
        "problem", "transformer", "verbose", "pixel_width", "gap", "zoom",
        "format", "clip_bars", "target",
    ),
    "DistanceMatrix": ("problem", "transformer", "verbose", "zoom", "format", "target"),
    "Combination": (
        "problem", "transformer", "verbose", "zoom", "format", "clip_bars", "target",
    ),
    "BIE": (
        "problem", "transformer", "verbose", "precision", "zoom",
        "correlated", "format", "png_channels", "target",
    ),
    "SuperTML": (
        "problem", "transformer", "verbose", "pixels", "feature_importance",
        "font_size", "random_seed", "format", "image_size", "target",
    ),
    "FeatureWrap": (
        "problem", "transformer", "verbose", "size", "bins", "zoom", "format",
        "image_size", "png_channels", "target",
    ),
}


class _MutLabel:
    """Safe hashable mutable label verifying copy_label isolation across snapshot fields."""

    def __init__(self, key: str, payload: list):
        self.key = key
        self.payload = list(payload)

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _MutLabel) and self.key == other.key and self.payload == other.payload

    def __repr__(self) -> str:
        return f"_MutLabel({self.key!r}, {self.payload!r})"


class _UncopyableLabel:
    """Label whose deepcopy fails, verifying pre-mutation rejection of _vf_feature_names."""

    def __deepcopy__(self, memo):
        raise RuntimeError("controlled deepcopy failure")


class _AliasingMutLabel:
    """Mutable label whose deepcopy returns self (alias), rejected by copy_label."""

    def __init__(self, key: str):
        self.key = key

    def __deepcopy__(self, memo):
        return self


class _NoBoolSelector:
    """Sentinel object whose __bool__ raises AssertionError to prove zero arbitrary truthiness."""

    def __bool__(self):
        raise AssertionError("arbitrary __bool__ must not be called on unsupported selector")


def _assert_value_equal(tc: unittest.TestCase, actual, expected, *, path: str = "root") -> None:
    """Strict recursive equality by key, container type, scalar/label type, DataFrame & ndarray."""
    if expected is None:
        tc.assertIsNone(actual, msg=f"{path}: expected None, got {actual!r}")
        return
    tc.assertIs(
        type(actual),
        type(expected),
        msg=f"{path}: type mismatch ({type(actual).__name__} != {type(expected).__name__})",
    )
    if isinstance(expected, dict):
        tc.assertEqual(
            set(actual.keys()),
            set(expected.keys()),
            msg=f"{path}: dict keys mismatch",
        )
        for k in expected.keys():
            _assert_value_equal(tc, actual[k], expected[k], path=f"{path}[{k!r}]")
        return
    if isinstance(expected, (tuple, list)):
        tc.assertEqual(len(actual), len(expected), msg=f"{path}: sequence length mismatch")
        for idx, (a_item, e_item) in enumerate(zip(actual, expected)):
            _assert_value_equal(tc, a_item, e_item, path=f"{path}[{idx}]")
        return
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_exact=True,
            check_dtype=True,
            check_like=False,
        )
        if "feature" in expected.columns:
            a_types = [type(v) for v in actual["feature"].tolist()]
            e_types = [type(v) for v in expected["feature"].tolist()]
            tc.assertEqual(a_types, e_types, msg=f"{path}['feature']: label types mismatch")
        return
    if isinstance(expected, np.ndarray):
        tc.assertEqual(actual.dtype, expected.dtype, msg=f"{path}: ndarray dtype mismatch")
        tc.assertEqual(actual.shape, expected.shape, msg=f"{path}: ndarray shape mismatch")
        tc.assertTrue(actual.flags.owndata, msg=f"{path}: ndarray must own its data buffer")
        np.testing.assert_array_equal(actual, expected, err_msg=f"{path}: ndarray values mismatch")
        return
    if isinstance(expected, float) and math.isnan(expected):
        tc.assertTrue(math.isnan(actual), msg=f"{path}: expected NaN, got {actual!r}")
        return
    tc.assertEqual(actual, expected, msg=f"{path}: value mismatch ({actual!r} != {expected!r})")


def _assert_snapshot_equal(tc: unittest.TestCase, actual: dict, expected: dict, *, msg: str = "snapshot") -> None:
    _assert_value_equal(tc, actual, expected, path=msg)


def _assert_snapshot_mutation_isolated(
    tc: unittest.TestCase,
    model,
    expected_snap: dict,
    expected_bounds,
    *,
    msg: str = "isolation",
) -> None:
    """Mutate a read snapshot and verify subsequent reads remain completely equal & unshared."""
    snap_mut = model.fitted_state_
    bounds_mut = model.intensity_bounds_
    _assert_snapshot_equal(tc, snap_mut, expected_snap, msg=f"{msg}.before_mut.snap")
    _assert_value_equal(tc, bounds_mut, expected_bounds, path=f"{msg}.before_mut.bounds")

    snap_mut["method"] = "MUTATED_IN_TEST"
    for tbl_key in ("coordinates", "entity_coordinates", "feature_regions", "feature_relevance"):
        if tbl_key in snap_mut and snap_mut[tbl_key] is not None:
            snap_mut[tbl_key]["_mut_probe"] = -999
    if snap_mut.get("spatial_metadata") is not None:
        snap_mut["spatial_metadata"]["logical_shape"] = (-1, -1)
    if snap_mut.get("layout_statistics") is not None:
        snap_mut["layout_statistics"]["n_features"] = -1
    if snap_mut.get("feature_importances") is not None:
        snap_mut["feature_importances"][:] = -123.0
    if isinstance(snap_mut.get("intensity_bounds"), dict):
        snap_mut["intensity_bounds"]["domain"] = "corrupted"
        if snap_mut["intensity_bounds"].get("channels"):
            snap_mut["intensity_bounds"]["channels"][0]["bounds"] = None
    if isinstance(bounds_mut, dict):
        bounds_mut["domain"] = "corrupted_bounds"
        if bounds_mut.get("channels"):
            bounds_mut["channels"][0]["bounds"] = None

    _assert_snapshot_equal(tc, model.fitted_state_, expected_snap, msg=f"{msg}.after_mut.snap")
    _assert_value_equal(tc, model.intensity_bounds_, expected_bounds, path=f"{msg}.after_mut.bounds")


def _assert_export_dir_parity(
    tc: unittest.TestCase,
    out_a: Path,
    out_b: Path,
    *,
    problem: str,
    expect_features_positions: bool,
    label: str = "parity",
) -> None:
    """Compare problem CSV, image_exports.csv, features_positions.csv, NPY arrays, and PNG bytes/pixels."""
    manifest_a_p = out_a / "image_exports.csv"
    manifest_b_p = out_b / "image_exports.csv"
    tc.assertTrue(manifest_a_p.is_file(), msg=f"{label}: missing {manifest_a_p}")
    tc.assertTrue(manifest_b_p.is_file(), msg=f"{label}: missing {manifest_b_p}")
    man_a = pd.read_csv(manifest_a_p)
    man_b = pd.read_csv(manifest_b_p)
    tc.assertEqual(list(man_a.columns), ["sample_index", "png", "npy"], msg=f"{label}: unexpected manifest columns")
    tc.assertGreater(len(man_a), 0, msg=f"{label}: empty image_exports.csv")
    pd.testing.assert_frame_equal(man_a, man_b, check_exact=True, check_dtype=True)

    prob_a_p = out_a / f"{problem}.csv"
    prob_b_p = out_b / f"{problem}.csv"
    tc.assertTrue(prob_a_p.is_file(), msg=f"{label}: missing {prob_a_p}")
    tc.assertTrue(prob_b_p.is_file(), msg=f"{label}: missing {prob_b_p}")
    prob_a = pd.read_csv(prob_a_p)
    prob_b = pd.read_csv(prob_b_p)
    pd.testing.assert_frame_equal(prob_a, prob_b, check_exact=False, rtol=0.0, atol=0.0, check_dtype=True)

    fp_a = out_a / "features_positions.csv"
    fp_b = out_b / "features_positions.csv"
    if expect_features_positions:
        tc.assertTrue(fp_a.is_file(), msg=f"{label}: missing {fp_a}")
        tc.assertTrue(fp_b.is_file(), msg=f"{label}: missing {fp_b}")
        tc.assertEqual(fp_a.read_bytes(), fp_b.read_bytes(), msg=f"{label}: features_positions.csv mismatch")
    else:
        tc.assertFalse(fp_a.exists(), msg=f"{label}: unexpected {fp_a}")
        tc.assertFalse(fp_b.exists(), msg=f"{label}: unexpected {fp_b}")

    for npy_rel in man_a["npy"]:
        arr_a = np.load(out_a / npy_rel, allow_pickle=False)
        arr_b = np.load(out_b / npy_rel, allow_pickle=False)
        tc.assertEqual(arr_a.dtype, arr_b.dtype, msg=f"{label}/{npy_rel}: NPY dtype mismatch")
        tc.assertEqual(arr_a.shape, arr_b.shape, msg=f"{label}/{npy_rel}: NPY shape mismatch")
        np.testing.assert_array_equal(arr_a, arr_b, err_msg=f"{label}/{npy_rel}: NPY values mismatch")

    for png_rel in man_a["png"]:
        p_a = out_a / png_rel
        p_b = out_b / png_rel
        tc.assertEqual(p_a.read_bytes(), p_b.read_bytes(), msg=f"{label}/{png_rel}: PNG byte mismatch")
        with Image.open(p_a) as im_a, Image.open(p_b) as im_b:
            tc.assertEqual(im_a.mode, im_b.mode, msg=f"{label}/{png_rel}: PNG mode mismatch")
            np.testing.assert_array_equal(
                np.asarray(im_a),
                np.asarray(im_b),
                err_msg=f"{label}/{png_rel}: PNG decoded pixel mismatch",
            )


class _FailingTransformer:
    """Synthetic transformer that always raises during fit_transform."""

    def fit_transform(self, x):
        raise ValueError("controlled transformer fit failure")

    def transform(self, x):
        raise ValueError("controlled transformer transform failure")


def _make_cls_df(n_samples: int = 18, n_features: int = 6, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=2.0, scale=1.5, size=(n_samples, n_features))
    for j in range(n_features):
        X[:, j] += (j + 1) * 0.35
    y = (X[:, 0] + 0.5 * X[:, 1] > np.median(X[:, 0] + 0.5 * X[:, 1])).astype(int)
    cols = [f"f{j}" for j in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["target"] = y
    return df


def _make_reg_df(n_samples: int = 16, n_features: int = 5, seed: int = 202) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.5, scale=2.0, size=(n_samples, n_features))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.25 * rng.normal(size=n_samples)
    cols = [f"r{j}" for j in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["target"] = y
    return df


def _make_unsup_df(
    n_samples: int = 16,
    n_features: int = 4,
    seed: int = 303,
    *,
    scale: float = 1.0,
    shift: float = 0.0,
    columns=None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=1.0, scale=1.2, size=(n_samples, n_features)) * scale + shift
    for j in range(n_features):
        X[:, j] += (j + 1) * 0.2 * scale
    cols = [f"u{j}" for j in range(n_features)] if columns is None else list(columns)
    return pd.DataFrame(X, columns=cols)


def _make_typed_labels_df(n_samples: int = 14, seed: int = 404) -> pd.DataFrame:
    """Mixed distinct typed labels avoiding True/1.0 hash collisions in one DataFrame."""
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=3.0, scale=1.0, size=(n_samples, 5))
    cols = [17, False, 2.5, ("grp", 2), "s_label"]
    return pd.DataFrame(X, columns=cols)


def _make_mut_labels_df(n_samples: int = 14, seed: int = 405) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=1.5, scale=1.0, size=(n_samples, 4))
    cols = [_MutLabel(f"m{j}", [j, j + 10]) for j in range(4)]
    return pd.DataFrame(X, columns=cols)


def _make_dup_cols_cls_df(n_samples: int = 14, seed: int = 505) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, 4))
    y = (X[:, 0] > 0.0).astype(int)
    df = pd.DataFrame(X, columns=["a", "b", "a", "c"])
    df["target"] = y
    return df


def _make_const_clusters_df(n_samples: int = 16, n_features: int = 4) -> pd.DataFrame:
    return pd.DataFrame(np.ones((n_samples, n_features), dtype=np.float64), columns=[f"c{j}" for j in range(n_features)])


def _make_degen_clusters_df(n_samples: int = 16, n_features: int = 4, seed: int = 606) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.0, scale=1.5, size=(n_samples, n_features))
    X[:, 0] = 5.0  # zero-variance feature -> degenerate finite lo == hi in KDE
    return pd.DataFrame(X, columns=[f"d{j}" for j in range(n_features)])


def _make_fitted_refined_synth(
    *,
    problem: str = "unsupervised",
    transformer=None,
    columns=("g0", "g1", "g2", "g3", "g4"),
    zoom: int = 1,
    format: str = "png",
    df_fit: pd.DataFrame = None,
) -> REFINED:
    """Construct a deterministic fitted REFINED instance without invoking MPI."""
    model = REFINED(problem=problem, transformer=transformer, zoom=zoom, format=format, random_seed=1)
    d = len(columns)
    nn = math.ceil(math.sqrt(d))
    coords = np.array([[i // nn, i % nn] for i in range(d)], dtype=np.int64)
    grid = np.full((nn, nn), -1, dtype=np.int64)
    for i, (r, c) in enumerate(coords):
        grid[r, c] = i
    model.gene_names_MDS = list(range(d))
    model.coords_MDS = coords
    model.map_in_int_MDS = grid
    model._build_features_mapping(columns, coords)
    if transformer is not None:
        df = _make_unsup_df(n_samples=12, n_features=d, seed=707, columns=columns) if df_fit is None else df_fit
        transformer.fit(df)
        model._fit_transformer_type = f"{type(transformer).__module__}.{type(transformer).__qualname__}"
    else:
        model._fit_transformer_type = None
    model._fitted = True
    return model


def _build_default_instance(cls, *, problem: str = "unsupervised", seed: int = 1):
    if cls is TINTO:
        return TINTO(problem=problem, pixels=4, blur=False, random_seed=seed, relocate=None)
    if cls is IGTD:
        return IGTD(
            problem=problem,
            scale=[2, 2],
            fea_dist_method="Euclidean",
            max_step=6,
            val_step=3,
            random_seed=seed,
        )
    if cls is REFINED:
        return REFINED(problem=problem, hcIterations=1, n_processors=2, random_seed=seed)
    if cls is DeepInsight:
        return DeepInsight(image_dim=4, problem=problem, random_seed=seed, relocate=None)
    if cls is Fotomics:
        return Fotomics(image_dim=4, problem=problem, outliers=False, random_seed=seed, relocate=None)
    if cls is Clusters:
        return Clusters(problem=problem, algorithm="kmeans", n_clusters=4, random_seed=seed)
    if cls is BarGraph:
        return BarGraph(problem=problem, pixel_width=1, gap=0, zoom=1)
    if cls is DistanceMatrix:
        return DistanceMatrix(problem=problem, zoom=1)
    if cls is Combination:
        return Combination(problem=problem, zoom=1)
    if cls is BIE:
        return BIE(problem=problem, precision=32, zoom=1, correlated=(problem != "unsupervised"))
    if cls is SuperTML:
        return SuperTML(
            problem=problem,
            pixels=64,
            feature_importance=(problem != "unsupervised"),
            font_size=10,
            random_seed=seed,
        )
    if cls is FeatureWrap:
        return FeatureWrap(problem=problem, size=(8, 8), bins=4, zoom=1)
    raise AssertionError(f"Unexpected class: {cls}")


def _fit_or_synth(cls, *, problem: str = "unsupervised", df=None):
    if cls is REFINED:
        cols = tuple(df.columns[:-1]) if (df is not None and problem != "unsupervised") else (
            tuple(df.columns) if df is not None else ("u0", "u1", "u2", "u3")
        )
        return _make_fitted_refined_synth(problem=problem, transformer=MinMaxScaler(), columns=cols)
    model = _build_default_instance(cls, problem=problem)
    if df is None:
        df = _make_cls_df(16, 4, seed=111) if problem != "unsupervised" else _make_unsup_df(16, 4, seed=111)
    model.fit(df)
    return model


def _has_arial_font() -> bool:
    try:
        from PIL import ImageFont

        ImageFont.truetype("arial.ttf", 10)
        return True
    except OSError:
        return False


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _collect_forbidden_objects(obj, forbidden_types, *, _seen=None) -> list:
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return []
    _seen.add(oid)
    found = []
    if isinstance(obj, forbidden_types):
        found.append(type(obj).__name__)
        return found
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_collect_forbidden_objects(k, forbidden_types, _seen=_seen))
            found.extend(_collect_forbidden_objects(v, forbidden_types, _seen=_seen))
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            found.extend(_collect_forbidden_objects(item, forbidden_types, _seen=_seen))
    elif isinstance(obj, pd.DataFrame):
        for col in obj.columns:
            for v in obj[col].tolist():
                found.extend(_collect_forbidden_objects(v, forbidden_types, _seen=_seen))
    return found


class TestS1ApiLifecycleAndTransformerType(unittest.TestCase):
    """S1: Read-only properties, signatures, COORD preservation, lifecycle & transformer_type."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="tintolib_s1_"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_s1_api_01_readonly_properties_signatures_and_coord_boundaries(self):
        for cls in ALL_TWELVE_ENCODERS:
            with self.subTest(encoder=cls.__name__):
                sig = inspect.signature(cls.__init__)
                actual_params = tuple(p for p in sig.parameters if p != "self")
                self.assertEqual(actual_params, EXPECTED_INIT_PARAM_NAMES[cls.__name__])

                # Both properties exist and are strictly read-only (no setter/deleter)
                fs_desc = inspect.getattr_static(cls, "fitted_state_")
                ib_desc = inspect.getattr_static(cls, "intensity_bounds_")
                self.assertIsInstance(fs_desc, property)
                self.assertIsInstance(ib_desc, property)
                self.assertIsNone(fs_desc.fset)
                self.assertIsNone(fs_desc.fdel)
                self.assertIsNone(ib_desc.fset)
                self.assertIsNone(ib_desc.fdel)

                inst = _build_default_instance(cls)
                with self.assertRaises(AttributeError):
                    inst.fitted_state_ = {}
                with self.assertRaises(AttributeError):
                    del inst.fitted_state_
                with self.assertRaises(AttributeError):
                    inst.intensity_bounds_ = None
                with self.assertRaises(AttributeError):
                    del inst.intensity_bounds_

        # Preserved COORD boundary invariants
        for coord_attr in ("coordinates_", "spatial_metadata_", "get_feature_regions", "entity_coordinates_"):
            self.assertFalse(hasattr(FeatureWrap, coord_attr))
        self.assertFalse(hasattr(Clusters, "coordinates_"))
        for cls in (TINTO, IGTD, REFINED, DeepInsight, Fotomics):
            self.assertFalse(hasattr(cls, "embedding_coordinates_"))

        vf = SuperTML(problem="classification", feature_importance=True)
        with self.assertRaises(NotImplementedError):
            _ = vf.spatial_metadata_
        with self.assertRaises(NotImplementedError):
            vf.get_feature_regions()

    def test_s1_life_01_unfitted_failed_fit_refit_fit_transform_and_failed_transform(self):
        unsup_a = _make_unsup_df(16, 4, seed=11)
        unsup_b = _make_unsup_df(16, 4, seed=22, scale=5.0, shift=100.0, columns=("b0", "b1", "b2", "b3"))
        cls_a = _make_cls_df(16, 4, seed=33)
        cls_b = _make_cls_df(16, 4, seed=44)
        cls_b = cls_b.rename(columns={"f0": "x0", "f1": "x1", "f2": "x2", "f3": "x3"})

        for cls in ALL_TWELVE_ENCODERS:
            problem = "classification" if cls is SuperTML else "unsupervised"
            df_a = cls_a if problem == "classification" else unsup_a
            df_b = cls_b if problem == "classification" else unsup_b
            with self.subTest(encoder=cls.__name__):
                # 1. Unfitted instance raises RuntimeError on both properties
                m = _build_default_instance(cls, problem=problem)
                with self.assertRaises(RuntimeError):
                    _ = m.fitted_state_
                with self.assertRaises(RuntimeError):
                    _ = m.intensity_bounds_

                # 2. Failed initial fit via controlled _load_data failure
                with patch.object(m, "_load_data", side_effect=TypeError("controlled load failure")):
                    with self.assertRaises(TypeError):
                        m.fit(df_a)
                self.assertFalse(m._fitted)
                with self.assertRaises(RuntimeError):
                    _ = m.fitted_state_
                with self.assertRaises(RuntimeError):
                    _ = m.intensity_bounds_

                # 3. Failed initial fit via controlled failing transformer (compatible classes only)
                if cls is not Clusters:
                    m_tr_fail = _build_default_instance(cls, problem=problem)
                    m_tr_fail.transformer = _FailingTransformer()
                    with self.assertRaises(ValueError):
                        m_tr_fail.fit(df_a)
                    self.assertFalse(m_tr_fail._fitted)
                    with self.assertRaises(RuntimeError):
                        _ = m_tr_fail.fitted_state_
                    with self.assertRaises(RuntimeError):
                        _ = m_tr_fail.intensity_bounds_

                # 4. Valid fit (or synth for REFINED) -> valid snapshot
                m = _fit_or_synth(cls, problem=problem, df=df_a)
                snap_a = m.fitted_state_
                bounds_a = m.intensity_bounds_
                self.assertEqual(snap_a["method"], cls.__name__)
                self.assertEqual(len(snap_a), EXPECTED_KEY_COUNTS[cls.__name__])
                self.assertEqual(snap_a["intensity_bounds"], bounds_a)

                # 5. Failed transform preserves prior valid fit state
                with patch.object(m, "_transformAlg", side_effect=RuntimeError("controlled transform fail")):
                    with self.assertRaises(RuntimeError):
                        m.transform(df_a, str(self.root / f"{cls.__name__}_tfail"))
                self.assertTrue(m._fitted)
                self.assertEqual(m.fitted_state_["feature_names"], snap_a["feature_names"])
                self.assertEqual(m.intensity_bounds_, bounds_a)

                # 6. Failed fit_transform AFTER _fitAlg leaves _fitted=False & blocks both properties
                if cls is not REFINED:
                    with patch.object(m, "_transformAlg", side_effect=RuntimeError("controlled export fail")):
                        with self.assertRaises(RuntimeError):
                            m.fit_transform(df_b, str(self.root / f"{cls.__name__}_ftfail"))
                    self.assertFalse(m._fitted)
                    with self.assertRaises(RuntimeError):
                        _ = m.fitted_state_
                    with self.assertRaises(RuntimeError):
                        _ = m.intensity_bounds_

                    # 7. Recovery refit on df_b updates snapshot cleanly with zero stale A remnants
                    m.fit(df_b)
                    snap_b = m.fitted_state_
                    self.assertTrue(m._fitted)
                    if snap_b["feature_names"] is not None:
                        expected_cols = tuple(df_b.columns[:-1]) if problem != "unsupervised" else tuple(df_b.columns)
                        self.assertEqual(snap_b["feature_names"], expected_cols)
                else:
                    # Failed refit via _fitAlg on REFINED clears _fitted
                    with patch.object(m, "_fitAlg", side_effect=RuntimeError("controlled mpi fail")):
                        with self.assertRaises(RuntimeError):
                            m.fit(df_b)
                    self.assertFalse(m._fitted)
                    with self.assertRaises(RuntimeError):
                        _ = m.fitted_state_
                    with self.assertRaises(RuntimeError):
                        _ = m.intensity_bounds_

    def test_s1_life_02_mode_switching_refits_clean_opposite_state(self):
        df_cls = _make_cls_df(16, 4, seed=55)
        df_u = _make_unsup_df(16, 4, seed=56)

        # TINTO: relocate='lsa' <-> None
        tinto = TINTO(problem="unsupervised", pixels=4, blur=False, submatrix=True, relocate="lsa", random_seed=1)
        tinto.fit(df_u)
        self.assertEqual(tinto.fitted_state_["relocate_fit_mode"], "lsa")
        tinto.relocate = None
        tinto.fit(df_u)
        self.assertIsNone(tinto.fitted_state_["relocate_fit_mode"])

        # DeepInsight & Fotomics: rev -> avg preserves _features_relevance attr while status='unavailable'
        for cls in (DeepInsight, Fotomics):
            m = cls(image_dim=4, problem="unsupervised", group_method="rev", random_seed=1, relocate=None)
            m.fit(df_u)
            s_rev = m.fitted_state_
            self.assertEqual(s_rev["feature_relevance_status"], "available")
            self.assertIsNotNone(s_rev["feature_relevance"])
            m._group_method = "avg"
            m.fit(df_u)
            # Lock from test_coord_api_02.py:303 preserved
            self.assertIsNotNone(m._features_relevance)
            self.assertIsNone(m.feature_relevance_)
            s_avg = m.fitted_state_
            self.assertIsNone(s_avg["feature_relevance"])
            self.assertEqual(s_avg["feature_relevance_status"], "unavailable")

        # Clusters: kmeans(RBF=True) -> gaussianMix -> mixMethod
        clu = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, RBFMethod=True, random_seed=1)
        clu.fit(df_u)
        self.assertIsNotNone(clu.fitted_state_["rbf_bandwidths"])
        self.assertIsNotNone(clu.fitted_state_["cluster_order"])
        clu.algorithm = "gaussianMix"
        clu.covariance_type = "full"
        clu.RBFMethod = None
        clu.fit(df_u)
        self.assertNotIn("sigma", clu.__dict__)
        s_gmm = clu.fitted_state_
        self.assertEqual(s_gmm["algorithm"], "gaussianMix")
        self.assertIsNone(s_gmm["cluster_order"])
        self.assertIsNone(s_gmm["rbf_bandwidths"])

        # BIE: correlated=True -> correlated=False
        bie = BIE(problem="classification", correlated=True)
        bie.fit(df_cls)
        self.assertEqual(bie.fitted_state_["order_source"], "learned_pearson_greedy")
        bie.correlated = False
        bie.fit(df_cls)
        self.assertEqual(bie.fitted_state_["order_source"], "original_order")
        self.assertEqual(bie.fitted_state_["feature_order_indices"], (0, 1, 2, 3))

        # SuperTML: VF <-> EF clears opposite-mode attributes
        stml = SuperTML(problem="classification", pixels=64, feature_importance=True, random_seed=1)
        stml.fit(df_cls)
        self.assertEqual(stml.fitted_state_["variant"], "VF")
        self.assertNotIn("columns", stml.__dict__)
        stml.feature_importance = False
        stml.fit(df_cls)
        self.assertEqual(stml.fitted_state_["variant"], "EF")
        self.assertNotIn("feature_importances", stml.__dict__)
        self.assertIsNone(stml.fitted_state_["feature_importances"])
        stml.feature_importance = True
        stml.fit(df_cls)
        self.assertEqual(stml.fitted_state_["variant"], "VF")
        self.assertNotIn("columns", stml.__dict__)

    def test_s1_trtype_01_fitted_transformer_type_immune_to_post_fit_mutation(self):
        df_u = _make_unsup_df(16, 4, seed=77)
        df_cls = _make_cls_df(16, 4, seed=78)

        for cls in ALL_TWELVE_ENCODERS:
            if cls is Clusters:
                # Clusters has mandatory self.scale = StandardScaler (no transformer= kwarg)
                clu = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, random_seed=1)
                clu.fit(df_u)
                self.assertEqual(
                    clu.fitted_state_["transformer_type"],
                    "sklearn.preprocessing._data.StandardScaler",
                )
                clu.transformer = RobustScaler()
                self.assertEqual(
                    clu.fitted_state_["transformer_type"],
                    "sklearn.preprocessing._data.StandardScaler",
                )
                # Manual extra transformer attached BEFORE fit does not falsely claim chain is solely StandardScaler
                clu_extra = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, random_seed=1)
                clu_extra.transformer = MinMaxScaler()
                clu_extra.fit(df_u)
                self.assertEqual(
                    clu_extra.fitted_state_["transformer_type"],
                    "sklearn.preprocessing._data.MinMaxScaler -> sklearn.preprocessing._data.StandardScaler",
                )
                continue

            problem = "classification" if cls is SuperTML else "unsupervised"
            df = df_cls if problem == "classification" else df_u

            for tr_obj, expected in (
                (StandardScaler(), "sklearn.preprocessing._data.StandardScaler"),
                (None, None),
            ):
                with self.subTest(encoder=cls.__name__, tr=expected):
                    if cls is REFINED:
                        m = _make_fitted_refined_synth(
                            problem=problem,
                            transformer=copy.deepcopy(tr_obj),
                            columns=tuple(df.columns),
                        )
                    else:
                        m = _build_default_instance(cls, problem=problem)
                        m.transformer = copy.deepcopy(tr_obj)
                        m.fit(df)
                    self.assertEqual(m.fitted_state_["transformer_type"], expected)
                    # Mutating self.transformer AFTER fit must not change fitted_state_["transformer_type"]
                    m.transformer = RobustScaler() if tr_obj is None else None
                    self.assertEqual(m.fitted_state_["transformer_type"], expected)

    def test_s1_life_03_fit_transform_success_and_subsequent_transform(self):
        """Successful fit_transform on all supported non-MPI encoders (REFINED deferred to MPI profile)."""
        df_u = _make_unsup_df(12, 4, seed=81)
        df_cls = _make_cls_df(12, 4, seed=82)

        base_specs = (
            ("TINTO", TINTO, {"problem": "unsupervised", "pixels": 4, "blur": False, "format": "both", "random_seed": 1, "relocate": None}, df_u, True),
            ("TINTO_lsa", TINTO, {"problem": "unsupervised", "pixels": 4, "blur": False, "submatrix": True, "relocate": "lsa", "format": "both", "random_seed": 1}, df_u, True),
            ("IGTD", IGTD, {"problem": "unsupervised", "scale": [2, 2], "fea_dist_method": "Euclidean", "max_step": 6, "val_step": 3, "format": "both", "random_seed": 1}, df_u, True),
            ("DeepInsight", DeepInsight, {"image_dim": 4, "problem": "unsupervised", "group_method": "rev", "format": "both", "random_seed": 1, "relocate": None}, df_u, True),
            ("Fotomics", Fotomics, {"image_dim": 4, "problem": "unsupervised", "outliers": False, "relocate": "lsa", "format": "both", "random_seed": 1}, df_u, True),
            ("Clusters", Clusters, {"problem": "unsupervised", "algorithm": "kmeans", "n_clusters": 4, "RBFMethod": True, "format": "both", "random_seed": 1}, df_u, False),
            ("BarGraph", BarGraph, {"problem": "unsupervised", "pixel_width": 2, "gap": 1, "clip_bars": True, "format": "both"}, df_u, False),
            ("DistanceMatrix", DistanceMatrix, {"problem": "unsupervised", "zoom": 1, "format": "both"}, df_u, False),
            ("Combination", Combination, {"problem": "unsupervised", "clip_bars": True, "format": "both"}, df_u, False),
            ("BIE_cBIE", BIE, {"problem": "classification", "precision": 32, "correlated": True, "format": "both"}, df_cls, False),
            ("FeatureWrap", FeatureWrap, {"problem": "unsupervised", "size": (8, 8), "bins": 4, "format": "both"}, df_u, False),
        )
        for label, cls, kwargs, df_in, has_fp in base_specs:
            with self.subTest(fit_transform=label):
                out_ft = self.root / f"ft_{label}"
                out_t2 = self.root / f"t2_{label}"
                m_ft = cls(**kwargs)
                ret = m_ft.fit_transform(df_in, str(out_ft))
                self.assertIsNone(ret)
                self.assertIs(m_ft._fitted, True)
                self.assertTrue((out_ft / f"{kwargs['problem']}.csv").is_file())
                self.assertTrue((out_ft / "image_exports.csv").is_file())

                m_ref = cls(**kwargs)
                m_ref.fit(df_in)
                snap_ft = m_ft.fitted_state_
                bounds_ft = m_ft.intensity_bounds_
                _assert_snapshot_equal(self, snap_ft, m_ref.fitted_state_, msg=f"ft_{label}.snap")
                _assert_value_equal(self, bounds_ft, m_ref.intensity_bounds_, path=f"ft_{label}.bounds")

                # Subsequent transform succeeds and preserves snapshots + exact export parity
                ret_t = m_ft.transform(df_in, str(out_t2))
                self.assertIsNone(ret_t)
                _assert_snapshot_equal(self, m_ft.fitted_state_, snap_ft, msg=f"ft_{label}.post_t.snap")
                _assert_value_equal(self, m_ft.intensity_bounds_, bounds_ft, path=f"ft_{label}.post_t.bounds")
                _assert_export_dir_parity(
                    self, out_ft, out_t2, problem=kwargs["problem"], expect_features_positions=has_fp, label=f"ft_{label}"
                )

        # SuperTML-EF and SuperTML-VF require resolvable arial.ttf (controlled global RNG restored)
        if _has_arial_font():
            for label, fi, problem, df_in in (
                ("SuperTML_EF", False, "unsupervised", df_u),
                ("SuperTML_VF", True, "classification", df_cls),
            ):
                with self.subTest(fit_transform=label):
                    out_ft = self.root / f"ft_{label}"
                    out_t2 = self.root / f"t2_{label}"
                    np_state = np.random.get_state()
                    py_state = random.getstate()
                    try:
                        np.random.seed(2468)
                        m_ft = SuperTML(
                            problem=problem,
                            pixels=64,
                            feature_importance=fi,
                            font_size=10,
                            format="both",
                            random_seed=1,
                        )
                        ret = m_ft.fit_transform(df_in, str(out_ft))
                        np.random.seed(2468)
                        m_ref = SuperTML(
                            problem=problem,
                            pixels=64,
                            feature_importance=fi,
                            font_size=10,
                            format="both",
                            random_seed=1,
                        )
                        m_ref.fit(df_in)
                    finally:
                        np.random.set_state(np_state)
                        random.setstate(py_state)

                    self.assertIsNone(ret)
                    self.assertIs(m_ft._fitted, True)
                    snap_ft = m_ft.fitted_state_
                    _assert_snapshot_equal(self, snap_ft, m_ref.fitted_state_, msg=f"ft_{label}.snap")
                    self.assertIsNone(m_ft.intensity_bounds_)
                    m_ft.transform(df_in, str(out_t2))
                    _assert_snapshot_equal(self, m_ft.fitted_state_, snap_ft, msg=f"ft_{label}.post_t.snap")
                    _assert_export_dir_parity(
                        self, out_ft, out_t2, problem=problem, expect_features_positions=False, label=f"ft_{label}"
                    )


class TestS2MethodSchemasAndIndependentOracles(unittest.TestCase):
    """S2: Exact schemas and independent mathematical oracles across all 12 encoders."""

    def test_s2_a1_01_mapping_methods_and_independent_oracles(self):
        df_u = _make_unsup_df(16, 4, seed=120)

        # 1. TINTO (relocate='lsa' and None)
        tinto_lsa = TINTO(problem="unsupervised", pixels=4, blur=False, submatrix=True, relocate="lsa", random_seed=1)
        tinto_lsa.fit(df_u)
        st = tinto_lsa.fitted_state_
        self.assertEqual(len(st), 12)
        self.assertEqual(st["relocate_fit_mode"], "lsa")
        self.assertEqual(st["grid_shape"], (4, 4))
        self.assertEqual(st["layout_status"], "available")
        self.assertIsNone(st["layout_unavailable_reason"])
        self.assertIsNone(st["intensity_bounds"])
        self.assertEqual(st["intensity_bounds_status"], "not_applicable")
        self.assertIsNone(tinto_lsa.intensity_bounds_)
        pd.testing.assert_frame_equal(st["coordinates"], tinto_lsa.coordinates_)
        self.assertEqual(st["spatial_metadata"], tinto_lsa.spatial_metadata_)
        self.assertEqual(st["layout_statistics"], tinto_lsa.layout_statistics_)
        self.assertEqual(st["feature_names"], tinto_lsa.feature_names_)

        # 2. IGTD: exact 14-key lock + capture real err via wrapper spy (no model.err assumption!)
        igtd = IGTD(
            problem="unsupervised",
            scale=[2, 3],
            fea_dist_method="Euclidean",
            max_step=8,
            val_step=4,
            random_seed=1,
        )
        captured = {}
        orig_train = igtd._IGTD__training

        def _spy_training(source, target):
            idx_rec, err_rec, run_t = orig_train(source=source, target=target)
            captured["index"] = np.array(idx_rec, copy=True)
            captured["err"] = np.array(err_rec, copy=True)
            return idx_rec, err_rec, run_t

        with patch.object(igtd, "_IGTD__training", side_effect=_spy_training):
            igtd.fit(df_u)

        si = igtd.fitted_state_
        expected_igtd_keys = {
            "method", "transformer_type", "feature_names", "coordinates",
            "spatial_metadata", "grid_shape", "layout_statistics",
            "layout_status", "layout_unavailable_reason", "intensity_bounds",
            "intensity_bounds_status", "selected_permutation",
            "best_record_index", "objective_value",
        }
        self.assertEqual(set(si.keys()), expected_igtd_keys)
        self.assertFalse(hasattr(igtd, "err"))
        oracle_min_id = int(np.argmin(captured["err"]))
        oracle_obj = float(captured["err"][oracle_min_id])
        oracle_perm = tuple(int(v) for v in captured["index"][oracle_min_id, :].tolist())
        self.assertEqual(si["best_record_index"], oracle_min_id)
        self.assertAlmostEqual(si["objective_value"], oracle_obj, places=12)
        self.assertEqual(si["selected_permutation"], oracle_perm)
        self.assertEqual(si["grid_shape"], (2, 3))
        # Verify slot -> feature orientation (NOT inverted)
        for slot, feat_idx in enumerate(si["selected_permutation"]):
            row_df = si["coordinates"].iloc[feat_idx]
            self.assertEqual((int(row_df["row"]), int(row_df["column"])), (slot // 3, slot % 3))

        # 3. REFINED (synthetic base profile)
        ref = _make_fitted_refined_synth(columns=("g0", "g1", "g2", "g3", "g4"))
        sr = ref.fitted_state_
        self.assertEqual(len(sr), 11)
        self.assertEqual(sr["method"], "REFINED")
        self.assertEqual(sr["grid_shape"], (3, 3))
        self.assertIsNone(ref.intensity_bounds_)
        self.assertEqual(sr["intensity_bounds_status"], "not_applicable")
        pd.testing.assert_frame_equal(sr["coordinates"], ref.coordinates_)

        # 4. DeepInsight: independent SVD oracle on post-transformer TRAIN
        di = DeepInsight(image_dim=4, problem="unsupervised", group_method="rev", random_seed=1, relocate=None)
        di.fit(df_u)
        sdi = di.fitted_state_
        self.assertEqual(len(sdi), 13)
        self.assertEqual(sdi["feature_relevance_status"], "available")
        self.assertIsNone(di.intensity_bounds_)
        X_scaled = MinMaxScaler().fit_transform(df_u.to_numpy())
        centered = X_scaled - X_scaled.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        raw_rel = np.abs(vt[0])
        oracle_di_rel = 1.0 + (raw_rel - raw_rel.min()) / (raw_rel.max() - raw_rel.min())
        np.testing.assert_allclose(
            sdi["feature_relevance"]["encoder_relevance"].to_numpy(),
            oracle_di_rel,
            atol=1e-12,
            rtol=0.0,
        )
        pd.testing.assert_frame_equal(sdi["feature_relevance"], di.feature_relevance_)

        # 5. Fotomics: independent norm of continuous pre-discretization _features_coord (+1)
        ft = Fotomics(image_dim=4, problem="unsupervised", outliers=False, relocate="lsa", random_seed=1)
        ft.fit(df_u)
        sft = ft.fitted_state_
        self.assertEqual(len(sft), 13)
        self.assertEqual(sft["feature_relevance_status"], "available")
        self.assertIsNone(ft.intensity_bounds_)
        oracle_ft_rel = np.linalg.norm(ft._features_coord, axis=1) + 1.0
        np.testing.assert_allclose(
            sft["feature_relevance"]["encoder_relevance"].to_numpy(),
            oracle_ft_rel,
            atol=1e-12,
            rtol=0.0,
        )
        pd.testing.assert_frame_equal(sft["feature_relevance"], ft.feature_relevance_)

    def test_s2_a2_01_clusters_all_modes_and_post_fit_config_guard(self):
        df_u = _make_unsup_df(18, 5, seed=130)

        mono_specs = (
            ("kmeans", {"n_clusters": 5, "RBFMethod": False, "random_seed": 1}),
            ("kmeans", {"n_clusters": 5, "RBFMethod": True, "random_seed": 1}),
            ("kmedoids", {"n_clusters": 5, "metric": "manhattan", "RBFMethod": False, "random_seed": 1}),
            ("kmedoids", {"n_clusters": 5, "metric": "euclidean", "RBFMethod": True, "random_seed": 1}),
            ("gaussianMix", {"n_clusters": 4, "random_seed": 1}),
            ("aggloKNN", {"n_clusters": 4, "metric": "euclidean"}),
            ("factor", {"n_clusters": 3, "random_seed": 1}),
            ("kde", {"metric": "euclidean"}),
        )
        for alg, kwargs in mono_specs:
            with self.subTest(algorithm=alg, kwargs=kwargs):
                clu = Clusters(problem="unsupervised", algorithm=alg, **kwargs)
                clu.fit(df_u)
                sc = clu.fitted_state_
                self.assertEqual(len(sc), 14)
                self.assertEqual(sc["method"], "Clusters")
                self.assertEqual(sc["algorithm"], alg)
                self.assertEqual(sc["layout_status"], "available")
                self.assertEqual(sc["grid_shape"], tuple(clu.spatial_metadata_["logical_shape"]))
                pd.testing.assert_frame_equal(sc["entity_coordinates"], clu.entity_coordinates_)
                self.assertEqual(len(sc["entity_coordinates"].columns), 18)
                self.assertNotIn("medoid_indices", sc)
                if alg == "kde":
                    self.assertEqual(sc["feature_names"], tuple(df_u.columns))
                    self.assertEqual(sc["n_entities_by_channel"], (5,))
                else:
                    self.assertIsNone(sc["feature_names"])
                if alg in ("kmeans", "kmedoids"):
                    self.assertEqual(sc["cluster_order"], tuple(int(v) for v in clu.ordenClusters))
                else:
                    self.assertIsNone(sc["cluster_order"])
                if kwargs.get("RBFMethod"):
                    self.assertIsInstance(sc["rbf_bandwidths"], tuple)
                    self.assertEqual(len(sc["rbf_bandwidths"]), 1)
                    self.assertGreater(sc["rbf_bandwidths"][0], 0.0)
                else:
                    self.assertIsNone(sc["rbf_bandwidths"])

        # mixMethod 2-channel (empty channel B excluded from intensity_bounds_)
        mix = Clusters(
            problem="unsupervised",
            algorithm="mixMethod",
            ensamMethod=["kmeans", "kmedoids"],
            n_clusters=5,
            metric="euclidean",
            RBFMethod=True,
            random_seed=1,
        )
        mix.fit(df_u)
        sm = mix.fitted_state_
        self.assertEqual(sm["algorithm"], "mixMethod")
        self.assertEqual(sm["grid_shape"], (3, 3, 3))
        self.assertIsNone(sm["cluster_order"])
        self.assertEqual(sm["n_entities_by_channel"], (5, 5))
        self.assertEqual(len(sm["rbf_bandwidths"]), 2)
        self.assertEqual(len(sm["intensity_bounds"]["channels"]), 2)

        # Post-fit config mutation guard (M2): mutating RBFMethod/algorithm/metric/ensamMethod raises RuntimeError
        # on fitted_state_ & intensity_bounds_, without breaking existing COORD entity_coordinates_
        mut_rbf = copy.deepcopy(mix)
        mut_rbf.RBFMethod = False
        with self.assertRaises(RuntimeError):
            _ = mut_rbf.fitted_state_
        with self.assertRaises(RuntimeError):
            _ = mut_rbf.intensity_bounds_
        _ = mut_rbf.entity_coordinates_  # original COORD untouched

        mut_alg = copy.deepcopy(mix)
        mut_alg.algorithm = "kmeans"
        with self.assertRaises(RuntimeError):
            _ = mut_alg.fitted_state_
        with self.assertRaises(RuntimeError):
            _ = mut_alg.intensity_bounds_

        mut_metric = copy.deepcopy(mix)
        mut_metric.metric = "cityblock"
        with self.assertRaises(RuntimeError):
            _ = mut_metric.fitted_state_
        with self.assertRaises(RuntimeError):
            _ = mut_metric.intensity_bounds_

        mut_ensam = copy.deepcopy(mix)
        mut_ensam.ensamMethod = ["kmedoids", "kmeans"]
        with self.assertRaises(RuntimeError):
            _ = mut_ensam.fitted_state_
        with self.assertRaises(RuntimeError):
            _ = mut_ensam.intensity_bounds_

    def test_s2_a2_02_clusters_optional_ssim_list_selection(self):
        if not _has_module("skimage"):
            self.skipTest("scikit-image not installed")
        # K >= 9 ensures dim = ceil(sqrt(K)) >= 3 for valid SSIM win_size >= 3
        df_u = _make_unsup_df(24, 4, seed=131)
        clu = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=[9, 12], random_seed=1)
        clu.fit(df_u)
        sc = clu.fitted_state_
        self.assertIn(sc["n_entities_by_channel"][0], (9, 12))
        self.assertEqual(len(sc["intensity_bounds"]["channels"][0]["bounds"]), sc["n_entities_by_channel"][0])

    def test_s2_b_01_family_b_bie_supertml_and_featurewrap(self):
        df_u = _make_unsup_df(16, 4, seed=140)
        df_cls = _make_cls_df(18, 5, seed=141)
        df_reg = _make_reg_df(16, 5, seed=142)
        df_dup = _make_dup_cols_cls_df(14, seed=143)

        # 1. BarGraph, DistanceMatrix, Combination (10 keys each, intensity_bounds_=None)
        for cls, kwargs, expected_shape in (
            (BarGraph, {"problem": "unsupervised", "pixel_width": 2, "gap": 1, "clip_bars": True}, (13, 13)),
            (DistanceMatrix, {"problem": "unsupervised", "zoom": 2}, (4, 4)),
            (Combination, {"problem": "unsupervised", "clip_bars": True}, (4, 4, 3)),
        ):
            with self.subTest(encoder=cls.__name__):
                m = cls(**kwargs)
                m.fit(df_u)
                snap = m.fitted_state_
                self.assertEqual(len(snap), 10)
                self.assertEqual(snap["feature_names"], tuple(df_u.columns))
                self.assertEqual(snap["grid_shape"], expected_shape)
                self.assertEqual(snap["layout_status"], "available")
                self.assertIsNone(snap["intensity_bounds"])
                self.assertEqual(snap["intensity_bounds_status"], "not_applicable")
                self.assertIsNone(m.intensity_bounds_)
                pd.testing.assert_frame_equal(snap["feature_regions"], m.get_feature_regions())
                self.assertEqual(snap["spatial_metadata"], m.spatial_metadata_)

        # 2. BIE classic, unsupervised, supervised cBIE (independent Pearson/greedy oracle)
        bie_sup = BIE(problem="classification", precision=32, correlated=True)
        bie_sup.fit(df_cls)
        sb = bie_sup.fitted_state_
        self.assertEqual(len(sb), 13)
        self.assertEqual(sb["order_source"], "learned_pearson_greedy")
        self.assertEqual(sb["feature_names"], tuple(df_cls.columns[:-1]))
        self.assertEqual(sb["grid_shape"], (5, 32))
        self.assertIsNone(bie_sup.intensity_bounds_)
        # Independent Pearson/greedy oracle on post-MinMaxScaler X and y
        x_sc = pd.DataFrame(MinMaxScaler().fit_transform(df_cls.iloc[:, :-1]), columns=df_cls.columns[:-1])
        y_s = df_cls.iloc[:, -1].reset_index(drop=True)
        corr = pd.concat([x_sc.reset_index(drop=True), y_s], axis=1).corr().abs().to_numpy()
        d = 5
        oracle_order = [int(np.argmax(corr[:d, d]))]
        vis = np.zeros(d, dtype=bool)
        vis[oracle_order[0]] = True
        for _ in range(d - 1):
            cand = corr[:d, oracle_order[-1]].copy()
            cand[vis] = -1.0
            oracle_order.append(int(np.argmax(cand)))
            vis[oracle_order[-1]] = True
        self.assertEqual(sb["feature_order_indices"], tuple(oracle_order))
        self.assertEqual(sb["ordered_feature_names"], tuple(df_cls.columns[i] for i in oracle_order))

        # 3. BIE duplicate-column supervised cBIE (D-S4)
        bie_dup = BIE(problem="classification", transformer=None, correlated=True)
        bie_dup.fit(df_dup)
        with self.assertRaises(RuntimeError):
            bie_dup.get_feature_regions()
        sdup = bie_dup.fitted_state_
        self.assertEqual(sdup["layout_status"], "unavailable")
        self.assertEqual(sdup["layout_unavailable_reason"], "ambiguous_duplicate_feature_names")
        self.assertIsNone(sdup["feature_regions"])
        self.assertIsNone(sdup["spatial_metadata"])
        self.assertIsNone(sdup["grid_shape"])
        self.assertIsNone(sdup["feature_order_indices"])
        self.assertIsNone(sdup["ordered_feature_names"])
        self.assertEqual(sdup["order_source"], "learned_pearson_greedy")
        self.assertEqual(sdup["feature_names"], ("a", "b", "a", "c"))

        # 4. SuperTML-EF
        ef = SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=1)
        ef.fit(df_u)
        sef = ef.fitted_state_
        self.assertEqual(len(sef), 14)
        self.assertEqual(sef["variant"], "EF")
        self.assertEqual(sef["grid_columns"], math.ceil(math.sqrt(4)))
        self.assertEqual(sef["grid_shape"], (64, 64, 3))
        self.assertIsNone(sef["feature_importances"])
        self.assertIsNone(sef["feature_importances_source"])
        self.assertEqual(sef["layout_status"], "available")
        self.assertIsNone(ef.intensity_bounds_)

        # 5. SuperTML-VF (classification & regression): spy on real RF fit with RNG restored (NO column-permutation equivariance claim!)
        for problem, df_in, rf_cls, expected_src in (
            ("classification", df_cls, RandomForestClassifier, "random_forest_classifier"),
            ("regression", df_reg, RandomForestRegressor, "random_forest_regressor"),
        ):
            with self.subTest(supertml_vf=problem):
                rng_state = np.random.get_state()
                captured_imp = {}
                orig_rf_fit = rf_cls.fit

                def _spy_rf_fit(rf_self, X_fit, y_fit, *args, **kwargs):
                    res = orig_rf_fit(rf_self, X_fit, y_fit, *args, **kwargs)
                    captured_imp["importances"] = np.array(rf_self.feature_importances_, dtype=np.float64, copy=True)
                    captured_imp["n_features"] = X_fit.shape[1]
                    return res

                try:
                    np.random.seed(98765)
                    vf = SuperTML(problem=problem, pixels=64, feature_importance=True, random_seed=7)
                    with patch.object(rf_cls, "fit", autospec=True, side_effect=_spy_rf_fit):
                        vf.fit(df_in)
                finally:
                    np.random.set_state(rng_state)

                svf = vf.fitted_state_
                self.assertEqual(len(svf), 14)
                self.assertEqual(svf["variant"], "VF")
                self.assertEqual(svf["layout_status"], "not_applicable")
                self.assertEqual(svf["layout_unavailable_reason"], "dynamic_observation_dependent_layout")
                self.assertIsNone(svf["feature_regions"])
                self.assertIsNone(svf["spatial_metadata"])
                self.assertIsNone(svf["grid_shape"])
                self.assertIsNone(svf["grid_columns"])
                self.assertEqual(svf["feature_names"], tuple(df_in.columns[:-1]))
                self.assertEqual(svf["feature_importances_source"], expected_src)
                self.assertNotIn("feature_relevance", svf)
                self.assertEqual(svf["feature_importances"].dtype, np.float64)
                self.assertTrue(svf["feature_importances"].flags.owndata)
                np.testing.assert_array_equal(svf["feature_importances"], captured_imp["importances"])
                self.assertEqual(len(svf["feature_importances"]), captured_imp["n_features"])
                self.assertIsNone(vf.intensity_bounds_)

                # Mutating feature_importance after fit raises RuntimeError on fitted_state_
                vf_mut = copy.deepcopy(vf)
                vf_mut.feature_importance = False
                with self.assertRaises(RuntimeError):
                    _ = vf_mut.fitted_state_

        # 6. FeatureWrap (exact 9 keys, TRAIN-fitted columns, layout not exposed)
        fw = FeatureWrap(problem="unsupervised", size=(8, 8), bins=4, zoom=1)
        fw.fit(df_u)
        sfw = fw.fitted_state_
        self.assertEqual(set(sfw.keys()), UNIVERSAL_CORE_KEYS)
        self.assertEqual(sfw["method"], "FeatureWrap")
        self.assertIsNone(sfw["feature_names"])
        self.assertIsNone(sfw["spatial_metadata"])
        self.assertIsNone(sfw["grid_shape"])
        self.assertEqual(sfw["layout_status"], "not_applicable")
        self.assertEqual(sfw["layout_unavailable_reason"], "bit_packed_layout_not_exposed")
        self.assertIsNone(sfw["intensity_bounds"])
        self.assertEqual(sfw["intensity_bounds_status"], "not_applicable")
        self.assertIsNone(fw.intensity_bounds_)


class TestS3IntensityBounds(unittest.TestCase):
    """S3: Independent TRAIN bounds oracles for IGTD and Clusters."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="tintolib_s3_"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_s3_bounds_igtd_oracle_shifted_transform_and_legacy(self):
        df_train = _make_unsup_df(16, 4, seed=210, scale=3.0, shift=10.0)
        df_shifted = df_train * 10.0 + 50.0

        igtd = IGTD(
            problem="unsupervised",
            transformer=None,
            scale=[2, 2],
            fea_dist_method="Euclidean",
            max_step=6,
            val_step=3,
            format="npy",
            random_seed=1,
        )
        igtd.fit(df_train)
        expected = (float(df_train.to_numpy().min()), float(df_train.to_numpy().max()))
        self.assertEqual(igtd.intensity_bounds_, expected)
        self.assertEqual(igtd.fitted_state_["intensity_bounds"], expected)
        self.assertEqual(igtd.fitted_state_["intensity_bounds_status"], "available")

        igtd.transform(df_shifted, str(self.root / "igtd_shifted"))
        self.assertEqual(igtd.intensity_bounds_, expected)

        # Legacy IGTD without _intensity_bounds
        pkl = self.root / "igtd_legacy.pkl"
        igtd.saveHyperparameters(str(pkl))
        raw = pickle.loads(pkl.read_bytes())
        raw.pop("_intensity_bounds", None)
        raw.pop("_fit_objective_value", None)
        pkl_leg = self.root / "igtd_legacy_nobounds.pkl"
        pkl_leg.write_bytes(pickle.dumps(raw))
        rx = IGTD(problem="unsupervised", scale=[2, 2], format="npy")
        rx.loadHyperparameters(str(pkl_leg))
        self.assertIsNone(rx.intensity_bounds_)
        self.assertIsNone(rx.fitted_state_["intensity_bounds"])
        self.assertEqual(rx.fitted_state_["intensity_bounds_status"], "unavailable")
        self.assertEqual(rx.fitted_state_["layout_status"], "available")

    def test_s3_bounds_clusters_all_modes_independent_pre_scale_oracles(self):
        df_u = _make_unsup_df(18, 5, seed=220)
        df_shifted = df_u * 8.0 + 75.0

        # 1. Mono kmeans (non-RBF, K=5 -> 3x3 with 4 padding slots excluded, ordenClusters mapped!)
        km = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=5, RBFMethod=False, random_seed=1)
        km.fit(df_u)
        X_sc = km.scale.transform(df_u.to_numpy())
        raw_dist = km.model.transform(X_sc)
        orden = [int(v) for v in km.ordenClusters]
        expected_pairs = tuple((float(raw_dist[:, e].min()), float(raw_dist[:, e].max())) for e in orden)
        ib = km.intensity_bounds_
        self.assertEqual(ib["domain"], "pre_scale_entity_score")
        self.assertEqual(ib["target_scale"], (0.0, 255.0))
        self.assertEqual(len(ib["channels"]), 1)
        ch0 = ib["channels"][0]
        self.assertEqual(ch0["ordering"], "ordenClusters")
        self.assertEqual(ch0["entity_ids"], tuple(orden))
        self.assertEqual(len(ch0["bounds"]), 5)  # 4 padding slots excluded!
        for got, exp in zip(ch0["bounds"], expected_pairs):
            self.assertAlmostEqual(got[0], exp[0], places=12)
            self.assertAlmostEqual(got[1], exp[1], places=12)
        # Shifted transform must NOT alter TRAIN bounds
        km.transform(df_shifted, str(self.root / "km_shifted"))
        self.assertEqual(km.intensity_bounds_, ib)

        # 2. Mono kmedoids (RBFMethod=True, sigma > 0)
        kmed = Clusters(problem="unsupervised", algorithm="kmedoids", n_clusters=4, metric="manhattan", RBFMethod=True, random_seed=1)
        kmed.fit(df_u)
        X_sc = kmed.scale.transform(df_u.to_numpy())
        d_mat = cdist(X_sc, kmed.model, metric=kmed.metric)
        rbf_scores = Clusters._rbf_transform(d_mat, kmed.sigma)
        orden_m = [int(v) for v in kmed.ordenClusters]
        exp_m = tuple((float(rbf_scores[:, e].min()), float(rbf_scores[:, e].max())) for e in orden_m)
        ib_m = kmed.intensity_bounds_
        for got, exp in zip(ib_m["channels"][0]["bounds"], exp_m):
            self.assertAlmostEqual(got[0], exp[0], places=12)
            self.assertAlmostEqual(got[1], exp[1], places=12)

        # 3. Mono gaussianMix, aggloKNN (incl non-consecutive classes_ check), factor, kde (degenerate lo == hi)
        gmm = Clusters(problem="unsupervised", algorithm="gaussianMix", n_clusters=4, random_seed=1)
        gmm.fit(df_u)
        probs = gmm.model.predict_proba(gmm.scale.transform(df_u.to_numpy()))
        for s in range(4):
            got = gmm.intensity_bounds_["channels"][0]["bounds"][s]
            self.assertAlmostEqual(got[0], float(probs[:, s].min()), places=12)
            self.assertAlmostEqual(got[1], float(probs[:, s].max()), places=12)

        agg = Clusters(problem="unsupervised", algorithm="aggloKNN", n_clusters=4, metric="euclidean")
        agg.fit(df_u)
        # Simulate non-consecutive classes_ [0, 2, 5, 9] matching scaler columns 0..3
        agg.model.classes_ = np.array([0, 2, 5, 9], dtype=np.int64)
        ib_agg = agg.intensity_bounds_
        self.assertEqual(ib_agg["channels"][0]["ordering"], "natural_classes_")
        self.assertEqual(ib_agg["channels"][0]["entity_ids"], (0, 2, 5, 9))
        probs_agg = agg.model.predict_proba(normalize(agg.scale.transform(df_u.to_numpy()), norm="l2"))
        for s in range(4):
            got = ib_agg["channels"][0]["bounds"][s]
            self.assertAlmostEqual(got[0], float(probs_agg[:, s].min()), places=12)
            self.assertAlmostEqual(got[1], float(probs_agg[:, s].max()), places=12)

        fac = Clusters(problem="unsupervised", algorithm="factor", n_clusters=3, random_seed=1)
        fac.fit(df_u)
        f_scores = fac.model.transform(fac.scale.transform(df_u.to_numpy()))
        for s in range(3):
            got = fac.intensity_bounds_["channels"][0]["bounds"][s]
            self.assertAlmostEqual(got[0], float(f_scores[:, s].min()), places=12)
            self.assertAlmostEqual(got[1], float(f_scores[:, s].max()), places=12)

        # Degenerate zero-span finite lo == hi on KDE feature 0
        df_degen = _make_degen_clusters_df(16, 4, seed=221)
        kde = Clusters(problem="unsupervised", algorithm="kde", metric="euclidean")
        kde.fit(df_degen)
        ib_kde = kde.intensity_bounds_
        lo0, hi0 = ib_kde["channels"][0]["bounds"][0]
        self.assertTrue(math.isfinite(lo0) and math.isfinite(hi0))
        self.assertAlmostEqual(lo0, hi0, places=12)

        # 4. Prescribed zero-width RBF (sigma == 0) on all-identical TRAIN data -> None & not_applicable
        df_const = _make_const_clusters_df(16, 4)
        km_zero = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, RBFMethod=True, random_seed=1)
        km_zero.fit(df_const)
        self.assertEqual(km_zero.sigma, 0.0)
        self.assertIsNone(km_zero.intensity_bounds_)
        sk0 = km_zero.fitted_state_
        self.assertIsNone(sk0["intensity_bounds"])
        self.assertEqual(sk0["intensity_bounds_status"], "not_applicable")
        self.assertEqual(sk0["rbf_bandwidths"], (0.0,))

        # 5. Coherent TRAIN partial fixture: mixMethod=["kmeans", "gaussianMix"], RBFMethod=True on df_const
        # Channel 0 (kmeans RBF) naturally gets sigma == 0 -> not_applicable;
        # Channel 1 (gaussianMix) naturally gets genuine TRAIN posteriors -> available;
        # Channel 2 (empty) excluded -> overall status == "partial" (no post-fit sigma tampering!).
        mix_partial = Clusters(
            problem="unsupervised",
            algorithm="mixMethod",
            ensamMethod=["kmeans", "gaussianMix"],
            n_clusters=4,
            RBFMethod=True,
            random_seed=1,
        )
        mix_partial.fit(df_const)
        sp = mix_partial.fitted_state_
        self.assertEqual(sp["intensity_bounds_status"], "partial")
        self.assertEqual(sp["rbf_bandwidths"], (0.0, None))
        chs = mix_partial.intensity_bounds_["channels"]
        self.assertEqual(len(chs), 2)
        self.assertEqual(chs[0]["bounds_status"], "not_applicable")
        self.assertEqual(chs[0]["bounds_unavailable_reason"], "prescribed_zero_width_rbf")
        self.assertIsNone(chs[0]["bounds"])
        self.assertEqual(chs[1]["bounds_status"], "available")
        self.assertIsNone(chs[1]["bounds_unavailable_reason"])
        self.assertEqual(len(chs[1]["bounds"]), 4)

        # 6. Missing data_min_/data_max_ on one channel vs corrupt scaler
        mix_ok = Clusters(
            problem="unsupervised",
            algorithm="mixMethod",
            ensamMethod=["kmeans", "gaussianMix"],
            n_clusters=4,
            RBFMethod=False,
            random_seed=1,
        )
        mix_ok.fit(df_u)
        mix_miss = copy.deepcopy(mix_ok)
        delattr(mix_miss.minmaxList[0], "data_min_")
        delattr(mix_miss.minmaxList[0], "data_max_")
        smiss = mix_miss.fitted_state_
        self.assertEqual(smiss["intensity_bounds_status"], "partial")
        self.assertEqual(smiss["intensity_bounds"]["channels"][0]["bounds_status"], "unavailable")
        self.assertEqual(smiss["intensity_bounds"]["channels"][0]["bounds_unavailable_reason"], "scaler_bounds_unavailable")
        self.assertEqual(smiss["intensity_bounds"]["channels"][1]["bounds_status"], "available")

        # Corrupt scaler (inverted lo > hi, NaN, bad feature_range) ALWAYS raises RuntimeError
        for mutate_fn in (
            lambda s: setattr(s, "data_min_", s.data_max_ + 1.0),
            lambda s: setattr(s, "data_max_", np.full_like(s.data_max_, np.nan)),
            lambda s: setattr(s, "feature_range", (0, 1)),
        ):
            bad = copy.deepcopy(km)
            mutate_fn(bad.minmax)
            with self.assertRaises(RuntimeError):
                _ = bad.intensity_bounds_
            with self.assertRaises(RuntimeError):
                _ = bad.fitted_state_

    def test_s3_bounds_clusters_corruption_vs_legacy_absence_and_nonbool_rbf(self):
        """P1-S-03: Strict separation of legacy absence (unavailable) vs present corruption (RuntimeError)."""
        df_u = _make_unsup_df(18, 5, seed=225)
        km = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=5, RBFMethod=False, random_seed=1)
        km.fit(df_u)
        km_rbf = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=5, RBFMethod=True, random_seed=1)
        km_rbf.fit(df_u)
        mix_rbf = Clusters(
            problem="unsupervised",
            algorithm="mixMethod",
            ensamMethod=["kmeans", "gaussianMix"],
            n_clusters=4,
            RBFMethod=True,
            random_seed=1,
        )
        mix_rbf.fit(df_u)

        # 1. Both data_min_ and data_max_ genuinely ABSENT (legacy) -> unavailable (no error)
        km_leg = copy.deepcopy(km)
        delattr(km_leg.minmax, "data_min_")
        delattr(km_leg.minmax, "data_max_")
        self.assertIsNone(km_leg.intensity_bounds_)
        self.assertEqual(km_leg.fitted_state_["intensity_bounds_status"], "unavailable")

        # 2. Both present as None OR one half missing OR bool/mixed-bool/object/shape/inf corruption -> RuntimeError on BOTH
        scaler_corrupt_cases = (
            ("both_none", lambda s: (setattr(s, "data_min_", None), setattr(s, "data_max_", None))),
            ("missing_max_only", lambda s: delattr(s, "data_max_")),
            ("missing_min_only", lambda s: delattr(s, "data_min_")),
            ("mixed_bool_list_min", lambda s: setattr(s, "data_min_", [True, 0.0, 0.0, 0.0, 0.0])),
            ("mixed_bool_list_max", lambda s: setattr(s, "data_max_", [10.0, False, 10.0, 10.0, 10.0])),
            ("bool_ndarray", lambda s: setattr(s, "data_min_", np.array([False] * 5, dtype=bool))),
            ("object_ndarray", lambda s: setattr(s, "data_min_", np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=object))),
            ("2d_ndarray", lambda s: setattr(s, "data_min_", np.zeros((1, 5), dtype=np.float64))),
            ("wrong_len", lambda s: setattr(s, "data_min_", np.zeros(4, dtype=np.float64))),
            ("inf_value", lambda s: setattr(s, "data_max_", np.full(5, np.inf, dtype=np.float64))),
            ("str_in_list", lambda s: setattr(s, "data_min_", ["0.0", 0.0, 0.0, 0.0, 0.0])),
            ("huge_int_min", lambda s: setattr(s, "data_min_", [10**400, 0.0, 0.0, 0.0, 0.0])),
            ("huge_int_max", lambda s: setattr(s, "data_max_", [10**400, 10.0, 10.0, 10.0, 10.0])),
            ("huge_int_feature_range", lambda s: setattr(s, "feature_range", (0, 10**400))),
        )
        for name, mutate_fn in scaler_corrupt_cases:
            with self.subTest(scaler_corrupt=name):
                bad = copy.deepcopy(km)
                mutate_fn(bad.minmax)
                with self.assertRaises(RuntimeError):
                    _ = bad.intensity_bounds_
                with self.assertRaises(RuntimeError):
                    _ = bad.fitted_state_

        # 3. Strict n_features_in_ rejection on NEW bounds/fitted_state_ paths (bool/float) without altering COORD
        for attr_owner, bad_n in (
            ("minmax", True),
            ("minmax", 5.0),
            ("minmax", 5.5),
            ("scale", True),
            ("scale", 5.0),
            ("scale", 5.5),
        ):
            with self.subTest(bad_n_features_in=(attr_owner, bad_n)):
                bad = copy.deepcopy(km)
                target_obj = bad.minmax if attr_owner == "minmax" else bad.scale
                target_obj.n_features_in_ = bad_n
                with self.assertRaises(RuntimeError):
                    _ = bad.intensity_bounds_
                with self.assertRaises(RuntimeError):
                    _ = bad.fitted_state_
                # Direct COORD path untouched for scale.n_features_in_ (only checks hasattr)
                if attr_owner == "scale":
                    _ = bad.entity_coordinates_

        # 4. Mono RBF: absent instance sigma -> unavailable (no class fallback); present invalid (incl None) -> RuntimeError
        mono_nosigma = copy.deepcopy(km_rbf)
        mono_nosigma.__dict__.pop("sigma", None)
        self.assertIsNone(mono_nosigma.intensity_bounds_)
        self.assertEqual(mono_nosigma.fitted_state_["intensity_bounds_status"], "unavailable")
        self.assertEqual(mono_nosigma.fitted_state_["rbf_bandwidths"], (None,))

        for name, bad_sigma in (
            ("none_present", None),
            ("bool_true", True),
            ("bool_false", False),
            ("negative", -0.25),
            ("nan", float("nan")),
            ("inf", float("inf")),
            ("string", "0.5"),
            ("0d_array", np.array(0.5)),
            ("huge_int_overflow", 10**400),
        ):
            with self.subTest(mono_bad_sigma=name):
                bad = copy.deepcopy(km_rbf)
                bad.__dict__["sigma"] = bad_sigma
                with self.assertRaises(RuntimeError):
                    _ = bad.intensity_bounds_
                with self.assertRaises(RuntimeError):
                    _ = bad.fitted_state_

        # 5. mixMethod RBF: absent instance sigmaArray -> unavailable (no class fallback [0,0,0]!);
        #    present invalid (incl None, 0D np.array(0.0) -> RuntimeError NOT TypeError, 2D, truncated, bool, neg, nan) -> RuntimeError
        mix_noarr = copy.deepcopy(mix_rbf)
        mix_noarr.__dict__.pop("sigmaArray", None)
        sm_noarr = mix_noarr.fitted_state_
        self.assertEqual(sm_noarr["intensity_bounds_status"], "partial")
        self.assertEqual(sm_noarr["intensity_bounds"]["channels"][0]["bounds_status"], "unavailable")
        self.assertEqual(sm_noarr["intensity_bounds"]["channels"][0]["bounds_unavailable_reason"], "legacy_rbf_sigma_unverified")
        self.assertEqual(sm_noarr["rbf_bandwidths"], (None, None))

        for name, bad_arr in (
            ("none_present", None),
            ("elem_none", [None, 0.0, 0.0]),
            ("0d_ndarray", np.array(0.0)),
            ("2d_ndarray", np.array([[0.5, 0.0, 0.0]])),
            ("truncated_list", [0.5]),
            ("bool_elem_list", [True, 0.0, 0.0]),
            ("bool_ndarray", np.array([True, False, False], dtype=bool)),
            ("object_ndarray", np.array([0.5, 0.0, 0.0], dtype=object)),
            ("negative_elem", [-0.1, 0.0, 0.0]),
            ("nan_elem", [np.nan, 0.0, 0.0]),
            ("scalar_float", 0.5),
            ("huge_int_overflow", [10**400, 0.0, 0.0]),
        ):
            with self.subTest(mix_bad_sigmaArray=name):
                bad = copy.deepcopy(mix_rbf)
                bad.__dict__["sigmaArray"] = bad_arr
                with self.assertRaises(RuntimeError):
                    _ = bad.intensity_bounds_
                with self.assertRaises(RuntimeError):
                    _ = bad.fitted_state_

        # 6. Legacy non-bool RBFMethod historically accepted in __init__: conservative unverified classification
        for legacy_rbf in (1, 0, "yes"):
            with self.subTest(legacy_nonbool_rbf=legacy_rbf):
                clu_leg = Clusters(
                    problem="unsupervised",
                    algorithm="kmeans",
                    n_clusters=4,
                    RBFMethod=legacy_rbf,
                    random_seed=1,
                )
                clu_leg.fit(df_u)
                self.assertIsNone(clu_leg.intensity_bounds_)
                s_leg = clu_leg.fitted_state_
                self.assertEqual(s_leg["layout_status"], "unavailable")
                self.assertIsNone(s_leg["intensity_bounds"])
                self.assertEqual(s_leg["intensity_bounds_status"], "unavailable")
                self.assertIsNone(s_leg["rbf_bandwidths"])
                # Direct COORD still functions untouched
                _ = clu_leg.entity_coordinates_


class TestS4IsolationPurityAndTypedLabels(unittest.TestCase):
    """S4: Defensive isolation (copy_label cross-field), no forbidden objects, zero side effects."""

    def test_s4_iso_01_deep_mutation_and_copy_label_isolation_all_twelve(self):
        df_typed = _make_typed_labels_df(14, seed=310)
        df_mut = _make_mut_labels_df(14, seed=311)
        df_cls_mut = df_mut.copy()
        df_cls_mut["target"] = np.array([0, 1] * 7, dtype=int)

        from sklearn.base import BaseEstimator

        forbidden = (BaseEstimator, LogScaler)

        for cls in ALL_TWELVE_ENCODERS:
            problem = "classification" if cls is SuperTML else "unsupervised"
            df_in = df_cls_mut if problem == "classification" else df_mut
            with self.subTest(encoder=cls.__name__):
                if cls is Clusters:
                    # Test KDE for mutable feature labels
                    m = Clusters(problem="unsupervised", algorithm="kde", metric="euclidean")
                    m.fit(df_mut)
                elif cls is REFINED:
                    m = _make_fitted_refined_synth(
                        problem=problem,
                        transformer=None,
                        columns=tuple(df_mut.columns),
                    )
                else:
                    m = _build_default_instance(cls, problem=problem)
                    m.transformer = None
                    m.fit(df_in)

                snap1 = m.fitted_state_
                # Zero live estimators/scalers/raw TRAIN references anywhere in snapshot
                self.assertEqual(_collect_forbidden_objects(snap1, forbidden), [])

                # Cross-field _MutLabel isolation: mutating label in feature_names MUST NOT mutate table!
                if snap1["feature_names"] is not None:
                    snap1["feature_names"][0].payload.append(999)
                    for tbl_key in ("coordinates", "entity_coordinates", "feature_regions", "feature_relevance"):
                        if tbl_key in snap1 and snap1[tbl_key] is not None:
                            self.assertNotIn(999, snap1[tbl_key]["feature"].iloc[0].payload)

                # Mutate every returned container in snap1
                snap1["method"] = "MUTATED"
                for tbl_key in ("coordinates", "entity_coordinates", "feature_regions", "feature_relevance"):
                    if tbl_key in snap1 and snap1[tbl_key] is not None:
                        snap1[tbl_key]["injected_col"] = -1
                if snap1["spatial_metadata"] is not None:
                    snap1["spatial_metadata"]["logical_shape"] = (999, 999)
                if snap1.get("layout_statistics") is not None:
                    snap1["layout_statistics"]["n_features"] = -1
                if snap1.get("feature_importances") is not None:
                    snap1["feature_importances"][:] = -999.0
                if isinstance(snap1["intensity_bounds"], dict):
                    snap1["intensity_bounds"]["channels"][0]["bounds"] = None
                    snap1["intensity_bounds"]["domain"] = "corrupted"

                # Second read is completely unaffected
                snap2 = m.fitted_state_
                self.assertEqual(snap2["method"], cls.__name__)
                if snap2["feature_names"] is not None:
                    self.assertNotIn(999, snap2["feature_names"][0].payload)
                for tbl_key in ("coordinates", "entity_coordinates", "feature_regions", "feature_relevance"):
                    if tbl_key in snap2 and snap2[tbl_key] is not None:
                        self.assertNotIn("injected_col", snap2[tbl_key].columns)
                if snap2["spatial_metadata"] is not None:
                    self.assertNotEqual(snap2["spatial_metadata"]["logical_shape"], (999, 999))
                if snap2.get("feature_importances") is not None:
                    self.assertTrue(np.all(snap2["feature_importances"] >= 0.0))
                if isinstance(snap2["intensity_bounds"], dict):
                    self.assertEqual(snap2["intensity_bounds"]["domain"], "pre_scale_entity_score")
                    self.assertIsNotNone(snap2["intensity_bounds"]["channels"][0]["bounds"])

        # Typed mixed distinct labels (no True/1.0 collision) on MappingMethod & Family B
        for cls in (TINTO, BarGraph, BIE):
            m = _build_default_instance(cls, problem="unsupervised")
            m.transformer = None
            m.fit(df_typed)
            self.assertEqual(m.fitted_state_["feature_names"], tuple(df_typed.columns))

    def test_s4_pure_01_zero_dict_writes_zero_io_zero_rng_advance(self):
        df_u = _make_unsup_df(16, 4, seed=320)
        df_cls = _make_cls_df(16, 4, seed=321)

        for cls in ALL_TWELVE_ENCODERS:
            problem = "classification" if cls is SuperTML else "unsupervised"
            df_in = df_cls if problem == "classification" else df_u
            with self.subTest(encoder=cls.__name__):
                m = _fit_or_synth(cls, problem=problem, df=df_in)
                before_dict = dict(m.__dict__)
                np_rng_before = np.random.get_state()
                py_rng_before = random.getstate()

                with (
                    patch.object(cls, "_fitAlg", side_effect=AssertionError("no fitAlg")),
                    patch.object(cls, "_transformAlg", side_effect=AssertionError("no transformAlg")),
                    patch.object(builtins, "open", side_effect=AssertionError("no disk I/O")),
                ):
                    _ = m.fitted_state_
                    _ = m.intensity_bounds_
                    _ = m.fitted_state_

                self.assertEqual(set(m.__dict__.keys()), set(before_dict.keys()))
                for k, v in before_dict.items():
                    self.assertIs(m.__dict__[k], v, msg=f"__dict__[{k!r}] rebound on read")

                np_rng_after = np.random.get_state()
                self.assertEqual(np_rng_before[0], np_rng_after[0])
                np.testing.assert_array_equal(np_rng_before[1], np_rng_after[1])
                self.assertEqual(np_rng_before[2:], np_rng_after[2:])
                self.assertEqual(py_rng_before, random.getstate())


class TestS5IgtdSinglePayloadOptimization(unittest.TestCase):
    """S5: IGTD.fitted_state_ calls _build_coordinates_payload 1x when available, 0x when vetoed."""

    def test_s5_igtd_opt_01_call_count_and_error_parity(self):
        df_u = _make_unsup_df(16, 4, seed=410)
        igtd = IGTD(
            problem="unsupervised",
            scale=[2, 3],
            fea_dist_method="Euclidean",
            max_step=6,
            val_step=3,
            random_seed=1,
        )
        igtd.fit(df_u)

        with patch.object(
            MappingMethod,
            "_build_coordinates_payload",
            autospec=True,
            wraps=MappingMethod._build_coordinates_payload,
        ) as spy_build:
            snap = igtd.fitted_state_
            self.assertEqual(spy_build.call_count, 1)
            self.assertEqual(snap["layout_status"], "available")

        # Short-circuit 0 builds when _coord_layout_available is False while keeping bounds & objective
        igtd_veto = copy.deepcopy(igtd)
        igtd_veto._coord_layout_available = False
        with patch.object(
            MappingMethod,
            "_build_coordinates_payload",
            autospec=True,
            wraps=MappingMethod._build_coordinates_payload,
        ) as spy_build:
            snap_v = igtd_veto.fitted_state_
            self.assertEqual(spy_build.call_count, 0)
            self.assertEqual(snap_v["layout_status"], "unavailable")
            self.assertEqual(snap_v["layout_unavailable_reason"], "coord_layout_unavailable")
            self.assertEqual(snap_v["intensity_bounds"], igtd.intensity_bounds_)
            self.assertEqual(snap_v["objective_value"], igtd.fitted_state_["objective_value"])

        # Corrupt flag raises RuntimeError
        igtd_bad_flag = copy.deepcopy(igtd)
        igtd_bad_flag._coord_layout_available = "true"
        with self.assertRaises(RuntimeError):
            _ = igtd_bad_flag.fitted_state_

        # Corrupt zoom / index / coordinate still rejected strictly
        igtd_bad_zoom = copy.deepcopy(igtd)
        igtd_bad_zoom.zoom = 0
        with self.assertRaises((RuntimeError, ValueError)):
            _ = igtd_bad_zoom.fitted_state_

        igtd_bad_idx = copy.deepcopy(igtd)
        igtd_bad_idx.index = igtd_bad_idx.index.copy()
        igtd_bad_idx.index[igtd_bad_idx.min_id, 0] = igtd_bad_idx.index[igtd_bad_idx.min_id, 1]
        with self.assertRaises(RuntimeError):
            _ = igtd_bad_idx.fitted_state_


class TestS6PersistenceLegacyAndM1Compatibility(unittest.TestCase):
    """S6: Roundtrips, distinct prefitted receivers, legacy pickles, M1 locks & pre-mutation rejection."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="tintolib_s6_"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _write_pkl(self, name: str, payload: dict) -> str:
        p = self.root / name
        p.write_bytes(pickle.dumps(payload))
        return str(p)

    def test_s6_persist_01_roundtrip_fresh_and_distinct_prefitted_receivers(self):
        df_a = _make_unsup_df(16, 4, seed=510)
        df_b = _make_unsup_df(16, 4, seed=511, scale=6.0, shift=80.0, columns=("b0", "b1", "b2", "b3"))
        cls_a = _make_cls_df(16, 4, seed=512)
        cls_b = _make_cls_df(16, 4, seed=513).rename(columns={"f0": "q0", "f1": "q1", "f2": "q2", "f3": "q3"})
        # Distinct correlation order for BIE cross-receiver verification
        cls_b["q0"], cls_b["q3"] = cls_b["q3"].copy(), cls_b["q0"].copy()

        # 1. All 12 encoders: fresh + distinct prefitted B with full recursive equality & mutation isolation
        for cls in ALL_TWELVE_ENCODERS:
            problem = "classification" if cls is SuperTML else "unsupervised"
            d_a = cls_a if problem == "classification" else df_a
            d_b = cls_b if problem == "classification" else df_b
            with self.subTest(encoder=cls.__name__):
                donor = _fit_or_synth(cls, problem=problem, df=d_a)
                pkl_path = str(self.root / f"{cls.__name__}_donor.pkl")
                donor.saveHyperparameters(pkl_path)

                snap_donor = donor.fitted_state_
                bounds_donor = donor.intensity_bounds_

                fresh_rx = _build_default_instance(cls, problem=problem)
                prefit_rx = _fit_or_synth(cls, problem=problem, df=d_b)

                for rx_name, rx in (("fresh", fresh_rx), ("prefitted", prefit_rx)):
                    with patch.object(cls, "_fitAlg", side_effect=AssertionError("no refit on load")):
                        rx.loadHyperparameters(pkl_path)
                    _assert_snapshot_equal(self, rx.fitted_state_, snap_donor, msg=f"{cls.__name__}.{rx_name}.snap")
                    _assert_value_equal(self, rx.intensity_bounds_, bounds_donor, path=f"{cls.__name__}.{rx_name}.bounds")
                    _assert_snapshot_mutation_isolated(
                        self, rx, snap_donor, bounds_donor, msg=f"{cls.__name__}.{rx_name}"
                    )

        # 2. Cross-mode receivers: STML EF/VF, BIE/cBIE/unsup, Clusters mono/mix/alg, TINTO/DI/FT active, IGTD distinct
        def _fit_inst(inst, df_in):
            inst.fit(df_in)
            return inst

        cross_mode_specs = (
            (
                "SuperTML_EF_into_VF",
                SuperTML,
                _fit_inst(SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=1), df_a),
                (
                    ("fresh_vf", SuperTML(problem="classification", pixels=64, feature_importance=True, random_seed=2)),
                    ("prefit_vf", _fit_inst(SuperTML(problem="classification", pixels=64, feature_importance=True, random_seed=2), cls_b)),
                ),
            ),
            (
                "SuperTML_VF_into_EF",
                SuperTML,
                _fit_inst(SuperTML(problem="classification", pixels=64, feature_importance=True, random_seed=1), cls_a),
                (
                    ("fresh_ef", SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=2)),
                    ("prefit_ef", _fit_inst(SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=2), df_b)),
                ),
            ),
            (
                "BIE_cBIE_into_classic_and_distinct_cBIE",
                BIE,
                _fit_inst(BIE(problem="classification", precision=32, correlated=True), cls_a),
                (
                    ("fresh_classic", BIE(problem="classification", precision=64, correlated=False)),
                    ("prefit_classic", _fit_inst(BIE(problem="classification", precision=64, correlated=False), cls_b)),
                    ("prefit_other_cbie", _fit_inst(BIE(problem="classification", precision=32, correlated=True), cls_b)),
                ),
            ),
            (
                "BIE_classic_into_cBIE",
                BIE,
                _fit_inst(BIE(problem="classification", precision=32, correlated=False), cls_a),
                (
                    ("fresh_cbie", BIE(problem="classification", precision=32, correlated=True)),
                    ("prefit_cbie", _fit_inst(BIE(problem="classification", precision=32, correlated=True), cls_b)),
                ),
            ),
            (
                "BIE_unsup_corrTrue_into_cBIE",
                BIE,
                _fit_inst(BIE(problem="unsupervised", precision=32, correlated=True), df_a),
                (
                    ("prefit_cbie", _fit_inst(BIE(problem="classification", precision=32, correlated=True), cls_b)),
                ),
            ),
            (
                "Clusters_mono_rbf_into_gmm_mix_kde",
                Clusters,
                _fit_inst(Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, RBFMethod=True, random_seed=1), df_a),
                (
                    ("prefit_gmm", _fit_inst(Clusters(problem="unsupervised", algorithm="gaussianMix", n_clusters=4, random_seed=2), df_b)),
                    ("prefit_mix", _fit_inst(Clusters(problem="unsupervised", algorithm="mixMethod", ensamMethod=["kmeans", "gaussianMix"], n_clusters=4, RBFMethod=False, random_seed=2), df_b)),
                    ("prefit_kde", _fit_inst(Clusters(problem="unsupervised", algorithm="kde", metric="euclidean"), df_b)),
                ),
            ),
            (
                "Clusters_mix_into_mono_and_kde",
                Clusters,
                _fit_inst(Clusters(problem="unsupervised", algorithm="mixMethod", ensamMethod=["kmeans", "kmedoids"], n_clusters=4, metric="euclidean", RBFMethod=True, random_seed=1), df_a),
                (
                    ("prefit_mono_km", _fit_inst(Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, RBFMethod=False, random_seed=2), df_b)),
                    ("prefit_kde", _fit_inst(Clusters(problem="unsupervised", algorithm="kde", metric="euclidean"), df_b)),
                ),
            ),
            (
                "Clusters_gmm_into_mono_rbf",
                Clusters,
                _fit_inst(Clusters(problem="unsupervised", algorithm="gaussianMix", n_clusters=4, random_seed=1), df_a),
                (
                    ("prefit_mono_rbf", _fit_inst(Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, RBFMethod=True, random_seed=2), df_b)),
                ),
            ),
            (
                "TINTO_lsa_into_legacy_and_distinct_lsa",
                TINTO,
                _fit_inst(TINTO(problem="unsupervised", pixels=4, blur=False, submatrix=True, relocate="lsa", random_seed=1), df_a),
                (
                    ("prefit_none", _fit_inst(TINTO(problem="unsupervised", pixels=4, blur=False, relocate=None, random_seed=2), df_b)),
                    ("prefit_lsa_b", _fit_inst(TINTO(problem="unsupervised", pixels=4, blur=False, submatrix=True, relocate="lsa", random_seed=2), df_b)),
                ),
            ),
            (
                "DeepInsight_rev_into_avg",
                DeepInsight,
                _fit_inst(DeepInsight(image_dim=4, problem="unsupervised", group_method="rev", random_seed=1, relocate=None), df_a),
                (
                    ("prefit_avg", _fit_inst(DeepInsight(image_dim=4, problem="unsupervised", group_method="avg", random_seed=2, relocate=None), df_b)),
                    ("prefit_lsa_b", _fit_inst(DeepInsight(image_dim=4, problem="unsupervised", relocate="lsa", random_seed=2), df_b)),
                ),
            ),
            (
                "Fotomics_lsa_into_avg",
                Fotomics,
                _fit_inst(Fotomics(image_dim=4, problem="unsupervised", outliers=False, relocate="lsa", random_seed=1), df_a),
                (
                    ("prefit_avg", _fit_inst(Fotomics(image_dim=4, problem="unsupervised", outliers=False, group_method="avg", random_seed=2, relocate=None), df_b)),
                ),
            ),
            (
                "IGTD_distinct_scale_and_bounds",
                IGTD,
                _fit_inst(IGTD(problem="unsupervised", transformer=None, scale=[2, 2], fea_dist_method="Euclidean", max_step=6, val_step=3, random_seed=1), df_a),
                (
                    ("prefit_other_bounds", _fit_inst(IGTD(problem="unsupervised", transformer=None, scale=[2, 3], fea_dist_method="Euclidean", max_step=6, val_step=3, random_seed=2), df_b)),
                ),
            ),
        )
        for case_name, cls, donor, receivers in cross_mode_specs:
            pkl_path = str(self.root / f"xmode_{case_name}.pkl")
            donor.saveHyperparameters(pkl_path)
            snap_donor = donor.fitted_state_
            bounds_donor = donor.intensity_bounds_
            for rx_name, rx in receivers:
                with self.subTest(cross_mode=f"{case_name}:{rx_name}"):
                    with patch.object(cls, "_fitAlg", side_effect=AssertionError("no refit on load")):
                        rx.loadHyperparameters(pkl_path)
                    _assert_snapshot_equal(self, rx.fitted_state_, snap_donor, msg=f"{case_name}.{rx_name}.snap")
                    _assert_value_equal(self, rx.intensity_bounds_, bounds_donor, path=f"{case_name}.{rx_name}.bounds")
                    _assert_snapshot_mutation_isolated(
                        self, rx, snap_donor, bounds_donor, msg=f"{case_name}.{rx_name}"
                    )

    def test_s6_m1_historical_compatibility_locks_and_resave(self):
        df_u = _make_unsup_df(16, 4, seed=520)
        df_b = _make_unsup_df(16, 4, seed=521, scale=4.0, shift=50.0, columns=("b0", "b1", "b2", "b3"))

        # 1. Malformed persisted _coord_layout_available="true" accepts load + persistent veto even after resave;
        #    direct in-memory corruption raises RuntimeError on fitted_state_.
        t_a = TINTO(problem="unsupervised", pixels=4, blur=False, random_seed=1, relocate=None)
        t_a.fit(df_u)
        p_t = str(self.root / "tinto_a.pkl")
        t_a.saveHyperparameters(p_t)
        raw_t = pickle.loads(Path(p_t).read_bytes())

        raw_mal_flag = dict(raw_t, _coord_layout_available="true")
        p_mal = self._write_pkl("tinto_mal_flag.pkl", raw_mal_flag)
        rx_t = TINTO(problem="unsupervised", pixels=4, blur=False, relocate=None)
        rx_t.loadHyperparameters(p_mal)
        self.assertFalse(rx_t._coord_layout_available)
        self.assertEqual(rx_t.fitted_state_["layout_status"], "unavailable")
        with self.assertRaises(RuntimeError):
            _ = rx_t.coordinates_
        # Resave preserves persistent veto
        p_resave = str(self.root / "tinto_mal_resave.pkl")
        rx_t.saveHyperparameters(p_resave)
        rx_t2 = TINTO(problem="unsupervised", pixels=4, blur=False, relocate=None)
        rx_t2.loadHyperparameters(p_resave)
        self.assertEqual(rx_t2.fitted_state_["layout_status"], "unavailable")
        # Direct in-memory corrupted flag raises RuntimeError
        rx_t2._coord_layout_available = "true"
        with self.assertRaises(RuntimeError):
            _ = rx_t2.fitted_state_

        # 2. Clusters fractional medoid & missing n_samples_seen_ + huge medoid load cleanly and reject on inspection
        km = Clusters(problem="unsupervised", algorithm="kmedoids", n_clusters=3, random_seed=1)
        km.fit(df_u)
        p_km = str(self.root / "kmed.pkl")
        km.saveHyperparameters(p_km)
        raw_km = pickle.loads(Path(p_km).read_bytes())

        raw_frac = dict(raw_km, _coord_medoid_indices=[0, 1.9, 2])
        rx_km = Clusters(problem="unsupervised", algorithm="kmedoids", n_clusters=3)
        rx_km.loadHyperparameters(self._write_pkl("kmed_frac.pkl", raw_frac))
        with self.assertRaises(RuntimeError):
            _ = rx_km.entity_coordinates_
        with self.assertRaises(RuntimeError):
            _ = rx_km.fitted_state_

        raw_noseen = copy.deepcopy(raw_km)
        delattr(raw_noseen["scale"], "n_samples_seen_")
        raw_noseen["_coord_medoid_indices"] = [0, 1, 999999]
        rx_km2 = Clusters(problem="unsupervised", algorithm="kmedoids", n_clusters=3)
        rx_km2.loadHyperparameters(self._write_pkl("kmed_noseen.pkl", raw_noseen))
        with self.assertRaises(RuntimeError):
            _ = rx_km2.entity_coordinates_
        with self.assertRaises(RuntimeError):
            _ = rx_km2.fitted_state_

        # 3. ParamImageMethod: late overlay failure STILL invalidates relevance provenance,
        #    while pre-mutation S/_fitted error does NOT invalidate receiver provenance!
        di = DeepInsight(image_dim=4, problem="unsupervised", group_method="rev", random_seed=1, relocate=None)
        di.fit(df_u)
        p_di = str(self.root / "di_valid.pkl")
        di.saveHyperparameters(p_di)
        raw_di = pickle.loads(Path(p_di).read_bytes())

        # Pre-mutation invalid _fit_transformer_type leaves receiver provenance intact!
        di_guard = copy.deepcopy(di)
        bad_s = dict(raw_di, _fit_transformer_type=12345)
        with self.assertRaises(ValueError):
            di_guard.loadHyperparameters(self._write_pkl("di_bad_s.pkl", bad_s))
        self.assertIsNotNone(di_guard.feature_relevance_)
        self.assertEqual(di_guard.fitted_state_["feature_relevance_status"], "available")

        # Late overlay monkeypatch failure STILL invalidates _coord02_relevance_provenance (test_coord_api_02 lock)
        di_late = copy.deepcopy(di)
        with patch.object(coord_utils, "check_persisted_coord_flag", side_effect=RuntimeError("late overlay crash")):
            with self.assertRaisesRegex(RuntimeError, "late overlay crash"):
                di_late.loadHyperparameters(p_di)
        self.assertIsNone(di_late.feature_relevance_)
        self.assertEqual(di_late.fitted_state_["feature_relevance_status"], "unavailable")

        # 4. png_clip unfitted receiver fallback preserved + legacy missing transformer -> None (even after resave!)
        t_unfit = TINTO(problem="unsupervised", pixels=4, blur=False, png_clip=None, relocate=None)
        p_unfit = str(self.root / "tinto_unfit.pkl")
        t_unfit.saveHyperparameters(p_unfit)
        raw_unfit = pickle.loads(Path(p_unfit).read_bytes())
        raw_unfit.pop("transformer", None)
        raw_unfit.pop("_fit_transformer_type", None)
        raw_unfit["png_clip"] = True
        p_no_tr_unfit = self._write_pkl("tinto_unfit_notr.pkl", raw_unfit)
        rx_ok = TINTO(problem="unsupervised", pixels=4, blur=False, relocate=None)
        own_tr = rx_ok.transformer
        rx_ok.loadHyperparameters(p_no_tr_unfit)
        self.assertIs(rx_ok.transformer, own_tr)
        self.assertEqual(rx_ok.png_clip, "auto")
        rx_rej = TINTO(problem="unsupervised", pixels=4, blur=False, transformer=StandardScaler(), relocate=None)
        with self.assertRaises(ValueError):
            rx_rej.loadHyperparameters(p_no_tr_unfit)

        # Fitted legacy pickle without transformer loaded onto prefitted B -> transformer_type=None,
        # and stays None after resave (no revival of B's StandardScaler!)
        t_b = TINTO(problem="unsupervised", pixels=4, blur=False, transformer=StandardScaler(), random_seed=2, relocate=None)
        t_b.fit(df_b)
        raw_leg_notr = dict(raw_t)
        raw_leg_notr.pop("transformer", None)
        raw_leg_notr.pop("_fit_transformer_type", None)
        t_b.loadHyperparameters(self._write_pkl("tinto_fit_notr.pkl", raw_leg_notr))
        self.assertIsNone(t_b.fitted_state_["transformer_type"])
        p_resave_notr = str(self.root / "tinto_fit_notr_resave.pkl")
        t_b.saveHyperparameters(p_resave_notr)
        t_c = TINTO(problem="unsupervised", pixels=4, blur=False, relocate=None)
        t_c.loadHyperparameters(p_resave_notr)
        self.assertIsNone(t_c.fitted_state_["transformer_type"])

        # 5. Active TINTO & IGTD with bounds still reject missing required fields pre-mutation
        t_act = TINTO(problem="unsupervised", pixels=4, blur=False, submatrix=True, relocate="lsa", random_seed=1)
        t_act.fit(df_u)
        p_tact = str(self.root / "tinto_act.pkl")
        t_act.saveHyperparameters(p_tact)
        raw_tact = pickle.loads(Path(p_tact).read_bytes())
        raw_tact_nofit = dict(raw_tact)
        raw_tact_nofit.pop("_fitted", None)
        t_act_rx = copy.deepcopy(t_act)
        with self.assertRaises(ValueError):
            t_act_rx.loadHyperparameters(self._write_pkl("tinto_act_nofit.pkl", raw_tact_nofit))
        self.assertTrue(t_act_rx._fitted)

    def test_s6_legacy_01_missing_fitted_and_mode_specific_legacy_loads(self):
        df_u = _make_unsup_df(16, 4, seed=530)
        df_cls = _make_cls_df(16, 4, seed=531)

        # 1. Missing _fitted in pickle (preserving learned metadata) -> _fitted=False on TRUE fresh AND distinct prefitted receivers + resave
        df_u_b = _make_unsup_df(16, 4, seed=528, scale=4.0, shift=40.0, columns=("nb0", "nb1", "nb2", "nb3"))
        df_cls_b = _make_cls_df(16, 4, seed=529).rename(columns={"f0": "nb0", "f1": "nb1", "f2": "nb2", "f3": "nb3"})
        for cls in (TINTO, BarGraph, DistanceMatrix, Combination, BIE, SuperTML, FeatureWrap, Clusters):
            problem = "classification" if cls is SuperTML else "unsupervised"
            df_in = df_cls if problem == "classification" else df_u
            df_other = df_cls_b if problem == "classification" else df_u_b
            with self.subTest(missing_fitted=cls.__name__):
                m = _fit_or_synth(cls, problem=problem, df=df_in)
                p = str(self.root / f"nf_{cls.__name__}.pkl")
                m.saveHyperparameters(p)
                raw = pickle.loads(Path(p).read_bytes())
                raw.pop("_fitted", None)
                p_nf = self._write_pkl(f"nf_stripped_{cls.__name__}.pkl", raw)
                rx_fresh = _build_default_instance(cls, problem=problem)
                rx_prefit = _fit_or_synth(cls, problem=problem, df=df_other)
                for rx_lbl, rx in (("true_fresh", rx_fresh), ("distinct_prefit", rx_prefit)):
                    rx.loadHyperparameters(p_nf)
                    self.assertIs(rx._fitted, False, msg=f"{cls.__name__}.{rx_lbl}")
                    with self.assertRaises(RuntimeError):
                        _ = rx.fitted_state_
                    with self.assertRaises(RuntimeError):
                        _ = rx.intensity_bounds_
                    p_rs = str(self.root / f"nf_resave_{cls.__name__}_{rx_lbl}.pkl")
                    rx.saveHyperparameters(p_rs)
                    rx_re = _fit_or_synth(cls, problem=problem, df=df_other)
                    rx_re.loadHyperparameters(p_rs)
                    self.assertIs(rx_re._fitted, False)
                    with self.assertRaises(RuntimeError):
                        _ = rx_re.fitted_state_
                    with self.assertRaises(RuntimeError):
                        _ = rx_re.intensity_bounds_

    def test_s6_lifecycle_failed_fit_transform_save_load_resave_and_refit(self):
        """P1-SC-01: Explicit _fitted=False from failed fit_transform after _fitAlg loads/resaves cleanly and refits."""
        df_u = _make_unsup_df(16, 4, seed=531)
        df_cls = _make_cls_df(16, 4, seed=532)
        df_u_b = _make_unsup_df(16, 4, seed=533, scale=3.0, shift=30.0, columns=("fb0", "fb1", "fb2", "fb3"))
        df_cls_b = _make_cls_df(16, 4, seed=534).rename(columns={"f0": "fb0", "f1": "fb1", "f2": "fb2", "f3": "fb3"})

        cases = (
            (
                "BIE_cBIE",
                BIE,
                lambda: BIE(problem="classification", precision=32, correlated=True),
                df_cls,
                lambda: BIE(problem="classification", precision=32, correlated=False),
                df_cls_b,
                "_fit_bie_mode",
            ),
            (
                "SuperTML_VF",
                SuperTML,
                lambda: SuperTML(problem="classification", pixels=64, feature_importance=True, random_seed=1),
                df_cls,
                lambda: SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=2),
                df_u_b,
                "_fit_variant",
            ),
            (
                "SuperTML_EF",
                SuperTML,
                lambda: SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=1),
                df_u,
                lambda: SuperTML(problem="classification", pixels=64, feature_importance=True, random_seed=2),
                df_cls_b,
                "_fit_variant",
            ),
            (
                "Clusters_kmeans_rbf",
                Clusters,
                lambda: Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, RBFMethod=True, random_seed=1),
                df_u,
                lambda: Clusters(problem="unsupervised", algorithm="gaussianMix", n_clusters=4, random_seed=2),
                df_u_b,
                "_fit_cluster_mode",
            ),
        )
        for label, cls, mk_donor, df_in, mk_opp, df_opp, marker_attr in cases:
            with self.subTest(failed_ft=label):
                donor = mk_donor()
                with patch.object(donor, "_transformAlg", side_effect=RuntimeError("controlled export fail")):
                    with self.assertRaises(RuntimeError):
                        donor.fit_transform(df_in, str(self.root / f"failed_ft_{label}"))
                self.assertIs(donor._fitted, False)
                self.assertIsNotNone(getattr(donor, marker_attr))
                with self.assertRaises(RuntimeError):
                    _ = donor.fitted_state_
                with self.assertRaises(RuntimeError):
                    _ = donor.intensity_bounds_

                p_failed = str(self.root / f"failed_ft_{label}.pkl")
                donor.saveHyperparameters(p_failed)

                rx_fresh = mk_donor()
                rx_opp = mk_opp()
                rx_opp.fit(df_opp)
                for rx_lbl, rx in (("true_fresh", rx_fresh), ("opposite_prefit", rx_opp)):
                    rx.loadHyperparameters(p_failed)
                    self.assertIs(rx._fitted, False)
                    self.assertIsNone(getattr(rx, marker_attr))
                    self.assertIsNone(rx._fit_transformer_type)
                    with self.assertRaises(RuntimeError):
                        _ = rx.fitted_state_
                    with self.assertRaises(RuntimeError):
                        _ = rx.intensity_bounds_

                    # Resave -> reload stays cleanly unfitted
                    p_rs = str(self.root / f"failed_ft_{label}_{rx_lbl}_rs.pkl")
                    rx.saveHyperparameters(p_rs)
                    rx_re = mk_opp()
                    rx_re.fit(df_opp)
                    rx_re.loadHyperparameters(p_rs)
                    self.assertIs(rx_re._fitted, False)
                    self.assertIsNone(getattr(rx_re, marker_attr))
                    with self.assertRaises(RuntimeError):
                        _ = rx_re.fitted_state_
                    with self.assertRaises(RuntimeError):
                        _ = rx_re.intensity_bounds_

                # Recovery via valid refit restores complete valid snapshot
                rx_rec = mk_donor()
                rx_rec.loadHyperparameters(p_failed)
                # Since STML-REPRO-01 SuperTML-VF shuffles with a local generator; the global seed below
                # only pins whatever else might read NumPy's global state.
                refit_seed = 20261223
                rng_state = np.random.get_state()
                try:
                    np.random.seed(refit_seed)
                    rx_rec.fit(df_in)
                    self.assertIs(rx_rec._fitted, True)
                    ref = mk_donor()
                    np.random.seed(refit_seed)
                    ref.fit(df_in)
                finally:
                    np.random.set_state(rng_state)
                _assert_snapshot_equal(self, rx_rec.fitted_state_, ref.fitted_state_, msg=f"failed_ft.{label}.recover")

        # 2. Legacy Clusters RBF missing sigma loaded onto fresh AND prefitted RBF receiver + resave->reload
        km_rbf = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, RBFMethod=True, random_seed=1)
        km_rbf.fit(df_u)
        p_rbf = str(self.root / "clu_rbf.pkl")
        km_rbf.saveHyperparameters(p_rbf)
        raw_rbf = pickle.loads(Path(p_rbf).read_bytes())
        raw_rbf.pop("sigma", None)
        raw_rbf.pop("_fit_cluster_mode", None)
        p_rbf_nosig = self._write_pkl("clu_rbf_nosigma.pkl", raw_rbf)
        rx_rbf_fresh = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, RBFMethod=True)
        rx_rbf_prefit = copy.deepcopy(km_rbf)  # pre-fitted receiver WITH valid self.sigma!
        rx_rbf_fresh.loadHyperparameters(p_rbf_nosig)
        rx_rbf_prefit.loadHyperparameters(p_rbf_nosig)
        self.assertNotIn("sigma", rx_rbf_fresh.__dict__)
        self.assertNotIn("sigma", rx_rbf_prefit.__dict__)
        self.assertIsNone(rx_rbf_fresh.intensity_bounds_)
        self.assertIsNone(rx_rbf_prefit.intensity_bounds_)
        _assert_snapshot_equal(self, rx_rbf_prefit.fitted_state_, rx_rbf_fresh.fitted_state_, msg="clu_nosig")
        sr = rx_rbf_prefit.fitted_state_
        self.assertEqual(sr["intensity_bounds_status"], "unavailable")
        self.assertEqual(sr["rbf_bandwidths"], (None,))
        p_rbf_resave = str(self.root / "clu_rbf_nosigma_resave.pkl")
        rx_rbf_prefit.saveHyperparameters(p_rbf_resave)
        rx_rbf_reload = copy.deepcopy(km_rbf)
        rx_rbf_reload.loadHyperparameters(p_rbf_resave)
        _assert_snapshot_equal(self, rx_rbf_reload.fitted_state_, sr, msg="clu_nosig_resave")

        # 3. Legacy Clusters missing algorithm -> full unavailable snapshot identical on fresh & prefitted + resave
        raw_noalg = dict(raw_rbf)
        raw_noalg.pop("algorithm", None)
        p_noalg = self._write_pkl("clu_noalg.pkl", raw_noalg)
        rx_noalg_fresh = Clusters(problem="unsupervised", algorithm="gaussianMix", n_clusters=4)
        rx_noalg_prefit = copy.deepcopy(km_rbf)
        rx_noalg_fresh.loadHyperparameters(p_noalg)
        rx_noalg_prefit.loadHyperparameters(p_noalg)
        expected_noalg = {
            "method": "Clusters",
            "transformer_type": "sklearn.preprocessing._data.StandardScaler",
            "feature_names": None,
            "entity_coordinates": None,
            "spatial_metadata": None,
            "grid_shape": None,
            "layout_status": "unavailable",
            "layout_unavailable_reason": "coord_state_unavailable",
            "intensity_bounds": None,
            "intensity_bounds_status": "unavailable",
            "algorithm": None,
            "n_entities_by_channel": None,
            "cluster_order": None,
            "rbf_bandwidths": None,
        }
        _assert_snapshot_equal(self, rx_noalg_fresh.fitted_state_, expected_noalg, msg="clu_noalg_fresh")
        _assert_snapshot_equal(self, rx_noalg_prefit.fitted_state_, expected_noalg, msg="clu_noalg_prefit")
        p_noalg_rs = str(self.root / "clu_noalg_resave.pkl")
        rx_noalg_prefit.saveHyperparameters(p_noalg_rs)
        rx_noalg_re = copy.deepcopy(km_rbf)
        rx_noalg_re.loadHyperparameters(p_noalg_rs)
        _assert_snapshot_equal(self, rx_noalg_re.fitted_state_, expected_noalg, msg="clu_noalg_resave")

        # 4. Legacy SuperTML-VF without new private metadata loaded onto fresh & prefitted EF receiver + resave
        vf = SuperTML(problem="classification", pixels=64, feature_importance=True, random_seed=1)
        vf.fit(df_cls)
        p_vf = str(self.root / "stml_vf.pkl")
        vf.saveHyperparameters(p_vf)
        raw_vf = pickle.loads(Path(p_vf).read_bytes())
        for k in ("_fit_variant", "_vf_feature_names", "_vf_importance_estimator", "_fit_transformer_type"):
            raw_vf.pop(k, None)
        p_vf_leg = self._write_pkl("stml_vf_legacy.pkl", raw_vf)
        expected_vf_leg = {
            "method": "SuperTML",
            "transformer_type": "sklearn.preprocessing._data.MinMaxScaler",
            "feature_names": None,
            "feature_regions": None,
            "spatial_metadata": None,
            "grid_shape": None,
            "layout_status": "not_applicable",
            "layout_unavailable_reason": "dynamic_observation_dependent_layout",
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
            "variant": "VF",
            "grid_columns": None,
            "feature_importances": np.array(vf.feature_importances, dtype=np.float64, copy=True),
            "feature_importances_source": "unverified_or_legacy",
        }
        ef_rx = SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=1)
        ef_rx.fit(df_u)
        fresh_ef_rx = SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=1)
        for rx_lbl, rx in (("fresh_ef", fresh_ef_rx), ("prefit_ef", ef_rx)):
            rx.loadHyperparameters(p_vf_leg)
            self.assertNotIn("columns", rx.__dict__)
            _assert_snapshot_equal(self, rx.fitted_state_, expected_vf_leg, msg=f"stml_vf_leg.{rx_lbl}")
        p_vf_rs = str(self.root / "stml_vf_leg_resave.pkl")
        ef_rx.saveHyperparameters(p_vf_rs)
        ef_rx2 = SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=1)
        ef_rx2.fit(df_u)
        ef_rx2.loadHyperparameters(p_vf_rs)
        _assert_snapshot_equal(self, ef_rx2.fitted_state_, expected_vf_leg, msg="stml_vf_leg.resave")

        # 5. Legacy BIE with explicit correlated=False without _BIE__columns_sorted/_coord_* on fresh & prefitted cBIE + resave
        bie_c = BIE(problem="classification", correlated=True)
        bie_c.fit(df_cls)
        bie_u = BIE(problem="classification", correlated=False)
        bie_u.fit(df_cls)
        p_bu = str(self.root / "bie_u.pkl")
        bie_u.saveHyperparameters(p_bu)
        raw_bu = pickle.loads(Path(p_bu).read_bytes())
        for k in ("_BIE__columns_sorted", "_coord_feature_names", "_coord_order_indices", "_fit_bie_mode"):
            raw_bu.pop(k, None)
        p_bu_leg = self._write_pkl("bie_u_leg.pkl", raw_bu)
        expected_bie_orig = {
            "method": "BIE",
            "transformer_type": "sklearn.preprocessing._data.MinMaxScaler",
            "feature_names": None,
            "feature_regions": None,
            "spatial_metadata": None,
            "grid_shape": None,
            "layout_status": "unavailable",
            "layout_unavailable_reason": "coord_state_unavailable",
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
            "order_source": "original_order",
            "feature_order_indices": None,
            "ordered_feature_names": None,
        }
        bie_fresh = BIE(problem="classification", correlated=True)
        for rx_lbl, rx in (("fresh_corrTrue", bie_fresh), ("prefit_cbie", bie_c)):
            rx.loadHyperparameters(p_bu_leg)
            self.assertEqual(rx._BIE__columns_sorted, [])
            _assert_snapshot_equal(self, rx.fitted_state_, expected_bie_orig, msg=f"bie_u_leg.{rx_lbl}")
        p_bu_rs = str(self.root / "bie_u_leg_resave.pkl")
        bie_c.saveHyperparameters(p_bu_rs)
        bie_c2 = BIE(problem="classification", correlated=True)
        bie_c2.fit(df_cls)
        bie_c2.loadHyperparameters(p_bu_rs)
        _assert_snapshot_equal(self, bie_c2.fitted_state_, expected_bie_orig, msg="bie_u_leg.resave")

    def test_s6_provenance_supertml_p1_s01(self):
        """P1-S-01: SuperTML unknown/explicit None variant, conservative donor inference, and pre-mutation _vf_feature_names."""
        df_u = _make_unsup_df(16, 4, seed=532)
        df_cls = _make_cls_df(16, 4, seed=533)
        df_u_b = _make_unsup_df(16, 4, seed=534, columns=("z0", "z1", "z2", "z3"))
        df_cls_b = _make_cls_df(16, 4, seed=535).rename(columns={"f0": "w0", "f1": "w1", "f2": "w2", "f3": "w3"})

        ef_donor = SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=1)
        ef_donor.fit(df_u)
        vf_donor = SuperTML(problem="classification", pixels=64, feature_importance=True, random_seed=1)
        vf_donor.fit(df_cls)
        p_ef = str(self.root / "p1_stml_ef.pkl")
        p_vf = str(self.root / "p1_stml_vf.pkl")
        ef_donor.saveHyperparameters(p_ef)
        vf_donor.saveHyperparameters(p_vf)
        raw_ef = pickle.loads(Path(p_ef).read_bytes())
        raw_vf = pickle.loads(Path(p_vf).read_bytes())

        def _make_four_receivers():
            prefit_ef = SuperTML(problem="unsupervised", pixels=64, feature_importance=False, random_seed=2)
            prefit_ef.fit(df_u_b)
            prefit_vf = SuperTML(problem="classification", pixels=64, feature_importance=True, random_seed=2)
            prefit_vf.fit(df_cls_b)
            return (
                ("fresh_ef", SuperTML(problem="unsupervised", pixels=64, feature_importance=False)),
                ("fresh_vf", SuperTML(problem="classification", pixels=64, feature_importance=True)),
                ("prefit_ef", prefit_ef),
                ("prefit_vf", prefit_vf),
            )

        expected_unknown = {
            "method": "SuperTML",
            "transformer_type": "sklearn.preprocessing._data.MinMaxScaler",
            "feature_names": None,
            "feature_regions": None,
            "spatial_metadata": None,
            "grid_shape": None,
            "layout_status": "unavailable",
            "layout_unavailable_reason": "fit_variant_unavailable",
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
            "variant": None,
            "grid_columns": None,
            "feature_importances": None,
            "feature_importances_source": None,
        }

        # 1. Ambiguous donors (both columns & feature_importances, or neither) without marker/flag
        raw_ambig_both = dict(raw_ef)
        raw_ambig_both.pop("_fit_variant", None)
        raw_ambig_both.pop("feature_importance", None)
        raw_ambig_both["feature_importances"] = np.array(vf_donor.feature_importances, copy=True)
        raw_ambig_neither = dict(raw_ef)
        for k in ("_fit_variant", "feature_importance", "columns", "feature_importances", "_coord_feature_names", "_coord_state_available"):
            raw_ambig_neither.pop(k, None)

        # 2. Explicit _fit_variant=None (even if feature_importance flag is present in raw!) stays None on load, read, resave->reload
        raw_explicit_none_ef = dict(raw_ef, _fit_variant=None)
        raw_explicit_none_vf = dict(raw_vf, _fit_variant=None)
        raw_explicit_none_vf.pop("_vf_feature_names", None)
        raw_explicit_none_vf.pop("_vf_importance_estimator", None)

        for case_lbl, payload in (
            ("ambig_both", raw_ambig_both),
            ("ambig_neither", raw_ambig_neither),
            ("explicit_none_ef_flag", raw_explicit_none_ef),
            ("explicit_none_vf_flag", raw_explicit_none_vf),
        ):
            p_case = self._write_pkl(f"stml_{case_lbl}.pkl", payload)
            for rx_lbl, rx in _make_four_receivers():
                with self.subTest(stml_unknown=f"{case_lbl}:{rx_lbl}"):
                    rx.loadHyperparameters(p_case)
                    self.assertIsNone(rx._fit_variant)
                    _assert_snapshot_equal(self, rx.fitted_state_, expected_unknown, msg=f"{case_lbl}.{rx_lbl}")
                    self.assertIsNone(rx.intensity_bounds_)
                    # Resave -> reload onto opposite receivers keeps _fit_variant=None (never revives!)
                    p_rs = str(self.root / f"stml_{case_lbl}_{rx_lbl}_rs.pkl")
                    rx.saveHyperparameters(p_rs)
                    for rx2_lbl, rx2 in _make_four_receivers():
                        rx2.loadHyperparameters(p_rs)
                        self.assertIsNone(rx2._fit_variant)
                        _assert_snapshot_equal(self, rx2.fitted_state_, expected_unknown, msg=f"{case_lbl}.{rx_lbl}.rs.{rx2_lbl}")

        # 3. Inferable donor WITHOUT feature_importance and WITHOUT _fit_variant: EF and VF both produce identical snapshots on all 4 receivers!
        raw_infer_ef = dict(raw_ef)
        raw_infer_ef.pop("_fit_variant", None)
        raw_infer_ef.pop("feature_importance", None)
        expected_infer_ef = {
            "method": "SuperTML",
            "transformer_type": "sklearn.preprocessing._data.MinMaxScaler",
            "feature_names": None,
            "feature_regions": None,
            "spatial_metadata": None,
            "grid_shape": None,
            "layout_status": "unavailable",
            "layout_unavailable_reason": "coord_state_unavailable",
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
            "variant": "EF",
            "grid_columns": int(ef_donor.columns),
            "feature_importances": None,
            "feature_importances_source": None,
        }
        p_infer_ef = self._write_pkl("stml_infer_ef.pkl", raw_infer_ef)
        for rx_lbl, rx in _make_four_receivers():
            with self.subTest(stml_infer_ef=rx_lbl):
                rx.loadHyperparameters(p_infer_ef)
                self.assertEqual(rx._fit_variant, "EF")
                self.assertIs(rx.feature_importance, False)
                self.assertNotIn("feature_importances", rx.__dict__)
                _assert_snapshot_equal(self, rx.fitted_state_, expected_infer_ef, msg=f"infer_ef.{rx_lbl}")
                p_rs = str(self.root / f"stml_infer_ef_{rx_lbl}_rs.pkl")
                rx.saveHyperparameters(p_rs)
                rx2 = SuperTML(problem="classification", pixels=64, feature_importance=True)
                rx2.fit(df_cls_b)
                rx2.loadHyperparameters(p_rs)
                _assert_snapshot_equal(self, rx2.fitted_state_, expected_infer_ef, msg=f"infer_ef.{rx_lbl}.rs")
                # Genuine post-fit mutation still raises RuntimeError
                rx.feature_importance = True
                with self.assertRaises(RuntimeError):
                    _ = rx.fitted_state_

        raw_infer_vf = dict(raw_vf)
        for k in ("_fit_variant", "feature_importance", "_vf_feature_names", "_vf_importance_estimator"):
            raw_infer_vf.pop(k, None)
        expected_infer_vf = {
            "method": "SuperTML",
            "transformer_type": "sklearn.preprocessing._data.MinMaxScaler",
            "feature_names": None,
            "feature_regions": None,
            "spatial_metadata": None,
            "grid_shape": None,
            "layout_status": "not_applicable",
            "layout_unavailable_reason": "dynamic_observation_dependent_layout",
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
            "variant": "VF",
            "grid_columns": None,
            "feature_importances": np.array(vf_donor.feature_importances, dtype=np.float64, copy=True),
            "feature_importances_source": "unverified_or_legacy",
        }
        p_infer_vf = self._write_pkl("stml_infer_vf.pkl", raw_infer_vf)
        for rx_lbl, rx in _make_four_receivers():
            with self.subTest(stml_infer_vf=rx_lbl):
                rx.loadHyperparameters(p_infer_vf)
                self.assertEqual(rx._fit_variant, "VF")
                self.assertIs(rx.feature_importance, True)
                self.assertNotIn("columns", rx.__dict__)
                _assert_snapshot_equal(self, rx.fitted_state_, expected_infer_vf, msg=f"infer_vf.{rx_lbl}")
                with self.assertRaises(NotImplementedError):
                    rx.get_feature_regions()
                # Genuine post-fit mutation still raises RuntimeError
                rx.feature_importance = False
                with self.assertRaises(RuntimeError):
                    _ = rx.fitted_state_

        # 4. Certified _fit_variant without feature_importance flag works identically on opposite receivers
        raw_cert_vf_noflag = dict(raw_vf)
        raw_cert_vf_noflag.pop("feature_importance", None)
        p_cert_vf = self._write_pkl("stml_cert_vf_noflag.pkl", raw_cert_vf_noflag)
        for rx_lbl, rx in _make_four_receivers():
            with self.subTest(stml_cert_vf_noflag=rx_lbl):
                rx.loadHyperparameters(p_cert_vf)
                _assert_snapshot_equal(self, rx.fitted_state_, vf_donor.fitted_state_, msg=f"cert_vf.{rx_lbl}")

        # 5. Pre-mutation rejection of malformed _vf_feature_names (cardinality, copyability, alias, sentinel, variant mismatch)
        bad_vf_patches = (
            ("wrong_len_short", {"_vf_feature_names": ("f0", "f1")}),
            ("wrong_len_long", {"_vf_feature_names": ("f0", "f1", "f2", "f3", "f4")}),
            ("empty_tuple", {"_vf_feature_names": ()}),
            ("str_not_seq", {"_vf_feature_names": "f0f1f2f3"}),
            ("uncopyable_label", {"_vf_feature_names": (_UncopyableLabel(), "f1", "f2", "f3")}),
            ("aliasing_label", {"_vf_feature_names": (_AliasingMutLabel("k"), "f1", "f2", "f3")}),
            ("sentinel_elem", {"_vf_feature_names": (coord_utils._InvalidCoordMetadata(), "f1", "f2", "f3")}),
            ("vf_names_on_none_variant", {"_fit_variant": None, "_vf_feature_names": ("f0", "f1", "f2", "f3")}),
            ("vf_est_on_none_variant", {"_fit_variant": None, "_vf_importance_estimator": "random_forest_classifier"}),
            ("vf_names_on_ef", {"_fit_variant": "EF", "feature_importance": False, "_vf_feature_names": ("f0", "f1", "f2", "f3")}),
        )
        for case_lbl, patch_d in bad_vf_patches:
            with self.subTest(stml_bad_vf_meta=case_lbl):
                rx = copy.deepcopy(ef_donor)
                before_snap = rx.fitted_state_
                before_cols = rx.columns
                before_fv = rx._fit_variant
                p_bad = self._write_pkl(f"stml_bad_{case_lbl}.pkl", dict(raw_vf, **patch_d))
                with self.assertRaises(ValueError):
                    rx.loadHyperparameters(p_bad)
                _assert_snapshot_equal(self, rx.fitted_state_, before_snap, msg=f"bad_vf.{case_lbl}")
                self.assertEqual(rx.columns, before_cols)
                self.assertEqual(rx._fit_variant, before_fv)
                self.assertNotIn("feature_importances", rx.__dict__)

        # 6. P1-SC-02: Historical integer 0/1 & np.int64 0/1 feature_importance selectors roundtrip cleanly,
        #    post-fit incompatible mutation raises RuntimeError, and unsupported selectors never trigger __bool__
        for sel_lbl, fi_val, problem, df_in, expected_var in (
            ("int_0_ef", 0, "unsupervised", df_u, "EF"),
            ("np_int64_0_ef", np.int64(0), "unsupervised", df_u, "EF"),
            ("int_1_vf", 1, "classification", df_cls, "VF"),
            ("np_int64_1_vf", np.int64(1), "classification", df_cls, "VF"),
        ):
            with self.subTest(stml_hist_selector=sel_lbl):
                m = SuperTML(problem=problem, pixels=64, feature_importance=fi_val, random_seed=1)
                m.fit(df_in)
                snap = m.fitted_state_
                self.assertEqual(snap["variant"], expected_var)
                p_sel = str(self.root / f"stml_{sel_lbl}.pkl")
                m.saveHyperparameters(p_sel)
                for rx_lbl, rx in _make_four_receivers():
                    rx.loadHyperparameters(p_sel)
                    _assert_snapshot_equal(self, rx.fitted_state_, snap, msg=f"{sel_lbl}.{rx_lbl}")
                    p_rs = str(self.root / f"stml_{sel_lbl}_{rx_lbl}_rs.pkl")
                    rx.saveHyperparameters(p_rs)
                    rx2 = SuperTML(problem="classification" if expected_var == "EF" else "unsupervised", pixels=64, feature_importance=(expected_var == "EF"))
                    rx2.loadHyperparameters(p_rs)
                    _assert_snapshot_equal(self, rx2.fitted_state_, snap, msg=f"{sel_lbl}.{rx_lbl}.rs")
                # Incompatible post-fit mutation raises RuntimeError (0 vs VF, 1 vs EF, unsupported scalar)
                for bad_mut in (1 if expected_var == "EF" else 0, np.int64(1 if expected_var == "EF" else 0), 2, "yes", _NoBoolSelector()):
                    m_mut = copy.deepcopy(m)
                    m_mut.feature_importance = bad_mut
                    with self.assertRaises(RuntimeError):
                        _ = m_mut.fitted_state_

        # Unsupported selector without marker or with explicit _fit_variant=None returns fit_variant_unavailable without calling __bool__
        for unsup_lbl, unsup_sel in (("str_yes", "yes"), ("int_2", 2), ("nobool_obj", _NoBoolSelector())):
            raw_unsup = dict(raw_ef, feature_importance=unsup_sel)
            raw_unsup.pop("_fit_variant", None)
            p_unsup = self._write_pkl(f"stml_unsup_sel_{unsup_lbl}.pkl", raw_unsup)
            for rx_lbl, rx in _make_four_receivers():
                with self.subTest(stml_unsup_sel=f"{unsup_lbl}:{rx_lbl}"):
                    rx.loadHyperparameters(p_unsup)
                    self.assertIsNone(rx._fit_variant)
                    _assert_snapshot_equal(self, rx.fitted_state_, expected_unknown, msg=f"unsup_{unsup_lbl}.{rx_lbl}")
            # Explicit _fit_variant=None with unsupported selector also returns fit_variant_unavailable without calling __bool__
            m_none_sel = copy.deepcopy(ef_donor)
            m_none_sel._fit_variant = None
            m_none_sel.feature_importance = unsup_sel
            _assert_snapshot_equal(self, m_none_sel.fitted_state_, expected_unknown, msg=f"none_sel_{unsup_lbl}")

    def test_s6_provenance_bie_p1_s02(self):
        """P1-S-02: BIE missing correlated flag, resave persistence, unsupervised correlated=True, duplicates, post-fit guard."""
        df_u = _make_unsup_df(16, 4, seed=536)
        df_cls = _make_cls_df(16, 4, seed=537)
        df_cls_b = _make_cls_df(16, 4, seed=538).rename(columns={"f0": "p0", "f1": "p1", "f2": "p2", "f3": "p3"})
        df_cls_b["p0"], df_cls_b["p2"] = df_cls_b["p2"].copy(), df_cls_b["p0"].copy()
        df_dup = _make_dup_cols_cls_df(14, seed=539)

        cbie = BIE(problem="classification", precision=32, correlated=True)
        cbie.fit(df_cls)
        classic = BIE(problem="classification", precision=32, correlated=False)
        classic.fit(df_cls)
        unsup_corr = BIE(problem="unsupervised", precision=32, correlated=True)
        unsup_corr.fit(df_u)
        self.assertEqual(unsup_corr.fitted_state_["order_source"], "original_order")
        self.assertEqual(unsup_corr._BIE__columns_sorted, [])

        p_cbie = str(self.root / "p1_bie_cbie.pkl")
        cbie.saveHyperparameters(p_cbie)
        raw_cbie = pickle.loads(Path(p_cbie).read_bytes())

        def _make_bie_receivers():
            prefit_cbie = BIE(problem="classification", precision=32, correlated=True)
            prefit_cbie.fit(df_cls_b)
            prefit_classic = BIE(problem="classification", precision=32, correlated=False)
            prefit_classic.fit(df_cls_b)
            return (
                ("fresh_corrTrue", BIE(problem="classification", precision=32, correlated=True)),
                ("fresh_corrFalse", BIE(problem="classification", precision=32, correlated=False)),
                ("prefit_cbie_b", prefit_cbie),
                ("prefit_classic_b", prefit_classic),
            )

        expected_unknown_bie = {
            "method": "BIE",
            "transformer_type": "sklearn.preprocessing._data.MinMaxScaler",
            "feature_names": None,
            "feature_regions": None,
            "spatial_metadata": None,
            "grid_shape": None,
            "layout_status": "unavailable",
            "layout_unavailable_reason": "coord_state_unavailable",
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
            "order_source": None,
            "feature_order_indices": None,
            "ordered_feature_names": None,
        }

        # 1. Missing correlated flag (with _BIE__columns_sorted present OR absent) + correlated=True with missing list:
        #    MUST produce identical unknown snapshot on all 4 receivers AND survive resave->reload!
        raw_nocorr_with_list = dict(raw_cbie)
        raw_nocorr_with_list.pop("correlated", None)
        raw_nocorr_with_list.pop("_fit_bie_mode", None)

        raw_nocorr_nolist = dict(raw_nocorr_with_list)
        raw_nocorr_nolist.pop("_BIE__columns_sorted", None)
        raw_nocorr_nolist.pop("_coord_feature_names", None)
        raw_nocorr_nolist.pop("_coord_order_indices", None)

        raw_corr_true_nolist = dict(raw_cbie)
        raw_corr_true_nolist.pop("_BIE__columns_sorted", None)
        raw_corr_true_nolist.pop("_fit_bie_mode", None)
        raw_corr_true_nolist.pop("_coord_feature_names", None)
        raw_corr_true_nolist.pop("_coord_order_indices", None)

        raw_explicit_none = dict(raw_cbie, _fit_bie_mode=None)

        for case_lbl, payload in (
            ("nocorr_with_list", raw_nocorr_with_list),
            ("nocorr_nolist", raw_nocorr_nolist),
            ("corr_true_nolist", raw_corr_true_nolist),
            ("explicit_mode_none", raw_explicit_none),
        ):
            p_case = self._write_pkl(f"bie_{case_lbl}.pkl", payload)
            for rx_lbl, rx in _make_bie_receivers():
                with self.subTest(bie_unknown=f"{case_lbl}:{rx_lbl}"):
                    rx.loadHyperparameters(p_case)
                    self.assertIsNone(rx._fit_bie_mode)
                    _assert_snapshot_equal(self, rx.fitted_state_, expected_unknown_bie, msg=f"{case_lbl}.{rx_lbl}")
                    p_rs = str(self.root / f"bie_{case_lbl}_{rx_lbl}_rs.pkl")
                    rx.saveHyperparameters(p_rs)
                    for rx2_lbl, rx2 in _make_bie_receivers():
                        rx2.loadHyperparameters(p_rs)
                        self.assertIsNone(rx2._fit_bie_mode)
                        _assert_snapshot_equal(self, rx2.fitted_state_, expected_unknown_bie, msg=f"{case_lbl}.{rx_lbl}.rs.{rx2_lbl}")

        # 2. Post-fit correlated mutation contradicting accredited learned cBIE raises RuntimeError on fitted_state_
        #    without modifying COORD get_feature_regions()
        cbie_mut = copy.deepcopy(cbie)
        cbie_mut.correlated = False
        with self.assertRaises(RuntimeError):
            _ = cbie_mut.fitted_state_
        _ = cbie_mut.get_feature_regions()  # COORD untouched

        # Duplicate-column supervised cBIE post-fit mutation also rejected on fitted_state_
        bie_dup = BIE(problem="classification", transformer=None, correlated=True)
        bie_dup.fit(df_dup)
        self.assertEqual(bie_dup.fitted_state_["layout_unavailable_reason"], "ambiguous_duplicate_feature_names")
        bie_dup_mut = copy.deepcopy(bie_dup)
        bie_dup_mut.correlated = False
        with self.assertRaises(RuntimeError):
            _ = bie_dup_mut.fitted_state_

        # Classic BIE (original_order) mutated to correlated=True with empty list never claims learned_pearson_greedy
        classic_mut = copy.deepcopy(classic)
        classic_mut.correlated = True
        self.assertEqual(classic_mut.fitted_state_["order_source"], "original_order")
        # Injecting non-empty __columns_sorted onto original_order with correlated=True contradicts fit -> RuntimeError
        classic_mut._BIE__columns_sorted = list(df_cls.columns[:-1])
        with self.assertRaises(RuntimeError):
            _ = classic_mut.fitted_state_

        # Refit recovers cleanly after unknown load
        rx_rec = BIE(problem="classification", precision=32, correlated=True)
        rx_rec.loadHyperparameters(self._write_pkl("bie_rec_in.pkl", raw_nocorr_nolist))
        self.assertIsNone(rx_rec.fitted_state_["order_source"])
        rx_rec.correlated = True
        rx_rec.fit(df_cls)
        _assert_snapshot_equal(self, rx_rec.fitted_state_, cbie.fitted_state_, msg="bie_refit_recover")

        # 3. P2-SC-03: Legacy BIE with correlated=False and stale non-empty _BIE__columns_sorted (no marker)
        #    normalizes inactive list so resave -> reload succeeds cleanly without self-emitted corruption!
        raw_leg_false_stale = dict(raw_cbie, correlated=False)
        raw_leg_false_stale.pop("_fit_bie_mode", None)
        p_leg_fs = self._write_pkl("bie_leg_false_stale_list.pkl", raw_leg_false_stale)
        for rx_lbl, rx in _make_bie_receivers():
            with self.subTest(bie_p2_sc03=rx_lbl):
                rx.loadHyperparameters(p_leg_fs)
                self.assertEqual(rx._BIE__columns_sorted, [])
                self.assertEqual(rx._fit_bie_mode, "original_order")
                snap_1 = rx.fitted_state_
                self.assertEqual(snap_1["order_source"], "original_order")
                p_rs = str(self.root / f"bie_leg_fs_{rx_lbl}_rs.pkl")
                rx.saveHyperparameters(p_rs)
                for rx2_lbl, rx2 in _make_bie_receivers():
                    rx2.loadHyperparameters(p_rs)
                    self.assertEqual(rx2._BIE__columns_sorted, [])
                    self.assertEqual(rx2._fit_bie_mode, "original_order")
                    _assert_snapshot_equal(self, rx2.fitted_state_, snap_1, msg=f"bie_leg_fs.{rx_lbl}.rs.{rx2_lbl}")

        # 4. P2-SC-03: Certified _fit_bie_mode='learned_pearson_greedy' missing _BIE__columns_sorted
        #    rejected pre-mutation on both fresh and prefitted receivers (no partial broken state)
        raw_learned_nolist = dict(raw_cbie)
        raw_learned_nolist.pop("_BIE__columns_sorted", None)
        p_learned_nl = self._write_pkl("bie_cert_learned_nolist.pkl", raw_learned_nolist)
        for rx_lbl, rx in _make_bie_receivers():
            with self.subTest(bie_cert_learned_nolist=rx_lbl):
                before_fitted = rx._fitted
                before_snap = rx.fitted_state_ if before_fitted else None
                with self.assertRaises(ValueError):
                    rx.loadHyperparameters(p_learned_nl)
                self.assertEqual(rx._fitted, before_fitted)
                if before_fitted:
                    _assert_snapshot_equal(self, rx.fitted_state_, before_snap, msg=f"cert_nl.{rx_lbl}")

    def test_s6_corrupt_01_pre_mutation_rejection_for_new_s_metadata(self):
        df_u = _make_unsup_df(16, 4, seed=540)
        df_cls = _make_cls_df(16, 4, seed=541)

        # Non-bool _fitted and bad _fit_transformer_type rejected pre-mutation leaving FULL receiver snapshot & state intact
        for cls in (TINTO, BarGraph, DistanceMatrix, Combination, BIE, FeatureWrap, Clusters, SuperTML):
            problem = "classification" if cls is SuperTML else "unsupervised"
            df_in = df_cls if problem == "classification" else df_u
            m = _fit_or_synth(cls, problem=problem, df=df_in)
            p = str(self.root / f"ok_{cls.__name__}.pkl")
            m.saveHyperparameters(p)
            raw = pickle.loads(Path(p).read_bytes())
            for label, patch_d in (
                ("bad_fitted", {"_fitted": "yes"}),
                ("bad_tr_type", {"_fit_transformer_type": 42}),
                ("empty_tr_type", {"_fit_transformer_type": "   "}),
            ):
                with self.subTest(encoder=cls.__name__, case=label):
                    rx = copy.deepcopy(m)
                    before_keys = set(rx.__dict__.keys())
                    before_snap = rx.fitted_state_
                    before_bounds = rx.intensity_bounds_
                    before_fmt = rx.format
                    before_tr_type = rx._fit_transformer_type
                    bad = dict(raw, **patch_d)
                    with self.assertRaises((ValueError, TypeError)):
                        rx.loadHyperparameters(self._write_pkl(f"bad_{cls.__name__}_{label}.pkl", bad))
                    self.assertEqual(set(rx.__dict__.keys()), before_keys)
                    self.assertEqual(rx.format, before_fmt)
                    self.assertEqual(rx._fit_transformer_type, before_tr_type)
                    _assert_snapshot_equal(self, rx.fitted_state_, before_snap, msg=f"corrupt.{cls.__name__}.{label}.snap")
                    _assert_value_equal(self, rx.intensity_bounds_, before_bounds, path=f"corrupt.{cls.__name__}.{label}.bounds")

        # Clusters malformed _fit_cluster_mode rejected pre-mutation leaving full snapshot & bounds intact
        clu = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, RBFMethod=True, random_seed=1)
        clu.fit(df_u)
        p_c = str(self.root / "clu_ok.pkl")
        clu.saveHyperparameters(p_c)
        raw_c = pickle.loads(Path(p_c).read_bytes())
        for bad_mode in (
            "kmeans",
            ("invalid_alg", (), None, None),
            ("kmeans", ("kmeans",), False, None),
            ("kmeans", (), "not_bool", None),
            ("gaussianMix", (), False, None),
        ):
            rx = copy.deepcopy(clu)
            before_snap = rx.fitted_state_
            before_bounds = rx.intensity_bounds_
            before_mode = rx._fit_cluster_mode
            with self.assertRaises(ValueError):
                rx.loadHyperparameters(self._write_pkl("clu_bad_mode.pkl", dict(raw_c, _fit_cluster_mode=bad_mode)))
            self.assertEqual(rx._fit_cluster_mode, before_mode)
            _assert_snapshot_equal(self, rx.fitted_state_, before_snap, msg="clu_bad_mode.snap")
            _assert_value_equal(self, rx.intensity_bounds_, before_bounds, path="clu_bad_mode.bounds")

        # BIE malformed _fit_bie_mode rejected pre-mutation leaving full snapshot & __columns_sorted intact
        bie = BIE(problem="classification", correlated=True)
        bie.fit(df_cls)
        p_b = str(self.root / "bie_ok.pkl")
        bie.saveHyperparameters(p_b)
        raw_b = pickle.loads(Path(p_b).read_bytes())
        for bad_patch in (
            {"_fit_bie_mode": "invalid_mode"},
            {"_fit_bie_mode": 123},
            {"_fit_bie_mode": "learned_pearson_greedy", "correlated": False},
            {"_fit_bie_mode": "learned_pearson_greedy", "_BIE__columns_sorted": []},
            {"_fit_bie_mode": "original_order"},  # raw_b has non-empty _BIE__columns_sorted
            {"_fitted": False, "_fit_bie_mode": "original_order"},
        ):
            rx = copy.deepcopy(bie)
            before_snap = rx.fitted_state_
            before_cs = list(rx._BIE__columns_sorted)
            before_mode = rx._fit_bie_mode
            with self.assertRaises(ValueError):
                rx.loadHyperparameters(self._write_pkl("bie_bad_mode.pkl", dict(raw_b, **bad_patch)))
            self.assertEqual(rx._BIE__columns_sorted, before_cs)
            self.assertEqual(rx._fit_bie_mode, before_mode)
            _assert_snapshot_equal(self, rx.fitted_state_, before_snap, msg="bie_bad_mode.snap")

        # SuperTML malformed _fit_variant / _vf_importance_estimator / _vf_feature_names rejected pre-mutation
        vf = SuperTML(problem="classification", pixels=64, feature_importance=True, random_seed=1)
        vf.fit(df_cls)
        p_v = str(self.root / "vf_ok.pkl")
        vf.saveHyperparameters(p_v)
        raw_v = pickle.loads(Path(p_v).read_bytes())
        for bad_patch in (
            {"_fit_variant": "UNKNOWN"},
            {"_vf_importance_estimator": "xgboost"},
            {"_vf_feature_names": "not_a_tuple"},
            {"_vf_feature_names": ("only_one",)},
            {"_fit_variant": "EF", "feature_importance": True},
            {"_fit_variant": "EF", "feature_importance": 1},
            {"_fit_variant": "VF", "feature_importance": 0},
            {"_fit_variant": "VF", "feature_importance": "yes"},
        ):
            rx = copy.deepcopy(vf)
            before_snap = rx.fitted_state_
            before_imp = np.array(rx.feature_importances, copy=True)
            before_fv = rx._fit_variant
            with self.assertRaises(ValueError):
                rx.loadHyperparameters(self._write_pkl("vf_bad_meta.pkl", dict(raw_v, **bad_patch)))
            self.assertEqual(rx._fit_variant, before_fv)
            np.testing.assert_array_equal(rx.feature_importances, before_imp)
            _assert_snapshot_equal(self, rx.fitted_state_, before_snap, msg="vf_bad_meta.snap")

        # In-memory corrupt VF feature_importances rejected on read (never masked as None or OverflowError)
        for bad_imp in (
            np.array([0.5, np.nan, 0.2, 0.3]),
            np.array([-0.1, 0.5, 0.3, 0.3]),
            np.ones((2, 2)),
            np.array([True, False, True, False]),
            np.array([0.5, 0.5]),  # length mismatch with 4 _vf_feature_names
            [10**400, 0.5, 0.25, 0.25],  # P2-SC-04: huge int -> RuntimeError (not OverflowError)
        ):
            bad_vf = copy.deepcopy(vf)
            bad_vf.feature_importances = bad_imp
            with self.assertRaises(RuntimeError):
                _ = bad_vf.fitted_state_


S7_AUTHENTICATED_CANDIDATE_R_MANIFEST_SHA256 = (
    "06b91387e9d3a84c71c056305a7d19ad19b1565f7dcfe6022f9670bac727640a"
)

S7_ALLOWED_ENCODER_CLASSES = {
    "TINTO": TINTO,
    "IGTD": IGTD,
    "REFINED": REFINED,
    "DeepInsight": DeepInsight,
    "Fotomics": Fotomics,
    "Clusters": Clusters,
    "BarGraph": BarGraph,
    "DistanceMatrix": DistanceMatrix,
    "Combination": Combination,
    "BIE": BIE,
    "SuperTML": SuperTML,
    "FeatureWrap": FeatureWrap,
}

# Fixed non-empty roster for external authenticated candidate_R vs candidate_S_corr parity (P2-S-06).
# Profiles: "base" (13 cases, zero optional deps), "arial" (+2 SuperTML EF/VF), "mpi" (+1 REFINED MPI).
S7_EXTERNAL_PARITY_ROSTER = (
    {"name": "tinto_unsup_both", "profile": "base", "class_name": "TINTO", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": True, "global_seed": None, "kwargs": {"problem": "unsupervised", "pixels": 4, "blur": False, "format": "both", "random_seed": 1, "relocate": None}},
    {"name": "tinto_lsa_both", "profile": "base", "class_name": "TINTO", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": True, "global_seed": None, "kwargs": {"problem": "unsupervised", "pixels": 4, "blur": False, "submatrix": True, "relocate": "lsa", "format": "both", "random_seed": 1}},
    {"name": "igtd_unsup_both", "profile": "base", "class_name": "IGTD", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": True, "global_seed": None, "kwargs": {"problem": "unsupervised", "scale": [2, 2], "fea_dist_method": "Euclidean", "max_step": 6, "val_step": 3, "format": "both", "random_seed": 1}},
    {"name": "deepinsight_rev_both", "profile": "base", "class_name": "DeepInsight", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": True, "global_seed": None, "kwargs": {"image_dim": 4, "problem": "unsupervised", "group_method": "rev", "format": "both", "random_seed": 1, "relocate": None}},
    {"name": "fotomics_lsa_both", "profile": "base", "class_name": "Fotomics", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": True, "global_seed": None, "kwargs": {"image_dim": 4, "problem": "unsupervised", "outliers": False, "relocate": "lsa", "format": "both", "random_seed": 1}},
    {"name": "clusters_kmeans_rbf_both", "profile": "base", "class_name": "Clusters", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": False, "global_seed": None, "kwargs": {"problem": "unsupervised", "algorithm": "kmeans", "n_clusters": 4, "RBFMethod": True, "format": "both", "random_seed": 1}},
    {"name": "clusters_mix_both", "profile": "base", "class_name": "Clusters", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": False, "global_seed": None, "kwargs": {"problem": "unsupervised", "algorithm": "mixMethod", "ensamMethod": ["kmeans", "gaussianMix"], "n_clusters": 4, "RBFMethod": False, "format": "both", "random_seed": 1}},
    {"name": "bargraph_clip_both", "profile": "base", "class_name": "BarGraph", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": False, "global_seed": None, "kwargs": {"problem": "unsupervised", "pixel_width": 2, "gap": 1, "clip_bars": True, "format": "both"}},
    {"name": "distancematrix_both", "profile": "base", "class_name": "DistanceMatrix", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": False, "global_seed": None, "kwargs": {"problem": "unsupervised", "zoom": 1, "format": "both"}},
    {"name": "combination_clip_both", "profile": "base", "class_name": "Combination", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": False, "global_seed": None, "kwargs": {"problem": "unsupervised", "zoom": 1, "clip_bars": True, "format": "both"}},
    {"name": "bie_cbie_both", "profile": "base", "class_name": "BIE", "dataset": "df_cls", "problem": "classification", "has_features_positions": False, "global_seed": None, "kwargs": {"problem": "classification", "precision": 32, "zoom": 1, "correlated": True, "format": "both"}},
    {"name": "bie_classic_both", "profile": "base", "class_name": "BIE", "dataset": "df_cls", "problem": "classification", "has_features_positions": False, "global_seed": None, "kwargs": {"problem": "classification", "precision": 32, "zoom": 1, "correlated": False, "format": "both"}},
    {"name": "featurewrap_both", "profile": "base", "class_name": "FeatureWrap", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": False, "global_seed": None, "kwargs": {"problem": "unsupervised", "size": [8, 8], "bins": 4, "zoom": 1, "format": "both"}},
    {"name": "supertml_ef_both", "profile": "arial", "class_name": "SuperTML", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": False, "global_seed": 1234, "kwargs": {"problem": "unsupervised", "pixels": 64, "feature_importance": False, "font_size": 10, "format": "both", "random_seed": 1}},
    {"name": "supertml_vf_both", "profile": "arial", "class_name": "SuperTML", "dataset": "df_cls", "problem": "classification", "has_features_positions": False, "global_seed": 1234, "kwargs": {"problem": "classification", "pixels": 64, "feature_importance": True, "font_size": 10, "format": "both", "random_seed": 1}},
    {"name": "refined_mpi_both", "profile": "mpi", "class_name": "REFINED", "dataset": "df_u", "problem": "unsupervised", "has_features_positions": True, "global_seed": None, "kwargs": {"problem": "unsupervised", "hcIterations": 1, "n_processors": 2, "zoom": 1, "format": "both", "random_seed": 1}},
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_safe_relpath(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        raise AssertionError(f"Unsafe relative path in parity fixture: {rel!r}")
    parts = Path(rel).parts
    if any(p in ("", ".", "..") for p in parts):
        raise AssertionError(f"Path traversal segment rejected in parity fixture: {rel!r}")
    resolved_root = root.resolve(strict=True)
    target = (root / rel).resolve(strict=True)
    try:
        target.relative_to(resolved_root)
    except ValueError as exc:
        raise AssertionError(f"Path escapes fixture root: {rel!r}") from exc
    return target


class TestS7FocalRasterParity(unittest.TestCase):
    """S7: Focal raster parity (in-process queried vs unqueried twins + authenticated external R fixture)."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="tintolib_s7_"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_s7_parity_inprocess_queried_vs_unqueried_twin(self):
        """In-process twin parity across 10 base encoders + synthetic REFINED + optional Arial SuperTML.

        Note: Full REFINED MPI _fitAlg parity is deferred to the optional 'mpi' profile;
        here a deterministic synthetic fitted REFINED twin verifies read-only fitted_state_/
        intensity_bounds_ do not perturb REFINED.transform outputs.
        """
        df_u = _make_unsup_df(12, 4, seed=610)
        df_cls = _make_cls_df(12, 4, seed=611)

        specs = (
            ("TINTO", TINTO, {"problem": "unsupervised", "pixels": 4, "blur": False, "format": "both", "random_seed": 1, "relocate": None}, df_u, True),
            ("TINTO_lsa", TINTO, {"problem": "unsupervised", "pixels": 4, "blur": False, "submatrix": True, "relocate": "lsa", "format": "both", "random_seed": 1}, df_u, True),
            ("IGTD", IGTD, {"problem": "unsupervised", "scale": [2, 2], "fea_dist_method": "Euclidean", "max_step": 6, "val_step": 3, "format": "both", "random_seed": 1}, df_u, True),
            ("DeepInsight", DeepInsight, {"image_dim": 4, "problem": "unsupervised", "group_method": "rev", "format": "both", "random_seed": 1, "relocate": None}, df_u, True),
            ("Fotomics", Fotomics, {"image_dim": 4, "problem": "unsupervised", "outliers": False, "relocate": "lsa", "format": "both", "random_seed": 1}, df_u, True),
            ("Clusters", Clusters, {"problem": "unsupervised", "algorithm": "kmeans", "n_clusters": 4, "RBFMethod": True, "format": "both", "random_seed": 1}, df_u, False),
            ("BarGraph", BarGraph, {"problem": "unsupervised", "pixel_width": 2, "gap": 1, "clip_bars": True, "format": "both"}, df_u, False),
            ("DistanceMatrix", DistanceMatrix, {"problem": "unsupervised", "format": "both"}, df_u, False),
            ("Combination", Combination, {"problem": "unsupervised", "clip_bars": True, "format": "both"}, df_u, False),
            ("BIE", BIE, {"problem": "classification", "correlated": True, "format": "both"}, df_cls, False),
            ("FeatureWrap", FeatureWrap, {"problem": "unsupervised", "size": (8, 8), "bins": 4, "format": "both"}, df_u, False),
        )
        for label, cls, kwargs, df_in, has_fp in specs:
            with self.subTest(encoder=label):
                m_plain = cls(**kwargs)
                m_query = cls(**kwargs)
                m_plain.fit(df_in)
                m_query.fit(df_in)
                _ = m_query.fitted_state_
                _ = m_query.intensity_bounds_

                out_plain = self.root / f"{label}_plain"
                out_query = self.root / f"{label}_query"
                m_plain.transform(df_in, str(out_plain))
                m_query.transform(df_in, str(out_query))
                _assert_export_dir_parity(
                    self,
                    out_plain,
                    out_query,
                    problem=kwargs["problem"],
                    expect_features_positions=has_fp,
                    label=f"twin_{label}",
                )

        # Synthetic REFINED transform-only twin (non-MPI base profile; full MPI fit deferred to optional mpi profile)
        with self.subTest(encoder="REFINED_synth_transform"):
            ref_plain = _make_fitted_refined_synth(
                problem="unsupervised",
                transformer=MinMaxScaler(),
                columns=tuple(df_u.columns),
                format="both",
                df_fit=df_u,
            )
            ref_query = _make_fitted_refined_synth(
                problem="unsupervised",
                transformer=MinMaxScaler(),
                columns=tuple(df_u.columns),
                format="both",
                df_fit=df_u,
            )
            _ = ref_query.fitted_state_
            _ = ref_query.intensity_bounds_
            out_rp = self.root / "REFINED_plain"
            out_rq = self.root / "REFINED_query"
            ref_plain.transform(df_u, str(out_rp))
            ref_query.transform(df_u, str(out_rq))
            _assert_export_dir_parity(
                self, out_rp, out_rq, problem="unsupervised", expect_features_positions=True, label="twin_REFINED"
            )

        # SuperTML raster parity requires discoverable arial.ttf and controlled/restored global RNG
        if _has_arial_font():
            for lbl, fi, problem, df_in in (
                ("SuperTML_EF", False, "unsupervised", df_u),
                ("SuperTML_VF", True, "classification", df_cls),
            ):
                with self.subTest(encoder=lbl):
                    np_state = np.random.get_state()
                    py_state = random.getstate()
                    try:
                        np.random.seed(1234)
                        random.seed(1234)
                        m_plain = SuperTML(
                            problem=problem,
                            pixels=64,
                            feature_importance=fi,
                            font_size=10,
                            format="both",
                            random_seed=1,
                        )
                        m_plain.fit(df_in)
                        np.random.seed(1234)
                        random.seed(1234)
                        m_query = SuperTML(
                            problem=problem,
                            pixels=64,
                            feature_importance=fi,
                            font_size=10,
                            format="both",
                            random_seed=1,
                        )
                        m_query.fit(df_in)
                        _ = m_query.fitted_state_
                        _ = m_query.intensity_bounds_
                    finally:
                        np.random.set_state(np_state)
                        random.setstate(py_state)
                    out_p = self.root / f"{lbl}_plain"
                    out_q = self.root / f"{lbl}_query"
                    m_plain.transform(df_in, str(out_p))
                    m_query.transform(df_in, str(out_q))
                    _assert_export_dir_parity(
                        self, out_p, out_q, problem=problem, expect_features_positions=False, label=f"twin_{lbl}"
                    )

    def test_s7_parity_against_external_authenticated_candidate_r_fixture(self):
        """Compare against standalone authenticated candidate_R JSON/CSV/NPY/PNG fixture (zero pickle).

        Requires:
        - TINTOLIB_R_PARITY_FIXTURE_DIR: directory produced by separate-process candidate_R harness
        - TINTOLIB_R_PARITY_MANIFEST_SHA256: independent 64-hex SHA-256 pin of parity_manifest.json
        - Optional TINTOLIB_R_PARITY_PROFILES: comma-separated subset of {base,arial,mpi} (default 'base')
        Explicit skip when TINTOLIB_R_PARITY_FIXTURE_DIR is unset means NOT_EXECUTED (never PASS).
        """
        fixture_dir = os.environ.get("TINTOLIB_R_PARITY_FIXTURE_DIR")
        if not fixture_dir:
            self.skipTest(
                "NOT_EXECUTED: Set TINTOLIB_R_PARITY_FIXTURE_DIR and TINTOLIB_R_PARITY_MANIFEST_SHA256 "
                "to run authenticated standalone candidate_R parity comparison"
            )
        expected_manifest_sha = os.environ.get("TINTOLIB_R_PARITY_MANIFEST_SHA256", "").strip().lower()
        if len(expected_manifest_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_manifest_sha):
            self.fail(
                "Refusing unauthenticated external fixture: TINTOLIB_R_PARITY_MANIFEST_SHA256 "
                "must be a valid 64-char hex SHA-256 pin."
            )

        profiles_raw = os.environ.get("TINTOLIB_R_PARITY_PROFILES", "base").strip()
        requested_profiles = {p.strip() for p in profiles_raw.split(",") if p.strip()}
        if "base" not in requested_profiles or not requested_profiles.issubset({"base", "arial", "mpi"}):
            self.fail(f"Invalid TINTOLIB_R_PARITY_PROFILES={profiles_raw!r}; must include 'base' and subset of base,arial,mpi.")
        if "arial" in requested_profiles and not _has_arial_font():
            self.fail("Profile 'arial' requested but arial.ttf is unavailable; refusing vacuous skip.")
        if "mpi" in requested_profiles and not _has_module("mpi4py"):
            self.fail("Profile 'mpi' requested but mpi4py is unavailable; refusing vacuous skip.")

        r_root = Path(fixture_dir)
        self.assertFalse(r_root.is_symlink(), f"Fixture root must not be a symlink: {r_root}")
        self.assertTrue(r_root.is_dir(), f"Missing fixture directory: {r_root}")

        # Walk entire fixture directory rejecting any symlink and recording exact regular-file roster
        actual_files = {}
        for dirpath, dirnames, filenames in os.walk(r_root, followlinks=False):
            dp = Path(dirpath)
            for name in list(dirnames) + list(filenames):
                cand = dp / name
                self.assertFalse(cand.is_symlink(), f"Symlink forbidden inside parity fixture: {cand}")
            for fname in filenames:
                fp = dp / fname
                rel = fp.relative_to(r_root).as_posix()
                actual_files[rel] = fp

        self.assertIn("parity_manifest.json", actual_files, "Missing parity_manifest.json in fixture directory")
        manifest_path = actual_files["parity_manifest.json"]
        actual_manifest_sha = _sha256_file(manifest_path)
        self.assertEqual(
            actual_manifest_sha,
            expected_manifest_sha,
            "parity_manifest.json SHA-256 mismatch against TINTOLIB_R_PARITY_MANIFEST_SHA256",
        )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertIsInstance(manifest, dict)
        self.assertEqual(manifest.get("schema_version"), 1)
        self.assertEqual(
            manifest.get("source_candidate_r_manifest_sha256"),
            S7_AUTHENTICATED_CANDIDATE_R_MANIFEST_SHA256,
            "Fixture was not generated from the authenticated candidate_R manifest pin",
        )
        # Same-environment authentication (Python, NumPy, pandas, Pillow, scikit-learn, SciPy, optional mpi4py)
        env_meta = manifest.get("environment")
        self.assertIsInstance(env_meta, dict)
        self.assertEqual(env_meta.get("python_version"), platform.python_version())
        self.assertEqual(env_meta.get("numpy_version"), np.__version__)
        self.assertEqual(env_meta.get("pandas_version"), pd.__version__)
        self.assertEqual(env_meta.get("pillow_version"), PIL.__version__)
        self.assertEqual(env_meta.get("sklearn_version"), sklearn.__version__)
        self.assertEqual(env_meta.get("scipy_version"), scipy.__version__)
        if "mpi" in requested_profiles:
            self.assertEqual(
                env_meta.get("mpi4py_version"),
                importlib.metadata.version("mpi4py"),
            )

        manifest_profiles = set(manifest.get("profiles", []))
        self.assertEqual(
            manifest_profiles,
            requested_profiles,
            f"Fixture profiles {sorted(manifest_profiles)} != requested {sorted(requested_profiles)}",
        )

        # Authenticate complete file roster (no missing, no extra, no traversal, exact bytes + SHA-256)
        manifest_files = manifest.get("files")
        self.assertIsInstance(manifest_files, dict)
        self.assertGreater(len(manifest_files), 0, "Empty manifest file roster")
        actual_non_manifest = {k: v for k, v in actual_files.items() if k != "parity_manifest.json"}
        self.assertEqual(
            set(manifest_files.keys()),
            set(actual_non_manifest.keys()),
            "Fixture directory file roster disagrees with parity_manifest.json['files']",
        )
        for rel, finfo in manifest_files.items():
            fp = _validate_safe_relpath(r_root, rel)
            self.assertIsInstance(finfo, dict)
            self.assertEqual(fp.stat().st_size, finfo.get("bytes"), f"Byte size mismatch for {rel}")
            self.assertEqual(_sha256_file(fp), finfo.get("sha256"), f"SHA-256 mismatch for {rel}")

        # Verify deterministic CSV datasets (ZERO pickle)
        expected_datasets = {
            "df_u": _make_unsup_df(12, 4, seed=610),
            "df_cls": _make_cls_df(12, 4, seed=611),
        }
        datasets_loaded = {}
        for ds_key, ds_expected in expected_datasets.items():
            ds_rel = f"datasets/{ds_key}.csv"
            self.assertIn(ds_rel, manifest_files, f"Missing dataset CSV {ds_rel}")
            ds_df = pd.read_csv(
                _validate_safe_relpath(r_root, ds_rel),
                float_precision="round_trip",
            )
            pd.testing.assert_frame_equal(ds_df, ds_expected, check_exact=False, rtol=0.0, atol=0.0, check_dtype=True)
            datasets_loaded[ds_key] = ds_df

        # Verify exact fixed non-empty roster of cases for requested profiles (no vacuous subset PASS!)
        expected_roster = [c for c in S7_EXTERNAL_PARITY_ROSTER if c["profile"] in requested_profiles]
        self.assertGreater(len(expected_roster), 0)
        manifest_entries = manifest.get("entries")
        self.assertIsInstance(manifest_entries, list)
        self.assertEqual(
            [e.get("name") for e in manifest_entries],
            [c["name"] for c in expected_roster],
            "Manifest entries must match exact fixed S7 roster order and membership",
        )

        for entry, spec in zip(manifest_entries, expected_roster):
            name = spec["name"]
            self.assertEqual(entry.get("profile"), spec["profile"])
            self.assertEqual(entry.get("class_name"), spec["class_name"])
            self.assertEqual(entry.get("dataset"), spec["dataset"])
            self.assertEqual(entry.get("problem"), spec["problem"])
            self.assertEqual(entry.get("has_features_positions"), spec["has_features_positions"])
            self.assertEqual(entry.get("global_seed"), spec["global_seed"])
            self.assertEqual(entry.get("kwargs"), spec["kwargs"])

            cls = S7_ALLOWED_ENCODER_CLASSES[spec["class_name"]]
            kwargs = copy.deepcopy(spec["kwargs"])
            if spec["class_name"] == "FeatureWrap" and isinstance(kwargs.get("size"), list):
                kwargs["size"] = tuple(kwargs["size"])
            df_in = datasets_loaded[spec["dataset"]]

            with self.subTest(r_parity=name):
                np_state = np.random.get_state()
                py_state = random.getstate()
                try:
                    if spec["global_seed"] is not None:
                        np.random.seed(spec["global_seed"])
                        random.seed(spec["global_seed"])
                    m = cls(**kwargs)
                    m.fit(df_in)
                    _ = m.fitted_state_
                    _ = m.intensity_bounds_
                finally:
                    np.random.set_state(np_state)
                    random.setstate(py_state)

                out_s = self.root / f"s_{name}"
                m.transform(df_in, str(out_s))
                out_r = _validate_safe_relpath(r_root, f"outputs/{name}")
                _assert_export_dir_parity(
                    self,
                    out_r,
                    out_s,
                    problem=spec["problem"],
                    expect_features_positions=spec["has_features_positions"],
                    label=f"ext_r_parity_{name}",
                )


class TestS8BoundedSnapshotComplexity(unittest.TestCase):
    """S8: Snapshot graph shape/element counts are invariant to N_train (zero O(N_train) containers)."""

    @staticmethod
    def _measure_snapshot_shapes(snap: dict) -> dict:
        summary = {}
        for k, v in snap.items():
            if isinstance(v, pd.DataFrame):
                summary[k] = ("DataFrame", v.shape, tuple(v.columns))
            elif isinstance(v, np.ndarray):
                summary[k] = ("ndarray", v.shape, str(v.dtype))
            elif isinstance(v, tuple):
                summary[k] = ("tuple", len(v))
            elif isinstance(v, dict):
                if k == "intensity_bounds" and "channels" in v:
                    summary[k] = (
                        "bounds_dict",
                        tuple((ch["channel_index"], len(ch["entity_ids"]), None if ch["bounds"] is None else len(ch["bounds"])) for ch in v["channels"]),
                    )
                else:
                    summary[k] = ("dict", tuple(sorted(v.keys())))
            else:
                summary[k] = ("scalar", type(v).__name__)
        return summary

    def test_s8_complexity_01_snapshot_shapes_invariant_to_n_train(self):
        df_u_small = _make_unsup_df(20, 6, seed=710)
        df_u_large = _make_unsup_df(200, 6, seed=711)
        df_cls_small = _make_cls_df(20, 6, seed=712)
        df_cls_large = _make_cls_df(200, 6, seed=713)

        for cls in ALL_TWELVE_ENCODERS:
            problem = "classification" if cls is SuperTML else "unsupervised"
            d_small = df_cls_small if problem == "classification" else df_u_small
            d_large = df_cls_large if problem == "classification" else df_u_large
            with self.subTest(encoder=cls.__name__):
                if cls is IGTD:
                    m_s = IGTD(problem="unsupervised", scale=[2, 3], fea_dist_method="Euclidean", max_step=4, val_step=2, random_seed=1)
                    m_l = IGTD(problem="unsupervised", scale=[2, 3], fea_dist_method="Euclidean", max_step=4, val_step=2, random_seed=1)
                    m_s.fit(d_small)
                    m_l.fit(d_large)
                elif cls is REFINED:
                    m_s = _make_fitted_refined_synth(columns=tuple(d_small.columns))
                    m_l = _make_fitted_refined_synth(columns=tuple(d_large.columns))
                else:
                    m_s = _build_default_instance(cls, problem=problem)
                    m_l = _build_default_instance(cls, problem=problem)
                    m_s.fit(d_small)
                    m_l.fit(d_large)

                shape_small = self._measure_snapshot_shapes(m_s.fitted_state_)
                shape_large = self._measure_snapshot_shapes(m_l.fitted_state_)
                self.assertEqual(shape_small, shape_large)
                # Ensure no array/DataFrame in snapshot has N_train=200 dimension
                for k, v in m_l.fitted_state_.items():
                    if isinstance(v, pd.DataFrame):
                        self.assertLess(len(v), 200, msg=f"{cls.__name__}.{k} scales with N_train")
                    elif isinstance(v, np.ndarray):
                        self.assertLess(v.size, 200, msg=f"{cls.__name__}.{k} scales with N_train")


if __name__ == "__main__":
    unittest.main()
