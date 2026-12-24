"""Focal COORD-API-02 cases. Run only through the separately authorized G2 roster."""

import builtins
from contextlib import ExitStack
import hashlib
import inspect
import itertools
import json
import math
from pathlib import Path
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib
import matplotlib.colors
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from PIL import Image

from TINTOlib.barGraph import BarGraph
from TINTOlib.bie import BIE
from TINTOlib.clusters import Clusters
from TINTOlib.combination import Combination
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.distanceMatrix import DistanceMatrix
from TINTOlib.featureWrap import FeatureWrap
from TINTOlib.fotomics import Fotomics
from TINTOlib.igtd import IGTD
from TINTOlib.refined import REFINED
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO
from TINTOlib.utils import coordinates, image_io


ANCHOR_COLUMNS = (
    "feature_index", "feature", "row", "column", "row_start", "row_end", "col_start", "col_end",
    "channel", "logical_height", "logical_width", "collision_group_size", "anchor_semantics",
)
PIXEL_COLUMNS = (
    "pixel_id", "row", "column", "raster_channel", "logical_row", "logical_column",
    "raster_value", "n_anchors", "correspondence",
)
FEATURE_COLUMNS = (
    "feature_index", "feature", "raw_value_observed", "effective_value_supplied", "encoder_relevance",
)
METADATA_KEYS = (
    "schema_version", "representation", "space", "channel_layout", "raster_channels", "region",
    "selected_channels", "logical_shape", "observed_shape", "zoom", "feature_relation",
    "image_layout_match", "image_sample_correspondence", "raw_source", "effective_source",
    "encoder_relevance_status",
)
NEW_VIEWS = (
    "feature_names_", "layout_statistics_", "get_feature_coordinates", "get_pixel_features",
    "get_image_mapping", "feature_relevance_",
)
LABELS = (17, "sal", ("grupo", 2))
POINTS = ((0, 1), (0, 1), (2, 2))
SEED = 23
# Authenticated own synthetic states written by the BASE runs that produced the parity references.
BASE_STATE_SHA256 = {
    "both": "a101e74ea237a4452d638e85c4169a8dda33e9b728318b8129e94c1ea5ad0201",
    "png": "721d868ba12b1fe2b3cd9b07489517f3ba64b65c9976e81e60eef9883663239f",
    "npy": "ead6a84d8dd4954c83c31b13aa52237a531e896ceedb36ae00acab8e0406ceae",
}
LAYOUT_STATE_KEYS = ("_features_positions", "_features_mapping")


def synthetic(n=12, f=5):
    rows = np.arange(n + 3, dtype=np.float64)[:, None]
    cols = np.arange(f, dtype=np.float64)[None, :]
    values = np.sin((rows + 1) * (cols + 1) / 7) + np.cos((rows + 2) * (cols + 2) / 11)
    values += rows / 17 + cols / 23
    data = pd.DataFrame(values, columns=[f"f{j}" for j in range(f)])
    return data.iloc[:n].copy(), data.iloc[n:].copy()


def tiny_raster():
    values = np.zeros((3, 3), dtype=np.float64)
    values[1, 0] = 7
    return values


def fitted_anchor(model, labels=LABELS, points=POINTS, weights=None):
    """Make an explicit synthetic renderer state; calls neither fit nor transform."""
    pos = np.asarray(points, dtype=np.int64)
    model._fitted = True
    model._build_features_mapping(list(labels), pos)
    if isinstance(model, TINTO):
        model.pos_pixel_caract = pos
        model.m = np.zeros((model.pixels, model.pixels), dtype=np.float64)
        model.m[pos[:, 0], pos[:, 1]] = 1
    else:
        model._features_positions = pos
        if weights is not None:
            model._features_relevance = np.asarray(weights, dtype=np.float64)[:, None]
            model._coord02_relevance_provenance = (1, model._relocate, model._group_method)
    return model


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _semantically_equal(left, right):
    """Type-preserving equality of two persisted state values."""
    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray):
        if left.dtype != right.dtype or left.shape != right.shape:
            return False
        if left.dtype.hasobject:
            return _semantically_equal(left.tolist(), right.tolist())
        return left.tobytes() == right.tobytes()
    if isinstance(left, pd.DataFrame):
        try:
            assert_frame_equal(left, right, check_exact=True)
        except AssertionError:
            return False
        return True
    if type(left) is dict:
        return list(left) == list(right) and all(_semantically_equal(left[k], right[k]) for k in left)
    if type(left) in (list, tuple):
        return len(left) == len(right) and all(map(_semantically_equal, left, right))
    if left is None or type(left) in (bool, int, str):
        return left == right
    return pickle.dumps(left, protocol=4) == pickle.dumps(right, protocol=4)


def _relevance_optima(anchors, weights, dim):
    """All minimum-cost layouts (Minkowski p=3) keeping one maximal feature on every occupied pixel."""
    occupied = sorted(set(anchors))
    groups = [[i for i, anchor in enumerate(anchors) if anchor == pixel] for pixel in occupied]
    keepers = [[i for i in group if weights[i] == max(weights[j] for j in group)] for group in groups]
    free = [(r, c) for r in range(dim) for c in range(dim) if (r, c) not in occupied]
    candidates = []
    for kept in itertools.product(*keepers):
        losers = [i for i in range(len(anchors)) if i not in kept]
        for cells in itertools.permutations(free, len(losers)):
            layout = list(anchors)
            for index, cell in zip(losers, cells):
                layout[index] = cell
            cost = sum(
                w * (abs(a[0] - p[0]) ** 3 + abs(a[1] - p[1]) ** 3) ** (1.0 / 3.0)
                for a, p, w in zip(anchors, layout, weights)
            )
            candidates.append((cost, tuple(layout)))
    best = min(cost for cost, _ in candidates)
    return {layout for cost, layout in candidates if math.isclose(cost, best, rel_tol=1e-12, abs_tol=1e-12)}


class Operations:
    """Capture actual public invocations, including failing calls."""

    def __init__(self):
        self.events = []

    def call(self, operation, function, *args, **kwargs):
        target = args[1] if function is getattr else function.__name__
        record = {"operation": operation, "target": target, "outcome": "interrupted"}
        self.events.append(record)
        try:
            result = function(*args, **kwargs)
        except BaseException as error:
            record["outcome"] = "raised"
            record["exception"] = type(error).__name__
            raise
        record["outcome"] = "returned"
        return result


class CoordApi02Cases(unittest.TestCase):
    def __init__(self, methodName="runTest", *, work=None, baseline=None):
        super().__init__(methodName)
        self.work = work
        self.baseline = baseline
        self.ops = Operations()
        self.observations = {}
        self.historical_states = {}
        self.final_coordinates = {}

    def model(self, cls, **kw):
        kw.setdefault("problem", "unsupervised")
        if cls in (TINTO, DeepInsight, Fotomics, IGTD, REFINED):
            kw.setdefault("transformer", None)
            kw.setdefault("random_seed", SEED)
        if cls in (TINTO, DeepInsight, Fotomics):
            kw.setdefault("relocate", None)
        if cls is TINTO:
            kw.setdefault("pixels", 3)
        if cls in (DeepInsight, Fotomics):
            kw.setdefault("image_dim", 3)
        return self.ops.call("constructor", cls, **kw)

    def state(self, cls=TINTO, *, labels=LABELS, points=POINTS, weights=None, **kw):
        return fitted_anchor(self.model(cls, **kw), labels, points, weights)

    def view(self, model, key):
        return self.ops.call("query", getattr, model, key)

    def query(self, model, key, *args, **kw):
        return self.ops.call("query", getattr(model, key), *args, **kw)

    def image(self, model, image=None, **kw):
        kw.setdefault("representation", "native_scalar")
        kw.setdefault("space", "logical")
        kw.setdefault("max_rows", 80)
        return self.query(model, "get_image_mapping", tiny_raster() if image is None else image, **kw)

    def fixture(self, name, data):
        path = self.work / name
        self.ops.call("fixture_writes", path.write_bytes, pickle.dumps(data))
        return path

    def load(self, model, path):
        original = image_io._load_hyperparameters_dict
        with patch.object(image_io, "_load_hyperparameters_dict",
                          side_effect=lambda *a, **k: self.ops.call("fixture_reads", original, *a, **k)):
            return self.ops.call("load", model.loadHyperparameters, path)

    def absent(self, cls, name):
        self.assertIsNone(self.ops.call("inspect", inspect.getattr_static, cls, name, None), name)

    def test_001(self):
        tinto, di = self.model(TINTO), self.model(DeepInsight)
        calls = (
            lambda: self.view(tinto, "feature_names_"),
            lambda: self.view(tinto, "layout_statistics_"),
            lambda: self.query(tinto, "get_feature_coordinates", 17),
            lambda: self.query(tinto, "get_pixel_features", 0, 0),
            lambda: self.image(tinto),
            lambda: self.view(di, "feature_relevance_"),
        )
        with patch.object(tinto, "_build_features_mapping") as unexpected:
            for call in calls:
                with self.assertRaises(RuntimeError):
                    call()
            unexpected.assert_not_called()

    def test_002(self):
        rec = self.state(DeepInsight, group_method="rev", weights=(1, 2, 3))
        base = dict(rec.__dict__)
        absent = dict(base)
        absent.pop("_features_mapping")
        veto = dict(base, _coord_layout_available=False)
        for i, state in enumerate((absent, veto)):
            self.load(rec, self.fixture(f"incomplete_{i}.pkl", state))
            for call in (lambda: self.view(rec, "feature_names_"), lambda: self.image(rec),
                         lambda: self.view(rec, "feature_relevance_")):
                with self.assertRaises(RuntimeError):
                    call()

    def test_003(self):
        train, _ = synthetic(n=8)
        models = [self.state(DeepInsight, group_method="rev", weights=(1, 2, 3), format="both")
                  for _ in range(2)]
        fake = SimpleNamespace(fit_transform=lambda x: (_ for _ in ()).throw(RuntimeError("transformer fixture")))
        models[0].transformer = fake
        with self.assertRaisesRegex(RuntimeError, "transformer fixture"):
            self.ops.call("fit", models[0].fit, train)
        output = self.work / "rollback"
        sentinel = self.work / "unrelated.txt"
        self.ops.call("fixture_writes", sentinel.write_bytes, b"preserve")
        writer = image_io._npy_writer
        writers = []

        def injected(array):
            if writers:
                raise RuntimeError("second writer fixture")
            writers.append(True)
            return writer(array)

        with patch.object(image_io, "_npy_writer", side_effect=injected) as failure:
            with self.assertRaisesRegex(RuntimeError, "second writer fixture"):
                self.ops.call("fit_transform", models[1].fit_transform, train, output)
            self.assertEqual(failure.call_count, 2)
        self.assertEqual(self.ops.call("fixture_reads", sentinel.read_bytes), b"preserve")
        self.assertEqual([x.name for x in output.rglob("*") if x.is_file()], [])
        self.observations["rollback"] = {"npy_writer_calls": failure.call_count, "remaining_exports": 0,
                                         "sentinel_sha256": _digest(b"preserve")}
        for model in models:
            for key in ("feature_names_", "feature_relevance_"):
                with self.assertRaises(RuntimeError):
                    self.view(model, key)

    def test_004(self):
        model = self.state()
        self.assertEqual(self.view(model, "feature_names_"), LABELS)
        self.assertEqual(self.view(model, "feature_names_"), LABELS)
        row = self.query(model, "get_feature_coordinates", 17)
        self.assertEqual(tuple(row.columns), ANCHOR_COLUMNS)
        row.at[0, "row"] = 20
        self.assertEqual(self.query(model, "get_feature_coordinates", 17).at[0, "row"], 0)

    def test_005(self):
        labels = (17, 1, True, 1.0, 17, ("x", 2))
        points = tuple(divmod(i, 3) for i in range(len(labels)))
        model = self.state(labels=labels, points=points)
        lookup = lambda value, **kw: self.query(model, "get_feature_coordinates", value, **kw)
        with self.assertRaises(ValueError):
            lookup(17)
        for value, index in ((1, 1), (True, 2), (1.0, 3), (("x", 2), 5)):
            self.assertEqual(lookup(value).at[0, "feature_index"], index)
        self.assertEqual(lookup(np.int64(4), by="index").at[0, "feature"], 17)
        with self.assertRaises(KeyError):
            lookup("1")
        with self.assertRaises(TypeError):
            lookup(object())
        wide = np.longdouble(1) + np.finfo(np.longdouble).eps
        if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
            with self.assertRaises(TypeError):
                lookup(wide)
        else:
            with self.assertRaises(KeyError):
                lookup(wide)
        model._features_mapping.at[0, "feature"] = float("inf")
        self.assertEqual(lookup(0, by="index").at[0, "feature"], float("inf"))
        self.assertEqual(self.view(model, "feature_names_")[0], float("inf"))

    def test_006(self):
        colliding = self.state()
        unique = self.state(DeepInsight, points=((0, 1), (1, 0), (2, 2)))
        for model, u in ((colliding, 2), (unique, 3)):
            stat = self.view(model, "layout_statistics_")
            self.assertEqual(tuple(stat.values()), (3, u, 9, 3-u, u/9, 9-u, 3-u, 2*(3-u), 4-u))
            self.assertTrue(all(type(v) in (int, float) for v in stat.values()))
        unique._features_mapping = unique._features_mapping.iloc[:0]
        with self.assertRaises(RuntimeError):
            self.view(unique, "layout_statistics_")

    def test_007(self):
        model = self.state(zoom=2)
        query = lambda *a, **k: self.query(model, "get_pixel_features", *a, **k)
        logical = query(0, 1)
        self.assertEqual(logical["feature_index"].tolist(), [0, 1])
        assert_frame_equal(logical, query(1, 3, space="exported"))
        assert_frame_equal(logical.iloc[:0].reset_index(drop=True), query(0, 4, space="exported"))
        self.assertEqual(query(5, 5, space="exported")["feature_index"].tolist(), [2])
        with self.assertRaises(IndexError):
            query(6, 5, space="exported")

    def test_008(self):
        model = self.state()
        cases = (
            (TypeError, "get_pixel_features", (True, 0), {}),
            (TypeError, "get_pixel_features", (1.0, 0), {}),
            (IndexError, "get_pixel_features", (-1, 0), {}),
            (TypeError, "get_pixel_features", ("1", 0), {}),
            (IndexError, "get_pixel_features", (0, 3), {}),
            (ValueError, "get_pixel_features", (0, 0), {"space": "png"}),
            (TypeError, "get_feature_coordinates", (np.bool_(True),), {"by": "index"}),
            (TypeError, "get_feature_coordinates", (1.0,), {"by": "index"}),
            (IndexError, "get_feature_coordinates", (3,), {"by": "index"}),
        )
        for error, method, args, kw in cases:
            with self.assertRaises(error):
                self.query(model, method, *args, **kw)

    def test_009(self):
        train, _ = synthetic()
        model = self.model(DeepInsight, group_method="rev")
        with patch.object(model, "_compute_relevance", wraps=model._compute_relevance) as spy:
            self.ops.call("fit", model.fit, train)
            initial = self.view(model, "feature_relevance_")
            self.assertEqual(initial["feature"].tolist(), train.columns.tolist())
            centered = train.to_numpy() - train.to_numpy().mean(axis=0)
            _, _, vectors = np.linalg.svd(centered, full_matrices=False)
            raw = np.abs(vectors[0])
            want = 1 + (raw - raw.min()) / (raw.max() - raw.min())
            np.testing.assert_allclose(initial["encoder_relevance"], want, atol=1e-12, rtol=0)
            before_marker = model._coord02_relevance_provenance
            before_vector = model._features_relevance
            with self.assertRaises(TypeError):
                self.ops.call("transform", model.transform, pd.DataFrame({"f0": ["invalid"]}),
                              self.work / "failed_transform")
            self.assertEqual(model._coord02_relevance_provenance, before_marker)
            self.assertIs(model._features_relevance, before_vector)
            initial.at[0, "encoder_relevance"] = -1
            self.assertGreater(self.view(model, "feature_relevance_").at[0, "encoder_relevance"], 0)
            model._group_method = "avg"
            self.assertIsNone(self.view(model, "feature_relevance_"))
            self.ops.call("fit", model.fit, train.iloc[:, ::-1])
            self.assertIsNotNone(model._features_relevance)
            self.assertIsNone(self.view(model, "feature_relevance_"))
            self.assertEqual(spy.call_count, 1)

    def test_010(self):
        train, _ = synthetic()
        model = self.model(Fotomics, relocate="lsa", outliers=False)
        self.ops.call("fit", model.fit, train)
        fresh = self.view(model, "feature_relevance_")
        np.testing.assert_allclose(fresh["encoder_relevance"], np.linalg.norm(model._features_coord, axis=1) + 1,
                                   atol=1e-12, rtol=0)
        new_file = self.work / "fitted_new.pkl"
        self.ops.call("save", model.saveHyperparameters, new_file)
        legacy = dict(model.__dict__)
        legacy.pop("_coord02_relevance_provenance")
        legacy["_relocate"] = None
        old_file = self.fixture("fitted_legacy.pkl", legacy)
        rec = self.state(Fotomics, image_dim=4, group_method="rev", weights=(4, 5, 6))
        self.load(rec, old_file)
        self.assertIsNone(self.view(rec, "feature_relevance_"))
        self.load(rec, new_file)
        assert_frame_equal(fresh, self.view(rec, "feature_relevance_"))
        self.assertEqual(self.view(rec, "feature_relevance_")["feature"].tolist(), train.columns.tolist())

    def test_011(self):
        rec = self.state(DeepInsight, relocate="lsa", weights=(1, 2, 3))
        marked = dict(rec.__dict__)
        incomplete = dict(marked)
        incomplete.pop("_features_relevance")
        self.load(rec, self.fixture("missing_vector.pkl", incomplete))
        self.assertIsNone(self.view(rec, "feature_relevance_"))
        invalid = (
            dict(marked, _coord02_relevance_provenance=(True, "lsa", "avg")),
            dict(marked, _coord02_relevance_provenance=(1, "greedy", "avg")),
            dict(marked, _features_relevance=np.ones((3, 1), dtype=bool)),
        )
        for i, state in enumerate(invalid):
            self.load(rec, self.fixture(f"uncertified_{i}.pkl", state))
            self.assertIsNone(self.view(rec, "feature_relevance_"))
        proper = self.fixture("candidate_fixture.pkl", marked)
        self.load(rec, proper)
        rec._features_relevance = np.ones(3)
        with self.assertRaises(RuntimeError):
            self.view(rec, "feature_relevance_")

        def crash_after_overlay(*args, **kwargs):
            self.assertEqual(rec._coord02_relevance_provenance, (1, "lsa", "avg"))
            raise RuntimeError("controlled late overlay failure")

        with patch.object(coordinates, "check_persisted_coord_flag", side_effect=crash_after_overlay):
            with self.assertRaisesRegex(RuntimeError, "controlled late overlay failure"):
                self.load(rec, proper)
        self.assertIsNone(self.view(rec, "feature_relevance_"))
        for cls in (TINTO, IGTD, REFINED, DeepInsight, Fotomics):
            self.absent(cls, "embedding_coordinates_")

    def test_012(self):
        tinto = self.state()
        di = self.state(DeepInsight, group_method="rev", weights=(1, 2, 3))
        image = tiny_raster()
        image_before = image.copy()
        models = (tinto, di)
        snapshots = [dict(model.__dict__) for model in models]
        with ExitStack() as stack:
            spies = [
                stack.enter_context(patch.object(cls, method, side_effect=AssertionError(method)))
                for cls in (TINTO, DeepInsight)
                for method in ("fit", "fit_transform", "transform", "_fitAlg", "_transformAlg", "_save_image")
            ]
            spies.append(stack.enter_context(patch.object(builtins, "open", side_effect=AssertionError("query I/O"))))
            for model in models:
                self.view(model, "feature_names_")
                self.view(model, "layout_statistics_")
                self.query(model, "get_feature_coordinates", 17)
                self.query(model, "get_pixel_features", 0, 1)
                self.image(model, image)
            self.view(di, "feature_relevance_")
            for spy in spies:
                spy.assert_not_called()
            self.observations["blocked_effect_calls"] = [spy.call_count for spy in spies]
        for model, snapshot in zip(models, snapshots):
            self.assertEqual(set(model.__dict__), set(snapshot))
            self.assertTrue(all(model.__dict__[k] is v for k, v in snapshot.items()))
        np.testing.assert_array_equal(image, image_before)

    def test_013(self):
        model = self.state(DeepInsight, group_method="rev", weights=(1, 2, 3))
        result = self.image(model, max_rows=15)
        self.assertEqual(tuple(result), ("pixels", "anchors", "features", "metadata"))
        pixels, anchors, features = (result[k] for k in ("pixels", "anchors", "features"))
        self.assertEqual(tuple(pixels.columns), PIXEL_COLUMNS)
        self.assertEqual(tuple(anchors.columns), ANCHOR_COLUMNS)
        self.assertEqual(tuple(features.columns), FEATURE_COLUMNS)
        self.assertEqual(tuple(result["metadata"]), METADATA_KEYS)
        self.assertEqual((len(pixels), len(anchors), len(features)), (9, 3, 3))
        self.assertEqual(pixels["pixel_id"].tolist(), list(range(9)))
        self.assertEqual((pixels.at[1, "raster_value"], pixels.at[1, "n_anchors"]), (0, 2))
        self.assertEqual((pixels.at[3, "raster_value"], pixels.at[3, "n_anchors"]), (7, 0))
        self.assertEqual(tuple(map(str, pixels.dtypes)), ("int64",)*6 + ("float64", "Int64", "object"))
        self.assertEqual(tuple(map(str, features.dtypes)), ("int64", "object", "object", "Float64", "Float64"))
        for frame in (pixels, anchors, features):
            self.assertIsInstance(frame.index, pd.RangeIndex)
        self.assertEqual(result["metadata"], dict(zip(METADATA_KEYS, (
            1, "native_scalar", "logical", "HW", ("scalar",), (0, 3, 0, 3), (0,), (3, 3),
            (3, 3), 1, "logical_anchor_membership", "shape_dtype_only", "sample_absent",
            "absent", "absent", "available",
        ))))
        self.assertEqual(features["encoder_relevance"].tolist(), [1., 2., 3.])
        self.assertTrue(features["raw_value_observed"].isna().all())
        self.assertTrue(features["effective_value_supplied"].isna().all())
        self.assertEqual(result["metadata"]["image_sample_correspondence"], "sample_absent")

    def test_014(self):
        model = self.state(DeepInsight, group_method="rev", weights=(2, 3, 4))
        labels = pd.Index(LABELS, dtype=object, tupleize_cols=False)
        raw = pd.Series([7, "a", pd.NA], index=labels, dtype=object)
        effective = pd.Series([2, 0, -1], index=labels, dtype=object)
        with patch.object(model, "transform", side_effect=AssertionError("query transformed")) as spy:
            result = self.image(model, sample=raw, effective_sample=effective)
            effective_only = self.image(model, effective_sample=effective)
            undeclared = self.image(model)
            spy.assert_not_called()
        values = result["features"]
        self.assertEqual(values["raw_value_observed"].tolist(), [7, "a", pd.NA])
        self.assertEqual(values["effective_value_supplied"].tolist(), [2., 0., -1.])
        self.assertEqual(values["encoder_relevance"].tolist(), [2., 3., 4.])
        assert_frame_equal(result["pixels"], effective_only["pixels"])
        assert_frame_equal(result["pixels"], undeclared["pixels"])
        self.assertTrue(undeclared["features"]["effective_value_supplied"].isna().all())
        self.assertEqual(result["metadata"]["image_sample_correspondence"], "unverified")
        self.assertEqual(result["metadata"]["raw_source"], "caller_supplied")
        self.assertEqual(effective_only["metadata"]["raw_source"], "absent")
        self.assertEqual(effective_only["metadata"]["effective_source"], "caller_supplied")
        values.at[0, "raw_value_observed"] = -1
        self.assertEqual(raw.iloc[0], 7)
        self.assertEqual(result["pixels"].at[1, "raster_value"], 0)

    def test_015(self):
        model = self.state()
        index = pd.Index(LABELS, dtype=object, tupleize_cols=False)
        declared = lambda values: pd.Series(values, index=index, dtype=object)
        normal = declared([True, 2**53 + 1, None])
        result = self.image(model, sample=normal)
        self.assertIs(result["features"].at[0, "raw_value_observed"], True)
        self.assertEqual(result["features"].at[1, "raw_value_observed"], 2**53+1)
        self.assertTrue(pd.isna(result["features"].at[2, "raw_value_observed"]))
        bad = (
            (ValueError, {"sample": normal.iloc[::-1]}),
            (ValueError, {"sample": pd.concat([normal.iloc[:2], normal.iloc[:1]])}),
            (ValueError, {"sample": normal.iloc[:2]}),
            (ValueError, {"sample": pd.concat([normal, normal.iloc[:1]])}),
            (ValueError, {"sample": normal.set_axis([17., "sal", ("grupo", 2)])}),
            (TypeError, {"sample": [1, 2, 3]}),
            (TypeError, {"sample": normal.to_frame()}),
            (TypeError, {"sample": declared([[], 2, 3])}),
            (ValueError, {"effective_sample": declared([np.inf, 2, 3])}),
            (ValueError, {"effective_sample": declared([2**53 + 1, 2, 3])}),
            (TypeError, {"effective_sample": declared([True, 2, 3])}),
        )
        for error, kw in bad:
            with self.assertRaises(error):
                self.image(model, **kw)
        coerced_model = self.state(labels=(1, 2., 3))
        coerced_model._features_mapping["feature"] = pd.Series([1, 2., 3], dtype=object)
        coerced = pd.Series([1, 2, 3], index=[1, 2., 3])
        self.assertEqual(coerced.index.dtype.kind, "f")
        with self.assertRaises(ValueError):
            self.image(coerced_model, sample=coerced)
        self.assertEqual(normal.iloc[1], 2**53 + 1)

    def test_016(self):
        model = self.state(zoom=2)
        rgba = np.tile(np.array([10, 20, 30, 40], dtype=np.uint8), (6, 6, 1))
        rgba[0, 3, 1] = 21
        rgb = rgba[:, :, :3]
        kw = {"representation": "decoded_png8", "space": "exported", "region": (0, 2, 2, 4)}
        red = self.image(model, rgb, channel=1, **kw)
        all_channels = self.image(model, rgba, **kw)
        alpha = self.image(model, rgba, channel=3, **kw)
        self.assertEqual(red["pixels"]["pixel_id"].tolist(), [7, 10, 25, 28])
        self.assertEqual(red["pixels"]["raster_value"].dtype, np.dtype("uint8"))
        self.assertEqual(all_channels["pixels"]["pixel_id"].tolist(), list(range(8, 16)) + list(range(32, 40)))
        self.assertEqual(all_channels["pixels"]["n_anchors"].isna().tolist(),
                         [False, False, False, True] * 4)
        self.assertEqual(all_channels["anchors"]["feature_index"].tolist(), [0, 1])
        self.assertEqual(all_channels["anchors"]["row_start"].tolist(), [0, 0])
        self.assertEqual(all_channels["anchors"]["col_end"].tolist(), [4, 4])
        self.assertEqual(alpha["pixels"]["correspondence"].tolist(), ["nonrepresentational_alpha"] * 4)
        self.assertTrue(alpha["pixels"]["n_anchors"].isna().all())
        assert_frame_equal(alpha["anchors"], all_channels["anchors"].iloc[:0].reset_index(drop=True))
        self.assertEqual(len(alpha["features"]), 3)

    def test_017(self):
        model = self.model(IGTD, scale=[2, 3], zoom=2)
        points = np.asarray(((0, 1), (0, 2), (0, 0), (1, 1), (1, 0)))
        model.coordinate = (np.array([0, 0, 0, 1, 1]), np.array([0, 1, 2, 0, 1]))
        model.index, model.min_id = np.array([[2, 0, 1, 4, 3]]), 0
        model._fitted = True
        model._build_features_mapping(list("abcde"), points)
        expected = np.arange(24, dtype=np.float64).reshape(4, 6)
        result = self.image(model, expected, space="exported", region=(1, 4, 3, 6))
        self.assertEqual(result["metadata"]["logical_shape"], (2, 3))
        self.assertEqual(result["anchors"]["feature_index"].tolist(), [0, 1, 3])
        self.assertEqual(result["anchors"]["col_start"].tolist(), [2, 4, 2])
        self.assertEqual(result["pixels"]["pixel_id"].tolist(), [9, 10, 11, 15, 16, 17, 21, 22, 23])
        with self.assertRaises(ValueError):
            self.image(model, expected)
        row = self.query(model, "get_pixel_features", 1, 2)
        self.assertTrue(row.empty)
        self.assertEqual(self.query(model, "get_feature_coordinates", "d").at[0, "row"], 1)

    def test_018(self):
        model = self.model(REFINED)
        model._fitted = True
        model.coords_MDS = np.array([[0, 0], [1, 1], [1, 0]])
        model.gene_names_MDS = [0, 1, 2]
        model.map_in_int_MDS = np.array([[0, -1], [2, 1]])
        model._build_features_mapping(list("abc"), model.coords_MDS)
        with patch.object(model, "_fitAlg", side_effect=AssertionError("solver")) as solver:
            result = self.image(model, np.zeros((2, 2), dtype=np.float64))
            self.assertEqual(self.view(model, "feature_names_"), tuple("abc"))
            self.assertEqual(self.query(model, "get_feature_coordinates", 1, by="index").at[0, "row"], 1)
            solver.assert_not_called()
        self.assertEqual(result["anchors"]["feature"].tolist(), list("abc"))
        self.assertEqual(result["pixels"]["n_anchors"].tolist(), [1, 0, 1, 1])

    def test_019(self):
        from TINTOlib.utils._coord_queries import ImageQuery

        model = self.state()
        huge = self.state(zoom=2**62)
        with patch.object(coordinates, "build_mapping_coordinates_and_metadata",
                          wraps=coordinates.build_mapping_coordinates_and_metadata) as build:
            with patch.object(ImageQuery, "_pixels", side_effect=AssertionError("premature allocation")) as alloc:
                with self.assertRaises(ValueError):
                    self.image(model, max_rows=8)
                build.assert_not_called()
                with self.assertRaises(ValueError):
                    self.image(model, max_rows=14)
                self.assertEqual(build.call_count, 1)
                for error, kw in (
                    (ValueError, {"region": (0, 0, 0, 1)}),
                    (IndexError, {"channel": 1}),
                    (TypeError, {"max_rows": False}),
                    (ValueError, {"space": "other"}),
                ):
                    with self.assertRaises(error):
                        self.image(model, **kw)
                with self.assertRaises(OverflowError):
                    self.image(huge, space="exported")
                with self.assertRaises(TypeError):
                    self.image(model, self.work / "must_not_open.png")
                self.assertEqual(build.call_count, 1)
                alloc.assert_not_called()
            self.assertEqual(len(self.image(model, max_rows=15)["pixels"]), 9)
            self.assertEqual(build.call_count, 2)
            self.observations["budget"] = {"payload_builds": build.call_count,
                                           "rejected_output_allocations": alloc.call_count,
                                           "exact_budget": 15}

    def test_020(self):
        model = self.state()
        png = {"representation": "decoded_png8", "space": "exported"}
        path = self.work / "external.bin"
        self.ops.call("fixture_writes", path.write_bytes, bytes(72))
        mapped = np.memmap(path, dtype=np.float64, mode="r", shape=(3, 3))
        nd_view = np.asarray(mapped)
        try:
            for error, array, kw in (
                (ValueError, np.zeros((3, 3), dtype=np.float32), {}),
                (ValueError, np.zeros((3, 3), dtype=np.uint8), png),
                (ValueError, np.zeros((4, 3, 3), dtype=np.uint8), png),
                (ValueError, np.zeros((3, 3), dtype=object), {}),
                (TypeError, np.ma.masked_array(tiny_raster()), {}),
                (TypeError, np.ndarray((3, 3), dtype=np.float64, buffer=bytearray(72)), {}),
                (TypeError, mapped, {}),
                (TypeError, nd_view, {}),
            ):
                with self.assertRaises(error):
                    self.image(model, array, **kw)
        finally:
            del nd_view
            mapped._mmap.close()
        array = np.frombuffer(bytes(72), dtype=np.float64).reshape(3, 3)
        self.assertEqual(len(self.image(model, array)["pixels"]), 9)
        base = tiny_raster()
        base[2, 2] = np.nan
        noncontiguous = base[::-1, ::-1]
        with self.assertRaises(ValueError):
            self.image(model, noncontiguous)
        result = self.image(model, noncontiguous, region=(1, 3, 1, 3))
        self.assertEqual(result["pixels"]["raster_value"].tolist(), [0, 7, 0, 0])

    def test_021(self):
        mono = self.model(Clusters, algorithm="kmeans")
        mix = self.model(Clusters, algorithm="mixMethod", ensamMethod=["kmeans", "gaussianMix"])
        mono.model = SimpleNamespace(cluster_centers_=np.zeros((3, 3)))
        mono.minmax = SimpleNamespace(n_features_in_=3)
        mono.ordenClusters = np.arange(3)
        mix.modelList = [mono.model, SimpleNamespace(means_=np.zeros((3, 3)))]
        mix.minmaxList = [mono.minmax, mono.minmax]
        for model in (mono, mix):
            model._fitted, model._coord_state_available = True, True
            model.scale = SimpleNamespace(n_features_in_=3)
        counts = []
        for model in (mono, mix):
            result = self.query(model, "get_entity_coordinates", include_padding=True,
                                include_empty_channels=True)
            counts.append(result["cell_status"].value_counts().to_dict())
            expected_cols = (
                "channel", "channel_name", "channel_algorithm", "cell_status",
                "slot_index", "row", "column", "row_start", "row_end", "col_start",
                "col_end", "entity_id", "entity_type", "score_semantics",
                "instance_relation", "train_row_position", "feature_index", "feature",
            )
            self.assertEqual(tuple(result.columns), expected_cols)
            self.assertEqual(str(result["feature_index"].dtype), "Int64")
            self.assertTrue(result["feature_index"].isna().all())
            self.assertTrue(all(v is None for v in result["feature"].tolist()))
        self.assertEqual(counts, [{"entity": 3, "padding": 1},
                                  {"entity": 6, "padding": 2, "empty_channel": 4}])
        for name in NEW_VIEWS:
            self.absent(Clusters, name)

    def test_022(self):
        cases = (
            (BarGraph, {}, {"bar_column_nominal"}, 3),
            (DistanceMatrix, {}, {"pair_row_axis", "pair_col_axis"}, 6),
            (Combination, {}, {"pair_row_axis", "pair_col_axis", "bar_column_nominal", "repeated_row"}, 12),
            (BIE, {"correlated": False, "precision": 32}, {"bit_row_ieee754_f32"}, 3),
            (BIE, {"correlated": True, "precision": 64}, {"bit_row_ieee754_f64"}, 3),
            (SuperTML, {"feature_importance": False}, {"nominal_text_cell"}, 3),
            (SuperTML, {"feature_importance": True}, None, None),
        )
        for cls, kw, roles, length in cases:
            model = self.model(cls, **kw)
            model._fitted, model._coord_state_available = True, True
            model._coord_feature_names = tuple("abc")
            if cls is BIE:
                model._coord_order_indices = np.array([2, 0, 1]) if kw["correlated"] else np.arange(3)
                model._BIE__columns_sorted = ["c", "a", "b"] if kw["correlated"] else []
            if cls is SuperTML:
                model.columns = 2
            if roles is None:
                with self.assertRaises(NotImplementedError):
                    self.query(model, "get_feature_regions")
            else:
                result = self.query(model, "get_feature_regions")
                self.assertEqual(set(result["role"]), roles)
                if cls is BIE:
                    self.assertEqual(result["feature_index"].tolist(),
                                     [2, 0, 1] if kw["correlated"] else [0, 1, 2])
                self.assertEqual(len(result), length)
        for cls in (BarGraph, DistanceMatrix, Combination, BIE, SuperTML, FeatureWrap):
            for name in NEW_VIEWS:
                self.absent(cls, name)
        self.absent(FeatureWrap, "get_feature_regions")

    def test_023(self):
        self._parity("023")

    def test_024(self):
        self._parity("024")

    def _parity(self, case):
        reference = json.loads(self.ops.call("fixture_reads", self.baseline.read_bytes))
        self.parity = run_parity(case, self.work, self, candidate=True)
        if self.parity == reference:
            self.observations["parity_route"] = {name: "exact" for name in reference}
            return
        self.assertEqual(sorted(self.parity), sorted(reference))
        routes = self.observations["parity_route"] = {}
        for fmt in sorted(reference):
            observed, expected = self.parity[fmt], reference[fmt]
            self.assertEqual(sorted(observed), sorted(expected), fmt)
            differing = sorted(key for key in expected if observed[key] != expected[key])
            if not differing:
                routes[fmt] = "exact"
                continue
            base_state = self._base_state(fmt)
            self.observations.setdefault("historical_state_sha256", {})[fmt] = {
                "base": expected["historical_state"], "candidate": observed["historical_state"],
            }
            state = self.historical_states[fmt]
            self.assertEqual(list(state), list(base_state), fmt)
            changed = [key for key in state if not _semantically_equal(state[key], base_state[key])]
            if differing == ["historical_state"]:
                # Same outputs, different serialization: every historical field must still be equal.
                self.assertEqual(changed, [], fmt)
                routes[fmt] = "serialization_only"
                continue
            # Only DeepInsight relocation may land on another optimum of the same problem.
            self.assertEqual(case, "023", f"{fmt}: {differing}")
            self.assertLessEqual(set(changed), set(LAYOUT_STATE_KEYS), fmt)
            self._assert_tie_between_optima(fmt, expected, observed, base_state)
            routes[fmt] = "tie_between_optima"

    def _base_state(self, fmt):
        raw = self.ops.call("fixture_reads", self.baseline.with_name(f"{fmt}.pkl").read_bytes)
        self.assertEqual(_digest(raw), BASE_STATE_SHA256[fmt])  # authenticate before unpickling
        return pickle.loads(raw)

    def _assert_tie_between_optima(self, fmt, expected, observed, base_state):
        train, holdout = synthetic()
        state = self.historical_states[fmt]
        self.assertEqual(observed["spatial_metadata"], expected["spatial_metadata"])
        self.assertEqual(sorted(observed["files"]), sorted(expected["files"]))
        for name in ("image_exports.csv", "unsupervised.csv"):
            self.assertEqual(observed["files"][name], expected["files"][name], name)

        anchor = self.model(DeepInsight, format=fmt, group_method="avg", png_clip=(0, 1))
        self.ops.call("fit", anchor.fit, train)
        anchors = [(int(r), int(c)) for r, c in anchor._features_positions]
        weights = [float(w) for w in np.asarray(base_state["_features_relevance"]).ravel()]
        layouts = {}
        for label, source in (("base", base_state), ("candidate", state)):
            layout = tuple((int(r), int(c)) for r, c in source["_features_positions"])
            mapping = source["_features_mapping"]
            self.assertEqual(mapping["feature"].tolist(), list(train.columns), label)
            self.assertEqual(tuple(zip(mapping["row"].tolist(), mapping["column"].tolist())), layout, label)
            layouts[label] = layout
        optima = _relevance_optima(anchors, weights, 3)
        self.assertGreater(len(optima), 1, "the optimum is unique, so exact parity was required")
        self.assertIn(layouts["base"], optima)
        self.assertIn(layouts["candidate"], optima)

        layout = layouts["candidate"]
        table = self.final_coordinates[fmt]
        self.assertEqual(tuple(zip(table["row"].tolist(), table["column"].tolist())), layout)
        folder = self.work / fmt
        positions = pd.read_csv(folder / "features_positions.csv")
        self.assertEqual(tuple(zip(positions["row"].tolist(), positions["column"].tolist())), layout)
        manifest = pd.read_csv(folder / "image_exports.csv")
        self.assertEqual(len(manifest), len(holdout))
        zoom = state["zoom"]
        for sample, npy_name, png_name in zip(holdout.to_numpy(), manifest["npy"], manifest["png"]):
            raster = np.zeros((3, 3), dtype=np.float64)
            for index, (row, column) in enumerate(layout):
                raster[row, column] = sample[index]
            raster = np.repeat(np.repeat(raster, zoom, axis=0), zoom, axis=1)
            array = np.load(folder / npy_name, allow_pickle=False)
            np.testing.assert_allclose(array, raster, rtol=0.0, atol=1e-12)
            colour = matplotlib.colormaps[state["cmap"]](matplotlib.colors.Normalize(vmin=0.0, vmax=1.0)(array),
                                                        bytes=True)
            with Image.open(folder / png_name) as image:
                np.testing.assert_array_equal(np.asarray(image), colour)


def run_parity(case, work, tests, *, candidate):
    import io

    from PIL import Image

    train, holdout = synthetic()
    if case == "023":
        recipes = ((DeepInsight, {"format": "both", "relocate": "lsa", "group_method": "avg",
                                 "relocate_metric": ("minkowski", 3), "png_clip": (0, 1)}),)
    elif case == "024":
        recipes = tuple((TINTO, {"format": fmt, "blur": False, "zoom": 2}) for fmt in ("png", "npy"))
    else:
        raise ValueError(case)
    out = {}
    for cls, kw in recipes:
        model = tests.model(cls, **kw)
        fmt = kw["format"]
        folder = work / fmt
        tests.ops.call("fit", model.fit, train)
        before = tests.view(model, "coordinates_")
        before_metadata = tests.view(model, "spatial_metadata_")
        names = tests.view(model, "feature_names_") if candidate else None
        tests.ops.call("transform", model.transform, holdout, folder)
        after = tests.view(model, "coordinates_")
        assert_frame_equal(before, after)
        after_metadata = tests.view(model, "spatial_metadata_")
        # TINTO with blur inactive can update historical blur parameters in transform.
        if case == "023" and before_metadata != after_metadata:
            raise AssertionError("transform changed DI layout metadata")
        if candidate:
            observed = tests.view(model, "feature_names_")
            if observed != tuple(train.columns) or names != observed:
                raise AssertionError("candidate feature domain changed")
            if fmt == "both":
                weights = tests.view(model, "feature_relevance_")
                if weights is None or tuple(weights["feature"]) != observed:
                    raise AssertionError("candidate marker failed")
        saved = work / (fmt + ".pkl")
        tests.ops.call("save", model.saveHyperparameters, saved)
        historical = pickle.loads(tests.ops.call("fixture_reads", saved.read_bytes))
        marker = historical.pop("_coord02_relevance_provenance", None) if candidate else None
        if case == "023" and candidate and marker != (1, "lsa", "avg"):
            raise AssertionError("unexpected marker in saved candidate")
        if candidate:
            # FITTED-STATE added one fit-time provenance field; without a transformer it must be None.
            # It is the only further key excluded from the historical projection.
            tests.assertIsNone(historical["transformer"])
            tests.assertIn("_fit_transformer_type", historical)
            tests.assertIsNone(historical.pop("_fit_transformer_type"))
            tests.historical_states[fmt] = historical
            tests.final_coordinates[fmt] = after
        files = {}
        queried = False
        for path in sorted(folder.rglob("*")):
            if path.is_dir() and not path.is_symlink():
                continue
            if path.is_symlink() or not path.is_file():
                raise AssertionError(f"unplanned native path: {path.name}")
            relative = path.relative_to(folder).as_posix()
            info = tests.ops.call("native_files", path.lstat)
            if info.st_nlink != 1:
                raise AssertionError(f"linked native path: {path.name}")
            raw = tests.ops.call("file_reads", path.read_bytes)
            if path.suffix == ".png":
                with Image.open(io.BytesIO(raw)) as decoded:
                    values = np.array(decoded, copy=True)
                    if candidate and case == "024" and not queried:
                        result = tests.image(model, values, representation="decoded_png8", space="exported",
                                             region=(0, 1, 0, 1), channel=0)
                        tests.assertEqual(result["pixels"].at[0, "raster_value"], values[0, 0, 0])
                        queried = True
                    files[relative] = [decoded.mode, list(values.shape), values.dtype.str, _digest(values.tobytes())]
            elif path.suffix in (".npy", ".csv"):
                files[relative] = _digest(raw)
                if path.suffix == ".npy" and candidate and case == "024" and not queried:
                    values = np.load(io.BytesIO(raw), allow_pickle=False)
                    result = tests.image(model, values, space="exported", region=(0, 1, 0, 1))
                    tests.assertEqual(result["pixels"].at[0, "raster_value"], values[0, 0])
                    queried = True
            else:
                raise AssertionError(f"unplanned native file: {relative}")
        suffixes = [Path(name).suffix for name in files]
        for ext, expected in ((".png", 3 if fmt in ("png", "both") else 0),
                              (".npy", 3 if fmt in ("npy", "both") else 0), (".csv", 3 if fmt == "both" else 2)):
            if suffixes.count(ext) != expected:
                raise AssertionError(f"native roster {fmt} {ext}: {suffixes}")
        out[fmt] = {
            "files": files,
            "coordinates": _digest(pickle.dumps({"table": after.to_dict("split"),
                                                   "dtypes": tuple(map(str, after.dtypes))}, protocol=4)),
            "spatial_metadata": _digest(pickle.dumps(after_metadata, protocol=4)),
            "historical_state": _digest(pickle.dumps(historical, protocol=4)),
        }
    return out

