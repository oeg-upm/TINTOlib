"""Synthetic attribution projection cases and independently computed oracles."""

import math
import pickle
import struct
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd

from TINTOlib.deepInsight import DeepInsight
from TINTOlib.fotomics import Fotomics
from TINTOlib.igtd import IGTD
from TINTOlib.refined import REFINED
from TINTOlib.tinto import TINTO


MASS = ("signed", "positive", "negative", "absolute")
FEATURE_COLUMNS = ("feature_index", "feature", "anchor_pixels", *MASS)
RESIDUAL_COLUMNS = ("category", "pixels", *MASS)
TI_ARGS = dict(pixels=2, algorithm="PCA", submatrix=True, blur=False, steps=0,
               amplification=0, distance=2, train_m=False, zoom=1, format="npy",
               verbose=False, relocate=None)
DI_ARGS = dict(image_dim=2, zoom=1, group_method="avg", relocate=None,
               format="npy", verbose=False)


def learned_mapping(labels, points):
    positions = np.array(points, dtype=np.int64)
    mapping = pd.DataFrame({
        "feature": pd.Series(list(labels), dtype=object),
        "row": positions[:, 0],
        "column": positions[:, 1],
    })
    return mapping, positions


def coord_reference(table):
    return {"columns": list(table.columns), "dtypes": list(map(str, table.dtypes)),
            "rows": [list(row) for row in table.itertuples(index=False, name=None)]}


class AttributionCases(unittest.TestCase):
    def __init__(self, methodName="runTest", *, work=None, baseline=None):
        super().__init__(methodName)
        self.work = Path(work) if work is not None else None
        self.baseline = Path(baseline) if baseline is not None else None
        self.events = []
        self.checked_criteria = []
        self.parity = None

    def setUp(self):
        if self.work is None:
            owner = TemporaryDirectory()
            self.addCleanup(owner.cleanup)
            self.work = Path(owner.name)

    def call(self, kind, name, fn, *args, **kwargs):
        try:
            value = fn(*args, **kwargs)
        except Exception as error:
            self.events.append(dict(kind=kind, name=name, outcome=type(error).__name__))
            raise
        self.events.append(dict(kind=kind, name=name, outcome="ok"))
        return value

    def criteria(self, *numbers):
        self.checked_criteria.extend(numbers)

    def construct(self, cls, **kw):
        return self.call("construct", cls.__name__, cls, **kw)

    def query(self, model, name, map_values, **kwargs):
        return self.call("projection_query", name, model.project_attributions, map_values, **kwargs)

    def project(self, model, name, values, *, space="logical", max_items=16, **kwargs):
        return self.query(model, name, np.array(values, dtype=np.float64),
                          space=space, max_items=max_items, **kwargs)

    def view(self, model, name, *args, **kwargs):
        if name == "coordinates_":
            return self.call("historical_query", name, lambda: model.coordinates_)
        return self.call("historical_query", name, getattr(model, name), *args, **kwargs)

    def ti(self, *, points=((0, 0), (0, 0), (1, 1)), **overrides):
        model = self.construct(TINTO, **(TI_ARGS | overrides))
        model._features_mapping, model.pos_pixel_caract = learned_mapping(("a", "b", "c"), points)
        model.m = np.zeros((2, 2))
        model._fitted = model._coord_layout_available = True
        return model

    def ig(self):
        model = self.construct(IGTD, scale=[2, 3], zoom=2, format="npy", verbose=False)
        model.coordinate = (np.array([0, 0, 0], dtype=np.int64), np.array([0, 1, 2], dtype=np.int64))
        model.index = np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int64)
        model.min_id = 1
        model._features_mapping, _ = learned_mapping(("a", "b", "c"), ((0, 2), (0, 0), (0, 1)))
        model._fitted = model._coord_layout_available = True
        return model

    def param_state(self, model, labels, points):
        model._features_mapping, model._features_positions = learned_mapping(labels, points)
        model._fitted = model._coord_layout_available = True
        return model

    def di(self, *, labels=("a", "b", "c", "d"), points=((1, 0), (1, 0), (1, 0), (0, 1)),
           **overrides):
        return self.param_state(self.construct(DeepInsight, **(DI_ARGS | overrides)), labels, points)

    def entries(self, frame, expected):
        self.assertEqual(len(frame), len(expected))
        for row, (positive, negative, count) in zip(frame.itertuples(index=False), expected):
            self.assertEqual(row.positive, float(positive))
            self.assertEqual(row.negative, float(negative))
            self.assertEqual(row.signed, float(positive - negative))
            self.assertEqual(row.absolute, float(positive + negative))
            self.assertEqual(getattr(row, "anchor_pixels", getattr(row, "pixels", None)), count)

    def closure(self, result, input_values):
        values = [Fraction(float(x)) for x in input_values]
        p = sum((x for x in values if x > 0), Fraction(0))
        n = -sum((x for x in values if x < 0), Fraction(0))
        exact = (p - n, p, n, p + n)
        bound = 0.0 if not p + n else max(4 * math.ulp(float(p + n)), 2 ** -50 * float(p + n))
        audit = result["diagnostics"]
        self.assertEqual(audit["closure_tolerance"], bound)
        for key, ideal in zip(MASS, exact):
            emitted = sum(Fraction(float(value))
                          for kind in ("features", "residual") for value in result[kind][key])
            error = ideal - emitted
            self.assertLessEqual(abs(error), Fraction(bound), key)
            self.assertEqual(audit["input"][key], float(ideal), key)
            self.assertEqual(audit["closure_error"][key], float(error), key)

    def schemas(self, result):
        self.assertEqual(tuple(result), ("features", "residual", "metadata", "diagnostics"))
        for table, columns, dtypes in (
            (result["features"], FEATURE_COLUMNS, ("int64", "object", "int64", *("float64",) * 4)),
            (result["residual"], RESIDUAL_COLUMNS, ("object", "int64", *("float64",) * 4)),
        ):
            self.assertEqual(tuple(table), columns)
            self.assertEqual(tuple(map(str, table.dtypes)), dtypes)
            self.assertTrue(table.index.equals(pd.RangeIndex(len(table))))
        self.assertEqual(result["residual"]["category"].tolist(), ["no_anchor", "ambiguous_anchor"])
        metadata = result["metadata"]
        self.assertEqual(tuple(metadata), (
            "schema_version", "encoder", "space", "layout", "logical_shape", "exported_shape",
            "heatmap_shape", "zoom", "collision", "encoder_collision_rule", "support",
            "attribution_source", "alignment_verified", "causal_attribution_guaranteed"))
        self.assertEqual((metadata["schema_version"], metadata["layout"], metadata["support"],
                          metadata["attribution_source"]), (1, "HW", "unblurred_anchor", "caller"))
        self.assertIs(metadata["alignment_verified"], False)
        self.assertIs(metadata["causal_attribution_guaranteed"], False)
        audit = result["diagnostics"]
        self.assertEqual(tuple(audit), (
            "input", "assigned", "unassigned", "closure_error", "closure_tolerance",
            "input_pixels", "anchor_pixels", "ambiguous_pixels", "assigned_pixels",
            "anchor_coverage", "assigned_geometry_coverage", "assigned_mass_coverage"))
        for key in ("input", "assigned", "unassigned", "closure_error"):
            self.assertEqual(tuple(audit[key]), MASS)
            self.assertTrue(all(type(v) is float for v in audit[key].values()))

    def test_AP01(self):
        model = self.ig()
        a = [[-2, 5, 0], [7, 0, 0]]
        logical = self.project(model, "logical", a, max_items=100)
        self.entries(logical["features"], [(0, 0, 1), (0, 2, 1), (5, 0, 1)])
        self.entries(logical["residual"], [(7, 0, 3), (0, 0, 0)])
        self.closure(logical, [-2, 5, 7])
        self.assertEqual(logical["features"]["feature"].tolist(), ["a", "b", "c"])
        self.assertEqual(logical["diagnostics"]["assigned_mass_coverage"], 0.5)
        self.criteria(1)
        raster = np.zeros((4, 6), dtype=np.float64)
        raster[:2, :2] = [[3, -1], [-2, 0]]
        raster[0, 2] = 5
        raster[2, 0] = 7
        out = self.query(model, "exported", raster, space="exported", max_items=100)
        self.entries(out["features"], [(0, 0, 4), (3, 3, 4), (5, 0, 4)])
        self.entries(out["residual"], [(7, 0, 12), (0, 0, 0)])
        for result in (logical, out):
            self.assertEqual(result["metadata"]["logical_shape"], (2, 3))
            self.assertEqual(result["metadata"]["exported_shape"], (4, 6))
            self.assertEqual(result["diagnostics"]["assigned_geometry_coverage"], 0.5)
        self.criteria(2)
        self.closure(out, [3, -1, -2, 5, 7])
        self.criteria(3)
        zero = self.project(model, "zero", [[-0.0, 0, 0], [0, 0, 0]], max_items=100)
        self.schemas(zero)
        self.assertIsNone(zero["diagnostics"]["assigned_mass_coverage"])
        self.assertEqual(zero["diagnostics"]["assigned_geometry_coverage"], 0.5)
        self.closure(zero, [0])
        self.assertEqual(math.copysign(1, zero["features"].loc[0, "signed"]), 1.0)
        self.criteria(4)
        for name, bad in (("transpose", np.array(a, dtype=float).T), ("wrong_space", raster)):
            with self.assertRaises(ValueError):
                self.query(model, name, bad, space="logical", max_items=100)
        self.criteria(5)

    def test_AP02(self):
        model = self.construct(REFINED, n_processors=2, zoom=1, format="npy", verbose=False)
        model._features_mapping, model.coords_MDS = learned_mapping(
            ("a", "b", "c"), ((0, 0), (1, 1), (1, 0)))
        model.gene_names_MDS = [0, 1, 2]
        model.map_in_int_MDS = np.array([[0, -1], [2, 1]], dtype=np.int64)
        model._fitted = model._coord_layout_available = True
        out = self.project(model, "hole", [[4, -7], [0, -3]])
        self.entries(out["residual"], [(0, 7, 1), (0, 0, 0)])
        self.criteria(1)
        self.entries(out["features"], [(4, 0, 1), (0, 3, 1), (0, 0, 1)])
        self.assertEqual(out["diagnostics"]["assigned_geometry_coverage"], 0.75)
        self.criteria(2)
        self.assertEqual(out["diagnostics"]["assigned_mass_coverage"], 0.5)
        self.closure(out, [4, -7, -3])
        self.criteria(3)

    def test_AP03(self):
        model = self.ti()
        values = [[-4, 0], [0, 2]]
        default = self.project(model, "legacy_residual", values)
        self.entries(default["features"], [(0, 0, 0), (0, 0, 0), (2, 0, 1)])
        self.entries(default["residual"], [(0, 0, 2), (0, 4, 1)])
        self.assertEqual(default["metadata"]["encoder_collision_rule"], "last_write_wins")
        self.criteria(1)
        uniform = self.project(model, "legacy_uniform", values, collision="uniform")
        self.entries(uniform["features"], [(0, 2, 1), (0, 2, 1), (2, 0, 1)])
        self.entries(uniform["residual"], [(0, 0, 2), (0, 0, 0)])
        self.criteria(2)
        for actual, count in ((default, 1), (uniform, 2)):
            self.assertEqual(actual["diagnostics"]["ambiguous_pixels"], 1)
            self.assertEqual(actual["diagnostics"]["assigned_pixels"], count)
            self.closure(actual, [-4, 2])
        self.criteria(3)
        active = self.ti(points=((0, 0), (0, 1), (1, 1)), option="mean", relocate="lsa")
        active._relocate_fit_mode = "lsa"
        out = self.project(active, "active_lsa", [[-4, 3], [0, 2]])
        self.entries(out["features"], [(0, 4, 1), (3, 0, 1), (2, 0, 1)])
        self.entries(out["residual"], [(0, 0, 1), (0, 0, 0)])
        self.assertEqual(out["metadata"]["encoder_collision_rule"], "none")
        audit = out["diagnostics"]
        self.assertEqual(tuple(audit["input"][k] for k in MASS), (1.0, 5.0, 4.0, 9.0))
        self.assertEqual(audit["anchor_coverage"], 0.75)
        self.assertEqual(audit["assigned_geometry_coverage"], 0.75)
        self.assertEqual(audit["ambiguous_pixels"], 0)
        active._relocate_fit_mode = "greedy"
        with self.assertRaisesRegex(RuntimeError, "does not match fitted mode"):
            self.project(active, "mode_mismatch", [[-4, 3], [0, 2]])
        self.criteria(4)

    def test_AP04(self):
        model = self.di()
        values = [[0, -3], [5, 0]]
        default = self.project(model, "avg_residual", values)
        self.entries(default["features"], [(0, 0, 0)] * 3 + [(0, 3, 1)])
        self.entries(default["residual"], [(0, 0, 2), (5, 0, 1)])
        self.criteria(1)
        uniform = self.project(model, "avg_uniform", values, collision="uniform")
        self.entries(uniform["features"], [(Fraction(5, 3), 0, 1)] * 3 + [(0, 3, 1)])
        self.entries(uniform["residual"], [(0, 0, 2), (0, 0, 0)])
        self.criteria(2)
        for result in (default, uniform):
            self.closure(result, [5, -3])
        self.criteria(3)

    def test_AP05(self):
        model = self.param_state(self.construct(Fotomics, **(DI_ARGS | {"group_method": "rev"})),
                                 ("a", "b", "c"), ((0, 1), (0, 1), (1, 0)))
        model._features_relevance = np.array([[1.0], [4.0], [2.0]])
        values = [[-3, 6], [1, 0]]
        default = self.project(model, "rev_residual", values)
        self.entries(default["features"], [(0, 0, 0), (0, 0, 0), (1, 0, 1)])
        self.entries(default["residual"], [(0, 3, 2), (6, 0, 1)])
        self.assertEqual(default["metadata"]["encoder_collision_rule"], "rev")
        self.criteria(1)
        uniform = self.project(model, "rev_uniform", values, collision="uniform")
        self.entries(uniform["features"], [(3, 0, 1), (3, 0, 1), (1, 0, 1)])
        self.criteria(2)
        self.entries(uniform["residual"], [(0, 3, 2), (0, 0, 0)])
        for result in (default, uniform):
            self.closure(result, [-3, 6, 1])
        self.criteria(3)

    def test_AP06(self):
        labels = (17, True, 17, ("x", 2), None, ["local", 2])
        model = self.di(image_dim=3, labels=labels, points=tuple(divmod(i, 3) for i in range(6)))
        values = np.array([[2, -3, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float64)
        before = self.call("inspect", "snapshot", lambda: (
            dict(model.__dict__), values.copy(), model._features_mapping.copy()))
        a = self.query(model, "first", values, space="logical", max_items=24)
        self.assertEqual(a["features"]["feature"].tolist(), list(labels))
        self.assertEqual([type(x) for x in a["features"]["feature"]], [type(x) for x in labels])
        self.criteria(1)
        self.schemas(a)
        self.assertEqual(a["features"]["feature_index"].tolist(), list(range(6)))
        self.entries(a["features"], [(2, 0, 1), (0, 3, 1), *[(0, 0, 1)] * 4])
        self.criteria(2)
        a["features"].at[5, "feature"].append("isolated")
        a["features"].at[0, "signed"] = 42
        a["residual"].at[0, "positive"] = 42
        a["metadata"]["zoom"] = 77
        b = self.query(model, "second", values, space="logical", max_items=24)

        def compare():
            self.assertEqual(b["features"].at[5, "feature"], ["local", 2])
            self.assertIsNot(b["features"].at[5, "feature"], a["features"].at[5, "feature"])
            self.assertEqual(b["features"].at[0, "signed"], 2.0)
            self.assertEqual(b["residual"].at[0, "positive"], 0.0)
            self.assertEqual(b["metadata"]["zoom"], 1)
            self.criteria(3)
            self.assertEqual(set(model.__dict__), set(before[0]))
            for attr, original in before[0].items():
                self.assertIs(model.__dict__[attr], original, attr)
            np.testing.assert_array_equal(values, before[1])
            pd.testing.assert_frame_equal(model._features_mapping, before[2])
            self.assertEqual(model._features_mapping.at[5, "feature"], ["local", 2])
            self.criteria(4)
        self.call("inspect", "compare", compare)

    def test_AP07(self):
        model = self.ti()
        a = np.array([[2, -1], [3, 4]], dtype=np.float64)
        path = self.work / "input.raw"
        raw = struct.pack("=dddd", 2, -1, 3, 4)
        self.call("fixture_write", path.name, path.write_bytes, raw)
        mapped = self.call("fixture_read", path.name, np.memmap, path, mode="r",
                           dtype=np.float64, shape=(2, 2))
        read_only = np.array(a, dtype=np.float32)
        read_only.flags.writeable = False
        for name, data in (
            ("reverse_view", a[::-1, ::-1]),
            ("immutable_bytes", np.ndarray((2, 2), dtype=np.float64, buffer=raw)),
            ("read_only_float32", read_only),
        ):
            out = self.query(model, name, data, space="logical", max_items=16)
            if name == "reverse_view":
                self.entries(out["features"], [(0, 0, 0), (0, 0, 0), (2, 0, 1)])
                self.entries(out["residual"], [(3, 1, 2), (4, 0, 1)])
            else:
                self.entries(out["features"], [(0, 0, 0), (0, 0, 0), (4, 0, 1)])
                self.entries(out["residual"], [(3, 1, 2), (2, 0, 1)])
        self.criteria(1, 2)

        class External:
            def __array__(self, *args, **kwargs):
                raise AssertionError("an external array protocol must not be called")

        nonnative = np.dtype(np.float64).newbyteorder("S")
        wrong = [
            ("float16", a.astype(np.float16)), ("bool", a.astype(bool)),
            ("complex", a.astype(np.complex128)), ("object", a.astype(object)),
            ("int64", np.full((2, 2), 2**53 + 1, dtype=np.int64)),
            ("non_native", a.astype(nonnative)),
        ]
        for name, data in wrong:
            with self.assertRaises(TypeError):
                self.query(model, name, data, space="logical", max_items=16)
        long = a.astype(np.longdouble)
        if long.dtype == np.dtype(np.float64) and long.dtype.isnative:
            result = self.query(model, "longdouble", long, space="logical", max_items=16)
            self.closure(result, [2, -1, 3, 4])
        else:
            with self.assertRaises(TypeError):
                self.query(model, "longdouble", long, space="logical", max_items=16)
        for name, data in (
            ("bytearray", np.ndarray((2, 2), dtype=np.float64, buffer=bytearray(raw))),
            ("memmap", mapped), ("memmap_view", np.asarray(mapped)), ("subclass", np.ma.array(a)),
            ("external", External()), ("path", str(path)),
        ):
            with self.assertRaises(TypeError):
                self.query(model, name, data, space="logical", max_items=16)
        self.criteria(3, 4)

    def test_AP08(self):
        model = self.ti(zoom=2)
        maximum = float(np.finfo(np.float64).max)
        raster = np.zeros((4, 4), dtype=np.float64)
        raster[2:, 2:] = [[2**55, 1], [-2**55, 0]]
        out = self.query(model, "mixed_scale", raster, space="exported", max_items=24)
        row = out["features"].iloc[2]
        self.assertEqual(tuple(row[k] for k in MASS), (1.0, 2**55, 2**55, 2**56))
        self.closure(out, [2**55, 1, -2**55])
        self.assertEqual(out["diagnostics"]["closure_error"]["positive"], 1.0)
        self.assertEqual(out["diagnostics"]["closure_error"]["absolute"], 1.0)
        self.criteria(1)
        raster[2:, 2:] = [[maximum, 0], [0, 0]]
        out = self.query(model, "max_finite", raster, space="exported", max_items=24)
        self.closure(out, [maximum])
        raster[2, 3] = -maximum
        with self.assertRaises(OverflowError):
            self.query(model, "absolute_overflow", raster, space="exported", max_items=24)
        self.criteria(2)
        for name, position, value in (("nan", (2, 2), np.nan), ("inf_hole", (0, 2), np.inf),
                                      ("neg_inf_collision", (0, 0), -np.inf)):
            raster.fill(0)
            raster[position] = value
            with self.assertRaises(ValueError):
                self.query(model, name, raster, space="exported", max_items=24)
        self.criteria(3)
        unit = math.ulp(0.0)
        raster.fill(0)
        raster[0, 0] = unit
        with self.assertRaisesRegex(ArithmeticError, "underflow"):
            self.query(model, "uniform_underflow", raster, space="exported",
                       max_items=24, collision="uniform")
        self.criteria(4)
        many = self.di(labels=tuple("f" + str(i) for i in range(11)), points=((0, 0),) * 11)
        exact = 6 * Fraction(unit)
        emitted = Fraction(float(exact / 11)) * 11
        self.assertEqual(emitted, 11 * Fraction(unit))
        self.assertEqual(exact - emitted, -5 * Fraction(unit))
        self.assertEqual(max(4 * math.ulp(float(exact)), 2 ** -50 * float(exact)), 4 * unit)
        with self.assertRaisesRegex(ArithmeticError, "conservation"):
            self.project(many, "uniform_closure", [[6 * unit, 0], [0, 0]], collision="uniform")
        self.criteria(5)

    def test_AP09(self):
        model = self.ti()
        good = np.zeros((2, 2), dtype=np.float64)
        self.query(model, "exact", good, space="logical", max_items=7)
        for name, limit in (("budget", 6), ("zero_budget", 0), ("policy_limit", 1_000_001),
                            ("bool_budget", True)):
            with self.assertRaises(TypeError if limit is True else ValueError):
                self.query(model, name, good, space="logical", max_items=limit)
        huge = np.broadcast_to(np.array(0.0), (1_000_001, 1))
        with self.assertRaises(ValueError):
            self.query(model, "huge_pixels", huge, space="logical", max_items=1_000_000)
        model.zoom = int(np.iinfo(np.intp).max) + 1
        with self.assertRaises(OverflowError):
            self.query(model, "zoom_overflow", good, space="logical", max_items=16)
        model.zoom = 1
        f = 16_385
        many = self.di(labels=tuple(range(f)), points=((0, 0),) * f)
        with self.assertRaises(ValueError):
            self.query(many, "features_limit", good, space="logical", max_items=20_000)
        self.criteria(1, 2)
        for name, shape in (("HWC", (2, 2, 1)), ("CHW", (1, 2, 2)), ("RGBA", (2, 2, 4))):
            with self.assertRaises(ValueError):
                self.query(model, name, np.zeros(shape), space="logical", max_items=16)
        for name, opts in (
            ("no_space", {}), ("weighted", {"space": "logical", "collision": "weighted"}),
            ("raw", {"space": "raw"}),
        ):
            with self.assertRaises(TypeError if name == "no_space" else ValueError):
                self.query(model, name, good, max_items=16, **opts)
        self.criteria(3, 4)
        original = model.pos_pixel_caract
        model.pos_pixel_caract = np.broadcast_to(np.array([0, 0], dtype=np.int64), (1_000_001, 2))
        try:
            with self.assertRaisesRegex(RuntimeError, "pos_pixel_caract.*shape"):
                self.query(model, "learned_header", good, space="logical", max_items=16)
        finally:
            model.pos_pixel_caract = original
        self.criteria(5)

    def test_AP10(self):
        model = self.ti()
        for name, updates in (
            ("active_blur", dict(blur=True, distance=1, steps=1, amplification=1, option="mean")),
            ("degenerate_blur", dict(blur=True, steps=0)),
            ("legacy_full", dict(submatrix=False)),
            ("t_sne", dict(algorithm="t-SNE")),
        ):
            saved = dict(model.__dict__)
            try:
                model.__dict__.update(updates)
                if not model.submatrix:
                    model._features_mapping, _ = learned_mapping(
                        ("a", "b", "c"), model.pos_pixel_caract[:, ::-1])
                with self.assertRaises(NotImplementedError):
                    self.project(model, name, [[1, 0], [0, 0]])
            finally:
                model.__dict__.clear()
                model.__dict__.update(saved)
        self.criteria(1, 2, 3)

    def test_AP11(self):
        options = dict(image_dim=4, algorithm_rd="PCA", assignment_method="bin", group_method="avg",
                       relocate="lsa", zoom=1, format="npy", random_seed=317, verbose=False,
                       problem="unsupervised")
        model = self.construct(DeepInsight, **options)
        train = pd.DataFrame([[0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1],
                              [1, 0, 1, 0], [0, 0, 0, 1], [1, 1, 1, 0]],
                             dtype=np.float64, columns=["a", "b", "c", "d"])
        raster = np.arange(1, 17, dtype=np.float64).reshape(4, 4)

        def projection(obj, name):
            return self.query(obj, name, raster, space="logical", max_items=32)

        def oracle(result, coords, labels):
            self.assertEqual(result["features"]["feature"].tolist(), labels)
            points = list(zip(coords["row"], coords["column"]))
            self.assertEqual(len(set(points)), 4)
            expected = [4 * r + c + 1 for r, c in points]
            self.entries(result["features"], [(x, 0, 1) for x in expected])
            self.entries(result["residual"], [(136 - sum(expected), 0, 12), (0, 0, 0)])
            self.assertEqual(result["diagnostics"]["assigned_geometry_coverage"], 0.25)
            self.closure(result, range(1, 17))

        with self.assertRaises(RuntimeError):
            projection(model, "prefit")
        self.call("fit", "first_fit", model.fit, train)
        first = projection(model, "after_fit")
        coords = self.view(model, "coordinates_")
        path = self.work / "roundtrip.pkl"
        self.call("save", path.name, model.saveHyperparameters, str(path))
        receiver = self.construct(DeepInsight, **options)
        self.call("load", path.name, receiver.loadHyperparameters, str(path))
        loaded = projection(receiver, "after_load")
        loaded_coords = self.view(receiver, "coordinates_")

        def compare_loaded():
            oracle(first, coords, ["a", "b", "c", "d"])
            self.criteria(1)
            oracle(loaded, loaded_coords, ["a", "b", "c", "d"])
            pd.testing.assert_frame_equal(first["features"], loaded["features"])
            pd.testing.assert_frame_equal(first["residual"], loaded["residual"])
            self.assertEqual(first["metadata"], loaded["metadata"])
            self.assertEqual(first["diagnostics"], loaded["diagnostics"])
            self.criteria(2)

        self.call("inspect", "fit_load_oracle", compare_loaded)
        with self.assertRaises(TypeError):
            self.call("fit", "bad_refit", receiver.fit, object())
        with self.assertRaises(RuntimeError):
            projection(receiver, "after_failed_refit")
        self.criteria(3)
        relabel = train.set_axis(["d′", "b′", "a′", "c′"], axis=1)
        self.call("fit", "new_fit", receiver.fit, relabel)
        refitted = projection(receiver, "after_new_fit")
        new_coords = self.view(receiver, "coordinates_")
        self.call("inspect", "refit_oracle", oracle, refitted, new_coords, list(relabel.columns))
        self.criteria(4)

    def test_AP12(self):
        mapping, positions = learned_mapping(("a", "b", "c", "d"),
                                             ((1, 0), (1, 0), (1, 0), (0, 1)))
        common = dict(_features_mapping=mapping, _features_positions=positions, zoom=1,
                      _image_dim=2, _group_method="avg", _fitted=True, format="npy")
        for i, name in enumerate(("complete", "incomplete", "vetoed"), 1):
            state = common.copy()
            if name == "incomplete":
                del state["_features_positions"]
            if name == "vetoed":
                state["_coord_layout_available"] = False
            path = self.work / (name + ".pkl")
            self.call("fixture_write", path.name, path.write_bytes, pickle.dumps(state))
            receiver = self.construct(DeepInsight, **DI_ARGS)
            self.call("load", path.name, receiver.loadHyperparameters, str(path))
            values = [[0, -3], [5, 0]]
            if name == "complete":
                out = self.project(receiver, name, values)
                self.entries(out["features"], [(0, 0, 0)] * 3 + [(0, 3, 1)])
                self.entries(out["residual"], [(0, 0, 2), (5, 0, 1)])
                self.closure(out, [5, -3])
            else:
                with self.assertRaisesRegex(RuntimeError, "incomplete, invalidated, or unavailable"):
                    self.project(receiver, name, values)
            self.criteria(i)

    def ap13_views(self, model):
        return (self.view(model, "coordinates_"),
                self.view(model, "get_pixel_features", 0, 0, space="exported"))

    def run_base_AP13(self):
        views = self.ap13_views(self.ig())
        evidence = self.call("inspect", "serialize_coord", lambda: list(map(coord_reference, views)))
        self.assertEqual(evidence[0]["rows"][1][:4], [1, "b", 0, 0])
        self.assertEqual(len(evidence[1]["rows"]), 1)
        path = self.work / "coord_reference.json"
        raw = (json.dumps(evidence, ensure_ascii=False, sort_keys=True) + "\n").encode()
        self.call("fixture_write", path.name, path.write_bytes, raw)
        self.parity = evidence
        self.criteria(1)

    def test_AP13(self):
        if self.baseline is None:
            self.skipTest("AP13 requires the separately authenticated BASE reference.")
        model = self.ig()
        reference = self.call("fixture_read", self.baseline.name, self.baseline.read_bytes)
        out = self.project(model, "focal_projection", [[-2, 5, 0], [7, 0, 0]])
        self.entries(out["features"], [(0, 0, 1), (0, 2, 1), (5, 0, 1)])
        self.entries(out["residual"], [(7, 0, 3), (0, 0, 0)])
        views = self.ap13_views(model)
        actual = self.call("inspect", "compare_coord", lambda: list(map(coord_reference, views)))
        self.assertEqual(actual, json.loads(reference))
        self.parity = actual
        self.criteria(1, 2)

    def test_AP14(self):
        from TINTOlib.barGraph import BarGraph
        from TINTOlib.bie import BIE
        from TINTOlib.clusters import Clusters
        from TINTOlib.combination import Combination
        from TINTOlib.distanceMatrix import DistanceMatrix
        from TINTOlib.featureWrap import FeatureWrap
        from TINTOlib.supertml import SuperTML

        class UnaccreditedDeepInsight(DeepInsight):
            pass

        model = self.construct(UnaccreditedDeepInsight, **DI_ARGS)
        with self.assertRaises(NotImplementedError):
            self.project(model, "unaccredited_subclass", [[0, 0], [0, 0]])
        self.criteria(1)

        def absent():
            for cls in (Clusters, DistanceMatrix, Combination, BIE, BarGraph, SuperTML, FeatureWrap):
                self.assertFalse(hasattr(cls, "project_attributions"), cls.__name__)
        self.call("inspect", "class_exclusions", absent)
        self.criteria(2)
