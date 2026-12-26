"""``target``: which column the twelve encoders predict (1.5.0, synthetic data only)."""

from __future__ import annotations

import inspect
import os
import pickle
import sys
import unittest
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import tree_bytes  # noqa: E402
from e4_support import (  # noqa: E402
    ALL_TWELVE, MAPPING, Base, make, np, outcome, refined_without_mpi, require_arial, samples,
    synthetic_frame,
)
from sklearn.preprocessing import MinMaxScaler  # noqa: E402
from TINTOlib.abstractImageMethod import AbstractImageMethod  # noqa: E402
from TINTOlib.barGraph import BarGraph  # noqa: E402
from TINTOlib.bie import BIE  # noqa: E402
from TINTOlib.clusters import Clusters  # noqa: E402
from TINTOlib.distanceMatrix import DistanceMatrix  # noqa: E402
from TINTOlib.featureWrap import FeatureWrap  # noqa: E402
from TINTOlib.mappingMethod import MappingMethod  # noqa: E402
from TINTOlib.paramImageMethod import ParamImageMethod  # noqa: E402
from TINTOlib.supertml import SuperTML  # noqa: E402

FEATURES = [f"f{i}" for i in range(8)]
LAST = FEATURES + ["label"]
FIRST = ["label"] + FEATURES
MIDDLE = FEATURES[:4] + ["label"] + FEATURES[4:]
# Column order -> selectors of the column "label".
PLACES = ((LAST, (8, -1, "label")), (FIRST, (0, -9, "label")), (MIDDLE, (4, -5, "label")))

# The twelve methods, and the variants whose fit reads the target. BIE is cBIE by default.
VARIANTS = [(cls.__name__, cls, {}) for cls in ALL_TWELVE]
VARIANTS += [("BIE original order", BIE, dict(correlated=False)),
             ("SuperTML-VF", SuperTML, dict(feature_importance=True))]


def data(rows=14, seed=301, problem="classification"):
    """Features and label, label last; other orders are taken with ``frame[[...]]``."""
    frame = synthetic_frame(rows, 8, seed, target=True)
    if problem == "regression":
        frame["label"] = np.random.default_rng(seed + 1).uniform(-2.0, 2.0, size=rows)
    return frame


class SpyTransformer:
    """Min-max scaling that records the columns of every table it receives."""

    def __init__(self):
        self.columns = []
        self.scaler = MinMaxScaler()

    def fit_transform(self, x):
        self.columns.append(list(x.columns))
        return self.scaler.fit_transform(x)

    def transform(self, x):
        self.columns.append(list(x.columns))
        return self.scaler.transform(x)


class TargetBase(Base):
    def setUp(self):
        super().setUp()
        patcher = refined_without_mpi()
        patcher.start()
        self.addCleanup(patcher.stop)

    def fit_transform(self, model, frame):
        out = self.folder()
        model.fit_transform(frame, str(out))
        return tree_bytes(out)

    def assert_fails_clean(self, error, pattern, call, frame):
        """``call(frame, folder)`` raises and leaves nothing on disk."""
        out = self.folder("rejected")
        with self.assertRaisesRegex(error, pattern):
            call(frame, str(out))
        self.assertFalse(os.path.lexists(out))


class PositionTests(TargetBase):
    def test_every_position_and_selector_gives_the_same_files(self):
        for problem in ("classification", "regression"):
            frame, probe = data(problem=problem), data(5, 311, problem)
            for name, cls, extra in VARIANTS:
                with self.subTest(method=name, problem=problem):
                    require_arial(self, cls)
                    settings = dict(problem=problem, format="both", **extra)
                    usual = make(cls, **settings)
                    reference = self.fit_transform(usual, frame[LAST])
                    probe_reference = tree_bytes(self.export(usual, probe[LAST]))
                    self.assertTrue(reference)
                    for order, selectors in PLACES:
                        for target in selectors:
                            with self.subTest(order=order.index("label"), target=target):
                                model = make(cls, target=target, **settings)
                                self.assertEqual(self.fit_transform(model, frame[order]), reference)
                        separate = make(cls, target="label", **settings)
                        separate.fit(frame[order])
                        self.assertEqual(tree_bytes(self.export(separate, frame[order])), reference)
                        self.assertEqual(tree_bytes(self.export(separate, probe[order])), probe_reference)

    def test_png_and_npy_alone(self):
        frame = data()
        for fmt in ("png", "npy"):
            for name, cls, extra in VARIANTS:
                with self.subTest(method=name, format=fmt):
                    require_arial(self, cls)
                    settings = dict(problem="classification", format=fmt, **extra)
                    self.assertEqual(
                        self.fit_transform(make(cls, target=4, **settings), frame[MIDDLE]),
                        self.fit_transform(make(cls, **settings), frame[LAST]))

    def test_supervised_alias(self):
        frame = data()
        results = [self.fit_transform(make(BIE, problem="supervised", **kwargs), frame[order])
                   for order, kwargs in ((LAST, {}), (FIRST, {"target": 0}))]
        self.assertEqual(results[0], results[1])

    def test_numpy_selectors_are_stored_as_python_values(self):
        for value, expected in ((np.int64(4), 4), (np.uint8(4), 4), (np.str_("label"), "label")):
            model = make(BarGraph, problem="classification", target=value)
            self.assertIs(type(model.target), type(expected))
            self.assertEqual(model.target, expected)
            self.assertEqual(self.fit_transform(model, data()[MIDDLE]),
                             self.fit_transform(make(BarGraph, problem="classification"), data()[LAST]))

    def test_the_transformer_never_receives_the_target(self):
        frame, probe = data(), data(5, 311)
        for cls in ALL_TWELVE:
            with self.subTest(cls=cls.__name__):
                require_arial(self, cls)
                if cls is Clusters:  # it has its own scaler instead of a transformer
                    model = make(cls, problem="classification", target="label")
                    model.fit(frame[MIDDLE])
                    self.assertEqual(model.scale.n_features_in_, len(FEATURES))
                    continue
                spy = SpyTransformer()
                model = make(cls, problem="classification", target=4, transformer=spy)
                model.fit(frame[MIDDLE])
                self.export(model, probe[MIDDLE])
                self.fit_transform(model, frame[MIDDLE])
                # One call each for fit, transform and fit_transform.
                self.assertEqual(spy.columns, [FEATURES] * 3)

    def test_integer_column_names(self):
        names = [30, 20, 10, 0, 1, 2, 3, 40, 8]  # position 3 is called 0; position 0 is called 30
        for cls in (BarGraph, DistanceMatrix, BIE):
            with self.subTest(cls=cls.__name__):
                frame = data()[["label"] + FEATURES]
                frame.columns = names
                model = make(cls, problem="classification", target=0)  # a position, not the name 0
                out = self.folder()
                model.fit_transform(frame, str(out))
                self.assertEqual(model._fit_target_label, 30)
                usual = self.folder()
                make(cls, problem="classification").fit_transform(data()[LAST], str(usual))
                self.assertEqual(samples(out), samples(usual))
                self.assert_fails_clean(ValueError, "'0' is not a column",
                                        make(cls, problem="classification", target="0").fit_transform, frame)

    def test_repeated_feature_names_work_as_before(self):
        frame = data()
        frame.columns = ["f0", "f0"] + FEATURES[2:] + ["label"]
        middle = [0, 1, 2, 3, 8, 4, 5, 6, 7]
        for name, cls, extra in VARIANTS:
            with self.subTest(method=name):
                require_arial(self, cls)
                settings = dict(problem="classification", **extra)
                if cls is not Clusters:  # scikit-learn may reject repeated names; test TINTOlib itself
                    settings["transformer"] = None
                usual = outcome(lambda: make(cls, **settings), frame.iloc[:, list(range(9))], self.folder())
                for target in (4, -5, "label"):
                    moved = outcome(lambda: make(cls, target=target, **settings), frame.iloc[:, middle],
                                    self.folder())
                    self.assertEqual(moved, usual)
                if cls in (BarGraph, DistanceMatrix) or extra == dict(correlated=False):
                    self.assertEqual(usual[0], "files")

    def test_the_users_frame_does_not_change(self):
        frame = data()[MIDDLE]
        before = frame.copy(deep=True)
        for cls in ALL_TWELVE:
            with self.subTest(cls=cls.__name__):
                require_arial(self, cls)
                model = make(cls, problem="classification", target="label")
                self.fit_transform(model, frame)
                self.export(model, frame)
                pd.testing.assert_frame_equal(frame, before)


class RejectionTests(TargetBase):
    def test_wrong_types(self):
        wrong = (True, np.bool_(False), 1.0, np.float64(0), None, ["label"], ("label",), b"label",
                 np.timedelta64(1, "D"))
        for cls in ALL_TWELVE:
            for problem in ("classification", "unsupervised"):
                for value in wrong:
                    with self.subTest(cls=cls.__name__, problem=problem, value=repr(value)):
                        with self.assertRaisesRegex(TypeError, "target must be"):
                            make(cls, problem=problem, target=value)

    def test_wrong_columns_leave_nothing_behind(self):
        frame = data()
        repeated = frame.copy()
        repeated.columns = FEATURES + ["f0"]
        cases = (
            (99, frame, "9 columns"), (9, frame, "9 columns"), (-10, frame, "9 columns"),
            ("missing", frame, "'missing' is not a column"), ("LABEL", frame, "'LABEL' is not a column"),
            (-1, repeated, "'f0', is repeated"), (0, repeated, "'f0', is repeated"),
            ("f0", repeated, "'f0', is repeated"),
            (-1, frame[["label"]], "at least one feature column"),
            ("label", frame[["label"]], "at least one feature column"),
        )
        for cls in ALL_TWELVE:
            for fmt in ("png", "both"):
                for target, table, pattern in cases:
                    with self.subTest(cls=cls.__name__, format=fmt, target=target, columns=table.shape[1]):
                        spy = SpyTransformer()
                        extra = {} if cls is Clusters else {"transformer": spy}
                        model = make(cls, problem="classification", format=fmt, target=target, **extra)
                        self.assert_fails_clean(ValueError, pattern, model.fit_transform, table)
                        with self.assertRaisesRegex(ValueError, pattern):
                            model.fit(table)
                        self.assertFalse(model._fitted)
                        self.assertEqual((model._fit_target, model._fit_target_label), (None, None))
                        self.assertEqual(spy.columns, [])

    def test_transform_checks_the_target_before_writing(self):
        frame = data()
        for cls in ALL_TWELVE:
            with self.subTest(cls=cls.__name__):
                require_arial(self, cls)
                model = make(cls, problem="classification", target="label")
                model.fit(frame)
                self.assert_fails_clean(ValueError, "'label' is not a column", model.transform,
                                        frame.rename(columns={"label": "other"}))


class FittedTargetTests(TargetBase):
    def fitted(self, cls, frame, **overrides):
        settings = dict(problem="classification")
        settings.update(overrides)
        model = make(cls, **settings)
        model.fit(frame)
        return model

    def test_label_renamed_or_moved_in_new_data(self):
        frame, probe = data(), data(5, 311)
        for cls in ALL_TWELVE:
            with self.subTest(cls=cls.__name__):
                require_arial(self, cls)
                by_name = self.fitted(cls, frame[LAST], target="label")
                reference = tree_bytes(self.export(by_name, probe[LAST]))
                self.assertEqual(tree_bytes(self.export(by_name, probe[FIRST])), reference)
                self.assertEqual(tree_bytes(self.export(by_name, probe[MIDDLE])), reference)
                by_position = self.fitted(cls, frame[LAST])
                renamed = probe[LAST].rename(columns={"label": "another name"})
                self.assertEqual(tree_bytes(self.export(by_position, renamed)), reference)

    def test_a_different_feature_is_rejected(self):
        frame, probe = data(), data(5, 311)
        for cls in ALL_TWELVE:
            with self.subTest(cls=cls.__name__):
                require_arial(self, cls)
                model = self.fitted(cls, frame[FIRST], target=0)
                # Position 0 is now a feature, so the label would be used as one.
                self.assert_fails_clean(ValueError, "", model.transform, probe[LAST])
                self.assert_fails_clean(ValueError, "", model.transform,
                                        probe[FIRST].rename(columns={"f3": "z3"}))
        with self.assertRaisesRegex(ValueError, "'label' was the target column of fit"):
            self.fitted(BarGraph, frame[FIRST], target=0).transform(probe[LAST], str(self.folder()))

    def test_changing_target_after_fit(self):
        frame = data()[MIDDLE]
        for cls in ALL_TWELVE:
            for fmt in ("png", "npy", "both"):
                with self.subTest(cls=cls.__name__, format=fmt):
                    require_arial(self, cls)
                    model = self.fitted(cls, frame, target=4, format=fmt)
                    reference = tree_bytes(self.export(model, frame))
                    model.target = "label"
                    self.assert_fails_clean(RuntimeError, "fitted with target=4", model.transform, frame)
                    model.fit(frame)
                    self.assertEqual((model._fit_target, model._fit_target_label), ("label", "label"))
                    self.assertEqual(tree_bytes(self.export(model, frame)), reference)

    def test_an_unknown_fitted_target_is_not_checked(self):
        frame = data()
        model = self.fitted(BarGraph, frame)
        reference = tree_bytes(self.export(model, frame))
        model._fit_target = None
        model.target = "label"
        self.assertEqual(tree_bytes(self.export(model, frame)), reference)
        for key in ("_fit_target", "_fit_target_label", "target"):
            del vars(model)[key]
        self.assertEqual(tree_bytes(self.export(model, frame)), reference)
        for key in ("_fit_target", "_fit_target_label", "target"):
            self.assertNotIn(key, vars(model))  # transform creates no attribute

    def test_save_load_and_refit(self):
        frame, probe = data()[MIDDLE], data(5, 311)[MIDDLE]
        for name, cls, extra in VARIANTS:
            for target in (4, "label"):
                with self.subTest(method=name, target=target):
                    require_arial(self, cls)
                    model = self.fitted(cls, frame, target=target, format="both", **extra)
                    reference = tree_bytes(self.export(model, probe))
                    path = self.root / "state.pkl"
                    model.saveHyperparameters(str(path))
                    receiver = make(cls, problem="classification", **extra)
                    receiver.loadHyperparameters(str(path))
                    self.assertEqual((receiver.target, receiver._fit_target, receiver._fit_target_label),
                                     (target, target, "label"))
                    self.assertEqual(tree_bytes(self.export(receiver, probe)), reference)
                    receiver.fit(frame)
                    self.assertEqual(tree_bytes(self.export(receiver, probe)), reference)

    def test_invalid_saved_target_does_not_change_the_receiver(self):
        frame = data()
        for cls in ALL_TWELVE:
            require_arial(self, cls)
            model = self.fitted(cls, frame)
            path = self.root / f"{cls.__name__}.pkl"
            model.saveHyperparameters(str(path))
            state = pickle.loads(path.read_bytes())
            for key, value in (("target", True), ("target", None), ("_fit_target", 1.5)):
                with self.subTest(cls=cls.__name__, key=key, value=value):
                    path.write_bytes(pickle.dumps(dict(state, **{key: value})))
                    receiver = make(cls, problem="regression", target="label")
                    before = dict(vars(receiver))
                    with self.assertRaisesRegex(ValueError, key):
                        receiver.loadHyperparameters(str(path))
                    self.assertEqual(set(vars(receiver)), set(before))
                    self.assertTrue(all(vars(receiver)[k] is v for k, v in before.items()))


class UnsupervisedTests(TargetBase):
    def test_target_is_ignored(self):
        frame = synthetic_frame(14, 8, 321)
        for cls in ALL_TWELVE:
            with self.subTest(cls=cls.__name__):
                require_arial(self, cls)
                reference = self.fit_transform(make(cls), frame)
                for target in (0, 99, "f3", "missing"):
                    model = make(cls, target=target)
                    self.assertEqual(self.fit_transform(model, frame), reference)
                    self.assertEqual((model._fit_target, model._fit_target_label), (None, None))
                    model.target = 1  # no refit is needed: it is not used
                    self.export(model, frame)


class CustomEncoder(AbstractImageMethod):
    """A minimal encoder written by a user; it forwards ``target`` only if it receives it."""

    def __init__(self, problem=None, **kwargs):
        super().__init__(problem=problem, verbose=False, **kwargs)

    def _fitAlg(self, x, y):
        self.seen = (list(x.columns), y.name)

    def _transformAlg(self, x, y):
        for i in range(x.shape[0]):
            self._save_image(x.values[i], y.iloc[i], i)

    def _img_to_file(self, image_matrix, file):
        Path(file).write_bytes(np.ascontiguousarray(image_matrix).tobytes())


class SignatureTests(TargetBase):
    def test_signatures(self):
        with_png_channels = MAPPING + (BIE, FeatureWrap, MappingMethod, ParamImageMethod)
        for cls in ALL_TWELVE + (AbstractImageMethod, MappingMethod, ParamImageMethod):
            with self.subTest(cls=cls.__name__):
                parameters = inspect.signature(cls.__init__).parameters
                names = list(parameters)
                self.assertEqual(names[-1], "target")
                self.assertEqual(parameters["target"].default, -1)
                self.assertIs(parameters["target"].kind, inspect.Parameter.KEYWORD_ONLY)
                self.assertEqual("png_channels" in names, cls in with_png_channels)
                if cls in with_png_channels:
                    self.assertEqual(names[-2], "png_channels")
                    self.assertIsNone(parameters["png_channels"].default)
                    self.assertIs(parameters["png_channels"].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_the_docstring_is_the_same_in_the_twelve_methods(self):
        blocks = set()
        for cls in ALL_TWELVE:
            lines = [line.strip() for line in inspect.getdoc(cls).splitlines()]
            start = lines.index("target : int or str, keyword-only, optional")
            blocks.add("\n".join(lines[start:start + 7]))
        self.assertEqual(len(blocks), 1)
        self.assertIn("requires fitting again.", blocks.pop())

    def test_custom_encoder(self):
        frame = data()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            usual, chosen = CustomEncoder(), CustomEncoder(target="label")
            self.assertEqual((usual.target, chosen.target), (-1, "label"))
            reference = self.fit_transform(usual, frame[LAST])
            self.assertEqual(self.fit_transform(chosen, frame[FIRST]), reference)
        self.assertEqual(chosen.seen, (FEATURES, "label"))


if __name__ == "__main__":
    unittest.main()
