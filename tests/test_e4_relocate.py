"""relocate='lsa' as the default of TINTO, DeepInsight and Fotomics (1.4.3)."""

from __future__ import annotations

import importlib.util
import pickle
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import run_in_tree  # noqa: E402
from e4_support import (  # noqa: E402
    Base, base_142_dir, make, outcome, samples, synthetic_frame,
)
from TINTOlib.deepInsight import DeepInsight  # noqa: E402
from TINTOlib.fotomics import Fotomics  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

THREE = (TINTO, DeepInsight, Fotomics)
FRAME = synthetic_frame(12, 10, 101)

OLD_STATES = """
from TINTOlib.tinto import TINTO
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.fotomics import Fotomics
from e1_support import synthetic_frame

out = Path(sys.argv[2])
frame = synthetic_frame(12, 10, 101)
models = {
    "TINTO": TINTO(problem="unsupervised", pixels=6, format="npy", random_seed=1),
    "DeepInsight": DeepInsight(4, problem="unsupervised", format="npy", random_seed=1),
    "Fotomics": Fotomics(4, problem="unsupervised", format="npy", random_seed=1),
    "TINTO_lsa": TINTO(problem="unsupervised", pixels=6, format="npy", random_seed=1, relocate="lsa"),
}
for name, model in models.items():
    model.fit(frame)
    model.saveHyperparameters(str(out / (name + ".pkl")))
    model.transform(frame, str(out / name))
"""


def positions(model):
    coordinates = model.coordinates_
    return list(zip(coordinates["row"], coordinates["column"]))


class AdmittedTests(Base):
    def test_omitted_equals_explicit_lsa(self):
        for cls in THREE:
            for fmt in ("png", "npy", "both"):
                with self.subTest(cls=cls.__name__, format=fmt):
                    omitted, explicit = make(cls, format=fmt), make(cls, format=fmt, relocate="lsa")
                    self.assertIsNone(omitted.relocate)  # nothing decided before fit
                    a, b = self.folder("omitted"), self.folder("explicit")
                    omitted.fit_transform(FRAME, str(a))
                    explicit.fit_transform(FRAME, str(b))
                    self.assertEqual(omitted.relocate, "lsa")
                    self.assertEqual(positions(omitted), positions(explicit))
                    self.assertEqual(len(set(positions(omitted))), FRAME.shape[1])
                    self.assertEqual(samples(a), samples(b))
                    self.assertEqual((a / "features_positions.csv").read_bytes(),
                                     (b / "features_positions.csv").read_bytes())

    def test_fitted_state_reports_what_was_applied(self):
        model = make(TINTO)
        model.fit(FRAME)
        self.assertEqual(model.fitted_state_["relocate_fit_mode"], "lsa")


class FallbackTests(Base):
    """An omitted relocate behaves as None wherever relocation is not admissible."""

    def assert_same(self, cls, frame=FRAME, **kwargs):
        def build(**extra):
            return lambda: make(cls, format="both", **kwargs, **extra)

        omitted = outcome(build(), frame, self.folder("omitted"))
        explicit = outcome(build(relocate=None), frame, self.folder("none"))
        self.assertEqual(omitted, explicit)

    def test_tinto_configurations(self):
        for label, kwargs in (
            ("tsne", dict(algorithm="t-SNE")),
            ("full_canvas", dict(submatrix=False)),
            ("one_row", dict(image_size=(1, 16))),
            ("blur_distance_zero", dict(blur=True, distance=0)),
            ("blur_steps_zero", dict(blur=True, steps=0)),
        ):
            with self.subTest(label):
                self.assert_same(TINTO, **kwargs)

    def test_deepinsight_other_projection(self):
        self.assert_same(DeepInsight, algorithm_rd="KPCA", group_method="avg")

    def test_explicit_algorithm_opt(self):
        for cls in (DeepInsight, Fotomics):
            with self.subTest(cls=cls.__name__):
                self.assert_same(cls, algorithm_opt="lsa")

    def test_more_features_than_pixels(self):
        frame = synthetic_frame(12, 20, 102)
        for cls in THREE:
            with self.subTest(cls=cls.__name__):
                self.assert_same(cls, frame=frame, image_size=(4, 4))

    def test_duplicate_feature_names(self):
        frame = FRAME.copy()
        frame.columns = ["a", "a"] + list(frame.columns[2:])
        self.assert_same(TINTO, frame=frame, transformer=None)

    def test_one_feature_or_one_sample(self):
        for cls in THREE:
            with self.subTest(cls=cls.__name__, case="one_feature"):
                self.assert_same(cls, frame=FRAME.iloc[:, :1])
        # PCA needs two samples; Fotomics does not, so there it may relocate.
        for cls in (TINTO, DeepInsight):
            with self.subTest(cls=cls.__name__, case="one_sample"):
                self.assert_same(cls, frame=FRAME.iloc[:1])


class DecisionTests(Base):
    def test_every_fit_decides_again(self):
        for cls in THREE:
            with self.subTest(cls=cls.__name__):
                model = make(cls)
                model.fit(FRAME)
                self.assertEqual(model.relocate, "lsa")
                model.fit(synthetic_frame(12, 40, 103))
                self.assertIsNone(model.relocate)
                model.fit(FRAME)
                self.assertEqual(model.relocate, "lsa")
                model.transform(FRAME.iloc[:2], str(self.folder()))
                self.assertEqual(model.relocate, "lsa")

    def test_relocate_metric_without_relocate_asks_for_lsa(self):
        for cls in THREE:
            with self.subTest(cls=cls.__name__):
                omitted = make(cls, relocate_metric="manhattan", format="npy")
                explicit = make(cls, relocate_metric="manhattan", relocate="lsa", format="npy")
                self.assertEqual(omitted.relocate, "lsa")
                a, b = self.folder(), self.folder()
                omitted.fit_transform(FRAME, str(a))
                explicit.fit_transform(FRAME, str(b))
                self.assertEqual(samples(a), samples(b))

    def test_relocate_metric_is_never_ignored(self):
        with self.assertRaises(ValueError):
            make(TINTO, algorithm="t-SNE", relocate_metric="manhattan")
        for cls in THREE:
            with self.subTest(cls=cls.__name__):
                model = make(cls, relocate_metric="manhattan")
                with self.assertRaises(ValueError):
                    model.fit(synthetic_frame(12, 40, 103))

    def test_assigned_attribute_prevails(self):
        for cls in THREE:
            with self.subTest(cls=cls.__name__):
                model = make(cls)
                model.relocate = None
                model.fit(FRAME)
                self.assertIsNone(model.relocate)
                explicit = make(cls)
                explicit.relocate = "lsa"
                with self.assertRaises(ValueError):
                    explicit.fit(synthetic_frame(12, 40, 103))


class AssignedAfterConstructionTests(Base):
    PARAM = (DeepInsight, Fotomics)
    BUILDS = (("omitted", {}), ("None", {"relocate": None}), ("lsa", {"relocate": "lsa"}),
              ("greedy", {"relocate": "greedy"}), ("algorithm_opt", {"algorithm_opt": "greedy"}))
    FRAME = synthetic_frame(12, 10, 105)  # 10 features on 16 pixels, with collisions

    @staticmethod
    def state(model):
        return (model.relocate, model._algorithm_opt, model._relocate_omitted)

    def assert_same_images(self, model, direct):
        ours, theirs = self.folder("assigned"), self.folder("direct")
        model.fit_transform(self.FRAME, str(ours))
        direct.fit_transform(self.FRAME, str(theirs))
        self.assertEqual(self.state(model), self.state(direct))
        self.assertEqual(samples(ours), samples(theirs))

    def test_state_matches_direct_construction(self):
        for cls in self.PARAM:
            for built, kwargs in self.BUILDS:
                for value in (None, "lsa", "greedy"):
                    with self.subTest(cls=cls.__name__, built=built, assigned=value):
                        model = make(cls, **kwargs)
                        model.relocate = value
                        self.assertEqual(self.state(model), self.state(make(cls, relocate=value)))

    def test_images_match_direct_construction(self):
        for cls in self.PARAM:
            for built, kwargs in self.BUILDS:
                for value in (None, "lsa"):
                    with self.subTest(cls=cls.__name__, built=built, assigned=value):
                        model = make(cls, **kwargs)
                        model.relocate = value
                        self.assert_same_images(model, make(cls, relocate=value))

    def test_greedy_fit_matches_direct_construction(self):
        if importlib.util.find_spec("numba") is None:
            self.skipTest("HOLD_COVERAGE: numba not installed (greedy relocation)")
        for cls in self.PARAM:
            for built, kwargs in self.BUILDS:
                with self.subTest(cls=cls.__name__, built=built):
                    model = make(cls, **kwargs)
                    model.relocate = "greedy"
                    self.assert_same_images(model, make(cls, relocate="greedy"))


class StateTests(Base):
    def test_new_states_keep_omission_and_never_store_the_sentinel(self):
        for cls in THREE:
            with self.subTest(cls=cls.__name__):
                model = make(cls, format="npy")
                path = self.root / f"{cls.__name__}-unfitted.pkl"
                model.saveHyperparameters(str(path))
                self.assertNotIn(b"_OmittedRelocateType", path.read_bytes())
                model.fit(FRAME)
                path = self.root / f"{cls.__name__}-fitted.pkl"
                model.saveHyperparameters(str(path))
                self.assertNotIn(b"_OmittedRelocateType", path.read_bytes())
                receiver = make(cls, format="npy", relocate=None)
                receiver.loadHyperparameters(str(path))
                self.assertEqual(receiver.relocate, "lsa")
                a, b = self.export(model, FRAME), self.export(receiver, FRAME)
                self.assertEqual(samples(a), samples(b))
                receiver.fit(synthetic_frame(12, 40, 103))
                self.assertIsNone(receiver.relocate)

    def test_states_saved_by_1_4_2_keep_their_value(self):
        old = self.folder("states-142")
        old.mkdir()
        run_in_tree(base_142_dir(), OLD_STATES, [old], old)
        for name, cls, expected in (("TINTO", TINTO, None), ("DeepInsight", DeepInsight, None),
                                    ("Fotomics", Fotomics, None), ("TINTO_lsa", TINTO, "lsa")):
            with self.subTest(name):
                state = pickle.loads((old / f"{name}.pkl").read_bytes())
                self.assertNotIn("_relocate_omitted", state)
                receiver = make(cls, format="npy")
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    receiver.loadHyperparameters(str(old / f"{name}.pkl"))
                self.assertEqual([w for w in caught if issubclass(w.category, FutureWarning)], [])
                self.assertEqual(receiver.relocate, expected)
                self.assertEqual(samples(self.export(receiver, FRAME)), samples(old / name))
                receiver.fit(FRAME)
                self.assertEqual(receiver.relocate, expected)
                self.assertEqual(samples(self.export(receiver, FRAME)), samples(old / name))


if __name__ == "__main__":
    unittest.main()
