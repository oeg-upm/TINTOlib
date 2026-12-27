"""Warning when omitted relocation is not applied only for lack of pixels (1.5.0)."""

from __future__ import annotations

import pickle
import re
import sys
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import tree_bytes  # noqa: E402
from e4_support import Base, make, synthetic_frame  # noqa: E402
from TINTOlib.deepInsight import DeepInsight  # noqa: E402
from TINTOlib.fotomics import Fotomics  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

RELOCATE = (TINTO, DeepInsight, Fotomics)
SMALL = {"image_size": (3, 3)}  # 9 pixels for 10 features
MARK = "do not fit in"


def recorded(call, *args):
    """The relocation warnings of ``call``; other warnings are not of interest here."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(*args)
    return [w for w in caught if MARK in str(w.message)]


class RelocateWarningTests(Base):
    def setUp(self):
        super().setUp()
        self.frame = synthetic_frame(14, 10, 501)

    def assert_one(self, caught, model, size=(3, 3), example=4, features=10):
        self.assertEqual(len(caught), 1)
        warning = caught[0]
        self.assertIs(warning.category, UserWarning)
        self.assertEqual(Path(warning.filename).resolve(), Path(__file__).resolve())
        text = str(warning.message)
        self.assertEqual([int(n) for n in re.findall(r"\d+", text)],
                         [features, size[0] * size[1], *size, example, example])
        for piece in (type(model).__name__, "not relocated", "share a pixel", "larger image_size",
                      "relocate=None"):
            self.assertIn(piece, text)

    def test_one_warning_per_fit(self):
        for cls in RELOCATE:
            for problem in ("unsupervised", "classification", "regression"):
                with self.subTest(cls=cls.__name__, problem=problem):
                    frame = synthetic_frame(14, 10, 502, target=problem != "unsupervised")
                    model = make(cls, problem=problem, **SMALL)
                    self.assert_one(recorded(model.fit, frame), model)
                    self.assertIsNone(model.relocate)
                    self.assert_one(recorded(model.fit, frame), model)  # a second fit warns again
                    self.assertEqual(recorded(model.transform, frame, str(self.folder())), [])
                    other = make(cls, problem=problem, **SMALL)
                    self.assert_one(recorded(other.fit_transform, frame, str(self.folder())), other)

    def test_the_warning_points_to_the_calling_line(self):
        for cls in RELOCATE:
            with self.subTest(cls=cls.__name__):
                model = make(cls, **SMALL)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    line = sys._getframe().f_lineno + 1
                    model.fit(self.frame)
                    model.fit_transform(self.frame, str(self.folder()))
                caught = [w for w in caught if MARK in str(w.message)]
                self.assertEqual([w.lineno for w in caught], [line, line + 1])

    def test_numbers_of_a_rectangle(self):
        for cls in RELOCATE:
            for features, size, example in ((10, (2, 4), 4), (16, (3, 5), 4), (17, (4, 4), 5)):
                with self.subTest(cls=cls.__name__, features=features, size=size):
                    model = make(cls, image_size=size)
                    caught = recorded(model.fit, synthetic_frame(20, features, 503))
                    self.assert_one(caught, model, size, example, features)
                    # The suggested size is enough.
                    larger = make(cls, image_size=(example, example))
                    self.assertEqual(recorded(larger.fit, synthetic_frame(20, features, 503)), [])
                    self.assertEqual(larger.relocate, "lsa")

    def test_no_warning_when_the_features_fit(self):
        for cls in RELOCATE:
            for size in ((4, 4), (2, 5), "default"):
                with self.subTest(cls=cls.__name__, size=size):
                    model = make(cls, image_size=size)
                    self.assertEqual(recorded(model.fit, self.frame), [])
                    self.assertEqual(model.relocate, "lsa")

    def test_no_warning_when_something_else_prevents_it(self):
        cases = [(cls, {"relocate": None}) for cls in RELOCATE]
        cases += [(cls, {"algorithm_opt": "lsa"}) for cls in (DeepInsight, Fotomics)]
        cases += [
            (TINTO, {"submatrix": False}),
            (TINTO, {"algorithm": "t-SNE"}),
            (DeepInsight, {"algorithm_rd": "KPCA"}),
            (DeepInsight, {"algorithm_rd": "t-SNE"}),
        ]
        for cls, extra in cases:
            with self.subTest(cls=cls.__name__, **extra):
                # The t-SNE of TINTO has perplexity 50 and needs more features than that.
                tsne = extra.get("algorithm") == "t-SNE"
                frame = synthetic_frame(14, 60, 504) if tsne else self.frame
                model = make(cls, **SMALL, **extra)
                self.assertEqual(recorded(model.fit, frame), [])
                self.assertEqual(recorded(model.fit_transform, frame, str(self.folder())), [])

    def test_no_warning_with_a_fractional_blur_distance(self):
        # Relocation with blur needs an integer distance, also on a larger canvas.
        model = make(TINTO, blur=True, distance=0.3, **SMALL)
        self.assertEqual(recorded(model.fit, self.frame), [])

    def test_no_warning_after_assigning_relocate(self):
        for cls in RELOCATE:
            with self.subTest(cls=cls.__name__):
                model = make(cls, **SMALL)
                model.relocate = None  # explicit from now on
                self.assertEqual(recorded(model.fit, self.frame), [])

    def test_repeated_names(self):
        frame = self.frame.copy()
        frame.columns = ["f0", "f0"] + list(frame.columns[2:])
        # transformer=None: scikit-learn may reject repeated names before TINTOlib sees them.
        self.assertEqual(recorded(make(TINTO, transformer=None, **SMALL).fit, frame), [])
        for cls in (DeepInsight, Fotomics):  # they relocate repeated names, so only pixels are missing
            model = make(cls, transformer=None, **SMALL)
            self.assert_one(recorded(model.fit, frame), model)

    def test_relocate_metric_still_raises(self):
        for cls in RELOCATE:
            with self.subTest(cls=cls.__name__):
                model = make(cls, relocate_metric="euclidean", **SMALL)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with self.assertRaises(ValueError):
                        model.fit(self.frame)
                self.assertEqual([w for w in caught if MARK in str(w.message)], [])

    def test_states_saved_before_143(self):
        for cls in RELOCATE:
            with self.subTest(cls=cls.__name__):
                model = make(cls, relocate=None, **SMALL)
                model.fit(self.frame)
                path = self.root / "state.pkl"
                model.saveHyperparameters(str(path))
                state = pickle.loads(path.read_bytes())
                state.pop("_relocate_omitted", None)  # 1.4.2 did not record the omission
                path.write_bytes(pickle.dumps(state))
                receiver = make(cls, **SMALL)
                receiver.loadHyperparameters(str(path))
                self.assertEqual(recorded(receiver.fit, self.frame), [])

    def test_images_and_state_do_not_change(self):
        for cls in RELOCATE:
            with self.subTest(cls=cls.__name__):
                omitted, explicit = make(cls, **SMALL), make(cls, relocate=None, **SMALL)
                folders = [self.folder(), self.folder()]
                recorded(omitted.fit_transform, self.frame, str(folders[0]))
                recorded(explicit.fit_transform, self.frame, str(folders[1]))
                self.assertEqual(tree_bytes(folders[0]), tree_bytes(folders[1]))
                self.assertEqual(omitted.relocate, explicit.relocate)
                self.assertTrue(omitted._relocate_omitted)
                self.assertTrue(omitted.coordinates_.equals(explicit.coordinates_))


if __name__ == "__main__":
    unittest.main()
