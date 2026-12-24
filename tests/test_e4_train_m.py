"""TINTO train_m: default False, deprecated, and fixed for the full canvas (1.4.3)."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import run_in_tree  # noqa: E402
from e4_support import Base, base_142_dir, make, samples, synthetic_frame  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

FRAME = synthetic_frame(10, 6, 111)
NOTICE = "`train_m` is deprecated and will be removed in a future version; omit it."
BATCH = " `train_m=True` makes each image depend on the other samples of the batch."

BASE_CODE = """
from TINTOlib.tinto import TINTO
from e1_support import synthetic_frame

out = Path(sys.argv[2])
frame = synthetic_frame(10, 6, 111)
for blur in (False, True):
    model = TINTO(problem="unsupervised", pixels=8, blur=blur, submatrix=False, distance=0.3,
                  steps=2, format="npy", random_seed=1)
    model.fit(frame)
    model.transform(frame, str(out / ("blur" if blur else "plain")))
"""


def full_canvas(blur, **extra):
    return make(TINTO, image_size=(8, 8), blur=blur, submatrix=False, distance=0.3, steps=2,
                format="npy", **extra)


class TrainMTests(Base):
    def test_four_full_canvas_cases_against_1_4_2(self):
        base = self.folder("base")
        base.mkdir()
        run_in_tree(base_142_dir(), BASE_CODE, [base], base)
        for blur in (False, True):
            for label, extra in (("omitted", {}), ("true", {"train_m": True})):
                with self.subTest(blur=blur, train_m=label):
                    model = full_canvas(blur, **extra)
                    out = self.folder()
                    model.fit_transform(FRAME, str(out))
                    found, expected = samples(out), samples(base / ("blur" if blur else "plain"))
                    if blur and label == "omitted":
                        self.assertNotEqual(found, expected)  # the only intended change
                    else:
                        self.assertEqual(found, expected)

    def test_default_image_of_a_sample_does_not_depend_on_the_batch(self):
        for blur in (False, True):
            with self.subTest(blur=blur):
                model = full_canvas(blur)
                model.fit(FRAME)
                whole = samples(self.export(model, FRAME))
                for row in (0, 4):
                    alone = samples(self.export(model, FRAME.iloc[[row]]))
                    self.assertEqual(alone[(0, ".npy")], whole[(row, ".npy")])

    def test_verbose_full_canvas_exports_the_same_images(self):
        for blur in (True, False):
            with self.subTest(blur=blur):
                quiet, loud = full_canvas(blur), full_canvas(blur, verbose=True)
                expected_fit, expected, found_fit, found = (self.folder() for _ in range(4))
                quiet.fit_transform(FRAME, str(expected_fit))
                quiet.transform(FRAME, str(expected))
                console = io.StringIO()
                with contextlib.redirect_stdout(console), contextlib.redirect_stderr(console):
                    loud.fit_transform(FRAME, str(found_fit))
                    loud.transform(FRAME, str(found))
                self.assertIn(f"Created {len(FRAME)}/{len(FRAME)}", console.getvalue())
                self.assertEqual(samples(found_fit), samples(expected_fit))
                self.assertEqual(samples(found), samples(expected))

    def test_warnings(self):
        for kwargs, expected in (({}, []), ({"train_m": False}, [NOTICE]),
                                 ({"train_m": True}, [NOTICE + BATCH])):
            with self.subTest(kwargs=kwargs):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    TINTO(**kwargs)
                found = [w for w in caught if "train_m" in str(w.message)]
                self.assertEqual([str(w.message) for w in found], expected)
                for warning in found:
                    self.assertIs(warning.category, FutureWarning)
                    self.assertEqual(Path(warning.filename).name, Path(__file__).name)

    def test_invalid_call_emits_no_notice(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaises(ValueError):
                TINTO(train_m=True, relocate="bogus")
        self.assertEqual([w for w in caught if "train_m" in str(w.message)], [])

    def test_loading_a_saved_model_is_silent_and_keeps_the_value(self):
        model = full_canvas(True, train_m=True)
        model.fit(FRAME)
        path = self.root / "full.pkl"
        model.saveHyperparameters(str(path))
        receiver = full_canvas(True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            receiver.loadHyperparameters(str(path))
        self.assertEqual([w for w in caught if issubclass(w.category, FutureWarning)], [])
        self.assertIs(receiver.train_m, True)


if __name__ == "__main__":
    unittest.main()
