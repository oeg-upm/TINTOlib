"""PARAM-VALID-01: integer parameters of BarGraph, DistanceMatrix, Combination and SuperTML."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import (  # noqa: E402
    CANDIDATE_DIR,
    arial_available,
    base_dir,
    run_in_tree,
    synthetic_frame,
    tree_bytes,
)

from TINTOlib.barGraph import BarGraph  # noqa: E402
from TINTOlib.combination import Combination  # noqa: E402
from TINTOlib.distanceMatrix import DistanceMatrix  # noqa: E402
from TINTOlib.supertml import SuperTML  # noqa: E402

# (class, constructor argument, stored attribute, smallest valid value)
PARAMETERS = (
    (BarGraph, "pixel_width", "pixel_width", 1),
    (BarGraph, "gap", "gap", 0),
    (BarGraph, "zoom", "zoom", 1),
    (DistanceMatrix, "zoom", "zoom", 1),
    (Combination, "zoom", "zoom", 1),
    (SuperTML, "pixels", "image_pixels", 1),
    (SuperTML, "font_size", "font_size", 1),
)
WRONG_TYPES = (True, False, np.bool_(True), 2.0, "2", None)

PARITY_CODE = """
from TINTOlib.barGraph import BarGraph
from TINTOlib.combination import Combination
from TINTOlib.distanceMatrix import DistanceMatrix
from TINTOlib.supertml import SuperTML
from e1_support import arial_available, synthetic_frame

out, frame = Path(sys.argv[2]), synthetic_frame(4, 6, 5)
BarGraph(problem="unsupervised", pixel_width=2, gap=1, zoom=2, format="both").fit_transform(frame, str(out / "bar"))
BarGraph(problem="unsupervised", gap=0).fit_transform(frame, str(out / "bar0"))
DistanceMatrix(problem="unsupervised", zoom=2, format="both").fit_transform(frame, str(out / "dm"))
Combination(problem="unsupervised", zoom=2, format="both").fit_transform(frame, str(out / "comb"))
if arial_available():
    SuperTML(problem="unsupervised", pixels=64, font_size=8, format="both").fit_transform(frame, str(out / "stml"))
"""


class ParameterValidationTests(unittest.TestCase):
    def test_wrong_types_raise_type_error_naming_the_parameter(self):
        for cls, argument, _attribute, _minimum in PARAMETERS:
            for value in WRONG_TYPES:
                with self.subTest(f"{cls.__name__}.{argument}={value!r}"):
                    with self.assertRaisesRegex(TypeError, argument):
                        cls(**{argument: value})

    def test_out_of_range_raises_value_error_naming_the_parameter(self):
        for cls, argument, _attribute, minimum in PARAMETERS:
            for value in (minimum - 1, -5):
                with self.subTest(f"{cls.__name__}.{argument}={value}"):
                    with self.assertRaisesRegex(ValueError, argument):
                        cls(**{argument: value})

    def test_numpy_integers_are_accepted_and_stored_as_int(self):
        for cls, argument, attribute, minimum in PARAMETERS:
            for value in (minimum, np.int64(3), np.uint8(3)):
                with self.subTest(f"{cls.__name__}.{argument}={value!r}"):
                    stored = getattr(cls(**{argument: value}), attribute)
                    self.assertIs(type(stored), int)
                    self.assertEqual(stored, int(value))

    def test_mutated_attribute_is_rejected_before_any_write_or_state_change(self):
        frame = synthetic_frame(4, 6, 5)
        with tempfile.TemporaryDirectory(prefix="e1-param-") as tmp:
            for cls, argument, attribute, minimum in PARAMETERS:
                for fmt in ("png", "npy", "both"):
                    for value, error in ((minimum - 1, ValueError), (True, TypeError)):
                        model = cls(problem="unsupervised", format=fmt)
                        model.fit(frame)
                        setattr(model, attribute, value)
                        before = dict(model.__dict__)
                        for method in ("transform", "fit_transform"):
                            out = Path(tmp) / f"{cls.__name__}-{argument}-{fmt}-{method}-{value}"
                            with self.subTest(out.name):
                                with self.assertRaisesRegex(error, argument):
                                    getattr(model, method)(frame, str(out))
                                self.assertFalse(out.exists())
                                self.assertTrue(model._fitted)
                                self.assertEqual(model.__dict__.keys(), before.keys())
                                for key, previous in before.items():
                                    self.assertIs(model.__dict__[key], previous, key)

    def test_valid_calls_give_the_same_bytes_as_base(self):
        with tempfile.TemporaryDirectory(prefix="e1-param-parity-") as tmp:
            outputs = {}
            for label, tree in (("base", base_dir()), ("candidate", CANDIDATE_DIR)):
                out = Path(tmp) / label
                out.mkdir()
                run_in_tree(tree, PARITY_CODE, [out], out)
                outputs[label] = tree_bytes(out)
            self.assertEqual(outputs["base"], outputs["candidate"])

    def test_supertml_parity_coverage(self):
        if not arial_available():
            self.skipTest("HOLD_COVERAGE: 'arial.ttf' not resolvable; SuperTML parity is unverified")


if __name__ == "__main__":
    unittest.main()
