"""STML-REPRO-01: local shuffle, omitted-text diagnostic and all-zero importances."""

from __future__ import annotations

import pickle
import random
import re
import sys
import tempfile
import unittest
import warnings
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

from TINTOlib.supertml import SuperTML  # noqa: E402

# argv: tree, out, problem, seed_global ("yes" reproduces the legacy documented recipe), render
FIT_CODE = """
import pickle
import numpy as np
from TINTOlib.supertml import SuperTML
from e1_support import synthetic_frame

out, problem = Path(sys.argv[2]), sys.argv[3]
frame = synthetic_frame(40, 6, 13, target=True)
if problem == "regression":
    frame["label"] = frame["f0"] * 3 + frame["f1"]
if sys.argv[4] == "yes":
    np.random.seed(7)
model = SuperTML(problem=problem, feature_importance=True, pixels=96, font_size=12, random_seed=7, format="npy")
model.fit(frame)
with open(out / "importances.pkl", "wb") as handle:
    pickle.dump(np.asarray(model.feature_importances), handle)
if sys.argv[5] == "yes":
    model.transform(frame.iloc[:4], str(out / "export"))
"""


def vf(problem="classification", **kwargs):
    kwargs.setdefault("random_seed", 7)
    return SuperTML(problem=problem, feature_importance=True, **kwargs)


class ImportanceReproducibilityTests(unittest.TestCase):
    def test_importances_ignore_and_preserve_global_random_state(self):
        frame = synthetic_frame(40, 6, 13, target=True)
        results = []
        for global_seed in (1, 2):
            np.random.seed(global_seed)
            random.seed(global_seed)
            np_before, py_before = np.random.get_state(), random.getstate()
            model = vf()
            model.fit(frame)
            np_after = np.random.get_state()
            self.assertEqual(np_before[0], np_after[0])
            np.testing.assert_array_equal(np_before[1], np_after[1])
            self.assertEqual(np_before[2:], np_after[2:])
            self.assertEqual(py_before, random.getstate())
            results.append(model.feature_importances)
        np.testing.assert_array_equal(results[0], results[1])

    def compare_with_seeded_base(self, problem, render):
        with tempfile.TemporaryDirectory(prefix="e1-stml-") as tmp:
            found = {}
            for label, tree, seeded in (
                ("base", base_dir(), "yes"),
                ("candidate", CANDIDATE_DIR, "no"),
            ):
                out = Path(tmp) / label
                out.mkdir()
                run_in_tree(tree, FIT_CODE, [out, problem, seeded, "yes" if render else "no"], out)
                with open(out / "importances.pkl", "rb") as handle:
                    found[label] = (pickle.load(handle), tree_bytes(out / "export"))
            np.testing.assert_array_equal(found["base"][0], found["candidate"][0])
            self.assertEqual(found["base"][1], found["candidate"][1])

    def test_same_order_as_seeded_base_classification(self):
        self.compare_with_seeded_base("classification", render=False)

    def test_same_order_as_seeded_base_regression(self):
        self.compare_with_seeded_base("regression", render=False)

    def test_vf_images_match_seeded_base(self):
        if not arial_available():
            self.skipTest("HOLD_COVERAGE: 'arial.ttf' not resolvable")
        self.compare_with_seeded_base("classification", render=True)


class UnplacedTextDiagnosticTests(unittest.TestCase):
    def setUp(self):
        if not arial_available():
            self.skipTest("HOLD_COVERAGE: 'arial.ttf' not resolvable")
        self.frame = synthetic_frame(3, 8, 17, target=True, prefix="var_")
        self.tmp = tempfile.TemporaryDirectory(prefix="e1-stml-warn-")
        self.addCleanup(self.tmp.cleanup)

    def run_transform(self, pixels, font_size):
        model = vf(pixels=pixels, font_size=font_size, transformer=None)
        model.fit(self.frame)
        model.feature_importances = np.full(8, 1 / 8)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.transform(self.frame, str(Path(self.tmp.name) / f"{pixels}-{font_size}"))
        return [w for w in caught if "SuperTML-VF" in str(w.message)]

    def test_one_warning_with_counts_and_names_but_no_values(self):
        found = self.run_transform(pixels=40, font_size=16)
        self.assertEqual(len(found), 1)
        self.assertIs(found[0].category, UserWarning)
        message = str(found[0].message)
        self.assertIn("3 of 3 samples", message)
        self.assertIn("var_7", message)
        self.assertIsNone(re.search(r"\d\.\d", message), message)

    def test_no_warning_when_everything_fits(self):
        self.assertEqual(self.run_transform(pixels=224, font_size=10), [])


class ZeroImportanceTests(unittest.TestCase):
    def test_clear_error_and_no_output_in_every_format(self):
        frame = synthetic_frame(12, 4, 19, target=True)
        frame["label"] = 0  # constant target: no tree ever splits
        with tempfile.TemporaryDirectory(prefix="e1-stml-zero-") as tmp:
            for fmt in ("png", "npy", "both"):
                with self.subTest(fmt):
                    model = vf(pixels=64, format=fmt)
                    model.fit(frame)
                    np.testing.assert_array_equal(model.feature_importances, np.zeros(4))
                    for method in ("transform", "fit_transform"):
                        out = Path(tmp) / f"{fmt}-{method}"
                        with self.assertRaisesRegex(ValueError, "importance is zero"):
                            getattr(model, method)(frame, str(out))
                        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
