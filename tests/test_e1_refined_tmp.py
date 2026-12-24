"""REFINED-TMP-01 without MPI: ``subprocess.run`` is replaced by a stand-in."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_refined_common import REAL_RUN, fake_hill_climbing, is_hill_climbing, options  # noqa: E402
from e1_support import CANDIDATE_DIR, base_dir, run_in_tree, synthetic_frame, tree_bytes  # noqa: E402

from TINTOlib.refined import REFINED  # noqa: E402

LEGACY_NAMES = (
    "Init_MDS_Euc.pickle",
    "Mapping_REFINED_subprocess.pickle",
    "REFINED_Evolve_subprocess.csv",
)
RUN = "TINTOlib.refined.subprocess.run"

PARITY_CODE = """
import pickle
from unittest.mock import patch
import numpy as np
from TINTOlib.refined import REFINED
from e1_refined_common import fake_hill_climbing
from e1_support import synthetic_frame

out = Path(sys.argv[2])
with patch("TINTOlib.refined.subprocess.run", side_effect=fake_hill_climbing):
    model = REFINED(problem="unsupervised", format="npy", hcIterations=1, n_processors=2, random_seed=3)
    model.fit_transform(synthetic_frame(6, 7, 11), str(out / "export"))
with open(out / "layout.pkl", "wb") as handle:
    pickle.dump((list(model.gene_names_MDS), np.asarray(model.coords_MDS), np.asarray(model.map_in_int_MDS)), handle)
"""


def model(**kwargs):
    return REFINED(problem="unsupervised", hcIterations=1, n_processors=2, random_seed=3, **kwargs)


class RefinedTemporaryFilesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="e1-refined-")
        self.work = Path(self.tmp.name).resolve() / "cwd with spaces"
        self.work.mkdir()
        for name in LEGACY_NAMES:
            (self.work / name).write_bytes(b"pre-existing " + name.encode())
        self.before = tree_bytes(self.work)
        previous = os.getcwd()
        os.chdir(self.work)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(os.chdir, previous)
        self.commands = []

    def recording(self, then):
        def run(command, **kwargs):
            if not is_hill_climbing(command):  # numpy and joblib calls are not part of the test
                return REAL_RUN(command, **kwargs)
            self.commands.append((list(command), dict(kwargs)))
            return then(command, **kwargs)

        return run

    def paths(self, command):
        opts = options(command)
        return [Path(opts[k]) for k in ("--init", "--mapping", "--evolution")]

    def assert_clean(self):
        self.assertEqual(tree_bytes(self.work), self.before)
        for command, _ in self.commands:
            self.assertFalse(self.paths(command)[0].parent.exists())

    def test_private_absolute_directory_removed_after_success(self):
        with patch(RUN, side_effect=self.recording(fake_hill_climbing)):
            model().fit(synthetic_frame(6, 5, 1))
        command, kwargs = self.commands[0]
        paths = self.paths(command)
        self.assertTrue(all(p.is_absolute() for p in paths))
        self.assertEqual(len({p.parent for p in paths}), 1)
        self.assertNotEqual(paths[0].parent, self.work)
        self.assertEqual(kwargs, {"text": True, "capture_output": True})
        self.assertEqual(options(command)["--num"], "1")
        self.assertEqual(command[command.index("-np") + 1], "2")
        self.assert_clean()

    def test_every_fit_uses_its_own_directory(self):
        with patch(RUN, side_effect=self.recording(fake_hill_climbing)):
            model().fit(synthetic_frame(6, 5, 1))
            model().fit(synthetic_frame(6, 5, 2))
        first, second = (self.paths(c)[0].parent for c, _ in self.commands)
        self.assertNotEqual(first, second)
        self.assert_clean()

    def test_mpi_failure_keeps_type_and_stderr_and_cleans(self):
        def fail(command, **kwargs):
            return subprocess.CompletedProcess(command, 1, "", "synthetic mpi failure")

        fitted = model()
        with patch(RUN, side_effect=self.recording(fail)):
            with self.assertRaises(Exception) as caught:
                fitted.fit(synthetic_frame(6, 5, 1))
        self.assertIs(type(caught.exception), Exception)
        self.assertEqual(str(caught.exception), "synthetic mpi failure")
        self.assertFalse(fitted._fitted)
        self.assert_clean()

    def test_load_failure_cleans(self):
        def no_mapping(command, **kwargs):
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch(RUN, side_effect=self.recording(no_mapping)):
            with self.assertRaises(FileNotFoundError):
                model().fit(synthetic_frame(6, 5, 1))
        self.assert_clean()

    def test_interrupt_cleans(self):
        def interrupt(command, **kwargs):
            raise KeyboardInterrupt

        with patch(RUN, side_effect=self.recording(interrupt)):
            with self.assertRaises(KeyboardInterrupt):
                model().fit(synthetic_frame(6, 5, 1))
        self.assert_clean()

    def test_foreign_mapping_is_rejected_before_assigning_state(self):
        def tamper(change):
            def run(command, **kwargs):
                result = fake_hill_climbing(command)
                mapping = options(command)["--mapping"]
                with open(mapping, "rb") as handle:
                    names, coords, grid = pickle.load(handle)
                with open(mapping, "wb") as handle:
                    pickle.dump(change(names, coords, grid), handle)
                return result

            return run

        cases = {
            "order": lambda n, c, g: [n[::-1], c, g],
            "names": lambda n, c, g: [[f"x{i}" for i in n], c, g],
            "size": lambda n, c, g: [n[:-1], c[:-1], g],
            "grid": lambda n, c, g: [n, c, np.full((2, 2), -1)],
            "inconsistent": lambda n, c, g: [n, c[::-1], g],
        }
        for label, change in cases.items():
            with self.subTest(label):
                fitted = model()
                with patch(RUN, side_effect=self.recording(tamper(change))):
                    with self.assertRaises(RuntimeError):
                        fitted.fit(synthetic_frame(6, 5, 1))
                self.assertFalse(fitted._fitted)
                self.assertFalse(hasattr(fitted, "gene_names_MDS"))
                self.assertIsNone(fitted._features_mapping)
        self.assert_clean()


class RefinedBaseParityWithoutMPITests(unittest.TestCase):
    def test_same_layout_and_images_as_base_for_the_same_hill_climbing(self):
        with tempfile.TemporaryDirectory(prefix="e1-refined-parity-") as tmp:
            results = {}
            for label, tree in (("base", base_dir()), ("candidate", CANDIDATE_DIR)):
                out = Path(tmp) / label
                out.mkdir()
                run_in_tree(tree, PARITY_CODE, [out], out)
                with open(out / "layout.pkl", "rb") as handle:
                    results[label] = (pickle.load(handle), tree_bytes(out / "export"))
            (names_b, coords_b, grid_b), files_b = results["base"]
            (names_c, coords_c, grid_c), files_c = results["candidate"]
            self.assertEqual(names_b, names_c)
            np.testing.assert_array_equal(coords_b, coords_c)
            np.testing.assert_array_equal(grid_b, grid_c)
            self.assertEqual(files_b, files_c)


if __name__ == "__main__":
    unittest.main()
