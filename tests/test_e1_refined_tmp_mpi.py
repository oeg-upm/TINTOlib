"""REFINED-TMP-01 with the real MPI runtime (opt-in: ``TINTO_E1_ALLOW_MPI=1``)."""

from __future__ import annotations

import importlib.util
import os
import pickle
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import CANDIDATE_DIR, base_dir, finish, popen_in_tree, tree_bytes  # noqa: E402

LEGACY_NAMES = (
    "Init_MDS_Euc.pickle",
    "Mapping_REFINED_subprocess.pickle",
    "REFINED_Evolve_subprocess.csv",
)

# argv: tree, out, n_features, data_seed, barrier_dir, peers
FIT_CODE = """
import pickle, time
import numpy as np
from TINTOlib.refined import REFINED
from e1_support import synthetic_frame

out, n_features, seed, barrier, peers = Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]), int(sys.argv[6])
(barrier / out.name).write_text("ready")
deadline = time.time() + 300
while len(list(barrier.iterdir())) < peers:
    if time.time() > deadline:
        raise RuntimeError("peer process did not start")
    time.sleep(0.01)
model = REFINED(problem="unsupervised", format="npy", hcIterations=3, n_processors=2, random_seed=3)
model.fit_transform(synthetic_frame(8, n_features, seed), str(out / "export"))
with open(out / "layout.pkl", "wb") as handle:
    pickle.dump((list(model.gene_names_MDS), np.asarray(model.coords_MDS), np.asarray(model.map_in_int_MDS)), handle)
"""


class RefinedMPIConcurrencyTests(unittest.TestCase):
    def setUp(self):
        if os.environ.get("TINTO_E1_ALLOW_MPI") != "1":
            self.skipTest("HOLD_COVERAGE_REFINED_MPI: set TINTO_E1_ALLOW_MPI=1 (skip is NOT PASS)")
        if not shutil.which("mpirun") or importlib.util.find_spec("mpi4py") is None:
            self.skipTest("HOLD_COVERAGE_REFINED_MPI: mpirun or mpi4py unavailable (skip is NOT PASS)")
        self.tmp = tempfile.TemporaryDirectory(prefix="e1-mpi-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.serial = 0

    def directory(self, name):
        self.serial += 1
        path = self.root / f"{self.serial:02d}-{name}"
        path.mkdir()
        return path

    def fit(self, tree, jobs, cwd):
        """Run one or several fits at the same time from ``cwd``."""
        barrier = self.directory("barrier")
        outs = [self.directory("out") for _ in jobs]
        processes = [
            popen_in_tree(tree, FIT_CODE, [out, n_features, seed, barrier, len(jobs)], cwd)
            for out, (n_features, seed) in zip(outs, jobs)
        ]
        try:
            for process in processes:
                finish(process)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
        results = []
        for out in outs:
            with open(out / "layout.pkl", "rb") as handle:
                results.append((pickle.load(handle), tree_bytes(out / "export")))
        return results

    def assert_same(self, first, second):
        (names_1, coords_1, grid_1), files_1 = first
        (names_2, coords_2, grid_2), files_2 = second
        self.assertEqual(names_1, names_2)
        np.testing.assert_array_equal(coords_1, coords_2)
        np.testing.assert_array_equal(grid_1, grid_2)
        self.assertEqual(files_1, files_2)

    def test_same_layout_and_images_as_base(self):
        base = self.fit(base_dir(), [(7, 11)], self.directory("cwd"))[0]
        candidate = self.fit(CANDIDATE_DIR, [(7, 11)], self.directory("cwd"))[0]
        self.assert_same(base, candidate)

    def check_concurrent(self, jobs):
        alone = [self.fit(CANDIDATE_DIR, [job], self.directory("cwd"))[0] for job in jobs]
        shared = self.directory("shared-cwd")
        for name in LEGACY_NAMES:
            (shared / name).write_bytes(b"pre-existing " + name.encode())
        before = tree_bytes(shared)
        entries = sorted(os.listdir(shared))
        together = self.fit(CANDIDATE_DIR, jobs, shared)
        for first, second in zip(alone, together):
            self.assert_same(first, second)
        self.assertEqual(sorted(os.listdir(shared)), entries)
        self.assertEqual(tree_bytes(shared), before)

    def test_two_simultaneous_fits_with_the_same_number_of_features(self):
        self.check_concurrent([(9, 21), (9, 22)])

    def test_two_simultaneous_fits_with_different_numbers_of_features(self):
        self.check_concurrent([(6, 31), (11, 32)])


if __name__ == "__main__":
    unittest.main()
