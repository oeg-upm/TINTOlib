"""REFINED on non-square canvases with the real MPI runtime (opt-in: ``TINTO_E1_ALLOW_MPI=1``)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import synthetic_frame  # noqa: E402
from TINTOlib.refined import REFINED  # noqa: E402

# (image_size, number of features, fitted shape). Sides of 1 and 2 included.
CASES = (
    ((3, 4), 12, (3, 4)),
    ((4, 3), 12, (4, 3)),
    ((3, 5), 10, (3, 5)),
    ((2, 5), 9, (2, 5)),
    ((5, 2), 9, (5, 2)),
    ((1, 6), 6, (1, 6)),
    ((6, 1), 5, (6, 1)),
    ("auto", 2, (1, 2)),
    ("auto", 7, (2, 4)),
    ("auto", 13, (3, 5)),
    ("default", 7, (3, 3)),
    ("squared", 10, (4, 4)),
)


class RefinedRectangleMPITests(unittest.TestCase):
    def setUp(self):
        if os.environ.get("TINTO_E1_ALLOW_MPI") != "1":
            self.skipTest("HOLD_COVERAGE_REFINED_MPI: set TINTO_E1_ALLOW_MPI=1 (skip is NOT PASS)")
        if not shutil.which("mpirun") or importlib.util.find_spec("mpi4py") is None:
            self.skipTest("HOLD_COVERAGE_REFINED_MPI: mpirun or mpi4py unavailable (skip is NOT PASS)")
        tmp = tempfile.TemporaryDirectory(prefix="e2-mpi-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_rectangles_give_a_complete_injective_layout(self):
        for index, (image_size, features, shape) in enumerate(CASES):
            with self.subTest(image_size=image_size, features=features):
                frame = synthetic_frame(8, features, 100 + index)
                model = REFINED(problem="unsupervised", transformer=None, format="both",
                                hcIterations=2, n_processors=2, random_seed=3,
                                image_size=image_size)
                out = self.root / f"case{index}"
                model.fit_transform(frame, str(out))
                self.assertEqual(np.asarray(model.map_in_int_MDS).shape, shape)
                self.assertEqual(model.spatial_metadata_["logical_shape"], shape)
                coordinates = model.coordinates_
                self.assertTrue(coordinates["row"].between(0, shape[0] - 1).all())
                self.assertTrue(coordinates["column"].between(0, shape[1] - 1).all())
                anchors = set(zip(coordinates["row"], coordinates["column"]))
                self.assertEqual(len(anchors), features)
                manifest = pd.read_csv(out / "image_exports.csv")
                for sample, row in manifest.iterrows():
                    image = np.load(out / row["npy"])
                    self.assertEqual(image.shape, shape)
                    for _, anchor in coordinates.iterrows():
                        self.assertAlmostEqual(image[anchor["row"], anchor["column"]],
                                               frame[anchor["feature"]].iloc[sample], places=12)

    def test_more_processes_than_centroids(self):
        model = REFINED(problem="unsupervised", format="npy", hcIterations=1, n_processors=4,
                        image_size=(1, 4))
        model.fit(synthetic_frame(8, 4, 7))
        self.assertEqual(np.asarray(model.map_in_int_MDS).shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
