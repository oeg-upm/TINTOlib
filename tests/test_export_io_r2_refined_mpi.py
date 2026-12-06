"""EXPORT-IO-R2 opt-in synthetic MPI test for REFINED dual export.

Prepared statically; NOT executed during static preparation.
Isolated from non-MPI tests so REFINED MPI execution requires explicit
authorization (``TINTO_EXPORT_R2_ALLOW_MPI=1``) and a working MPI runtime
(``mpirun`` + ``mpi4py``). A skipped test is NEVER counted as PASS.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from TINTOlib.refined import REFINED
from TINTOlib.utils.image_io import load_image


class RefinedMPIDualExportOptInTests(unittest.TestCase):
    """Opt-in REFINED fit_transform test with real MPI runtime in isolated CWD."""

    def test_refined_mpi_fit_and_separated_dual_export(self):
        if os.environ.get("TINTO_EXPORT_R2_ALLOW_MPI") != "1":
            self.skipTest(
                "HOLD_COVERAGE_REFINED_MPI: opt-in only; set TINTO_EXPORT_R2_ALLOW_MPI=1 "
                "under explicit synthetic MPI authorization (skip is NOT PASS)"
            )
        if not shutil.which("mpirun") or importlib.util.find_spec("mpi4py") is None:
            self.skipTest(
                "HOLD_COVERAGE_REFINED_MPI: mpirun or mpi4py unavailable in current runtime "
                "(skip is NOT PASS)"
            )

        rng = np.random.default_rng(20261206)
        df = pd.DataFrame(
            rng.uniform(0.1, 0.9, size=(8, 6)),
            columns=[f"x{i}" for i in range(6)],
        )
        orig_cwd = Path.cwd()
        with tempfile.TemporaryDirectory(prefix="tintolib-r2-refined-mpi-cwd-") as mpi_cwd:
            with tempfile.TemporaryDirectory(prefix="tintolib-r2-refined-out-") as out_root:
                out_dir = Path(out_root) / "refined_both"
                try:
                    os.chdir(mpi_cwd)
                    model = REFINED(
                        problem="unsupervised",
                        format="both",
                        hcIterations=1,
                        n_processors=2,
                        zoom=2,
                    )
                    model.fit_transform(df, str(out_dir))
                finally:
                    os.chdir(orig_cwd)

                manifest = pd.read_csv(out_dir / "image_exports.csv")
                self.assertEqual(len(manifest), len(df))
                self.assertTrue((out_dir / "features_positions.csv").is_file())
                for _, row in manifest.iterrows():
                    self.assertTrue(row["png"].startswith("png/"))
                    self.assertTrue(row["npy"].startswith("npy/"))
                    npy_arr = load_image(out_dir / row["npy"])
                    self.assertEqual(npy_arr.dtype, np.float64)
                    self.assertEqual(npy_arr.shape, (6, 6))


if __name__ == "__main__":
    unittest.main()
