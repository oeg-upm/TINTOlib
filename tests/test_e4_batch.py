"""The image of a sample does not depend on the rest of the batch: all twelve encoders (1.4.3).

The only admitted exception is ``TINTO(submatrix=False, blur=True, train_m=True)``,
covered in ``test_e4_train_m.py``.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e4_support import (  # noqa: E402
    ALL_TWELVE, Base, FORMATS, make, refined_without_mpi, require_arial, samples, synthetic_frame,
)
from TINTOlib.clusters import Clusters  # noqa: E402
from TINTOlib.supertml import SuperTML  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

ORDER = [3, 0, 4, 1, 2]


class BatchTests(Base):
    def check(self, cls, train, probe, **kwargs):
        with refined_without_mpi():
            model = make(cls, **kwargs)
            model.fit(train)
            other = make(cls, **kwargs)
            other.fit(train.iloc[::-1].reset_index(drop=True))
        whole = samples(self.export(model, probe))
        self.assertEqual({row for row, _ in whole}, set(range(len(probe))))

        def assert_rows(folder, rows, label):
            found = samples(folder)
            self.assertEqual(len(found), len(whole) // len(probe) * len(rows), label)
            for (position, suffix), content in found.items():
                self.assertEqual(content, whole[(rows[position], suffix)], f"{label}: row {rows[position]}")

        for row in (0, 3):
            assert_rows(self.export(model, probe.iloc[[row]]), [row], "alone")
        assert_rows(self.export(model, probe.iloc[ORDER]), ORDER, "permuted")
        path = self.root / f"state-{self._count}.pkl"
        model.saveHyperparameters(str(path))
        for label, receiver in (("new receiver", make(cls, **kwargs)), ("fitted receiver", other)):
            receiver.loadHyperparameters(str(path))
            assert_rows(self.export(receiver, probe), list(range(len(probe))), label)

    def test_all_encoders_and_formats(self):
        train, probe = synthetic_frame(12, 8, 141), synthetic_frame(5, 8, 142)
        for cls in ALL_TWELVE:
            for fmt in FORMATS:
                with self.subTest(cls=cls.__name__, format=fmt):
                    require_arial(self, cls)
                    self.check(cls, train, probe, format=fmt)

    def test_variants(self):
        train = synthetic_frame(12, 8, 143, target=True)
        probe = synthetic_frame(5, 8, 144, target=True)
        with self.subTest("SuperTML variable font"):
            require_arial(self, SuperTML)
            self.check(SuperTML, train, probe, problem="classification", feature_importance=True,
                       format="png")
        unlabelled = (train.drop(columns="label"), probe.drop(columns="label"))
        for label, cls, kwargs in (
            ("TINTO blur", TINTO, dict(blur=True)),
            ("TINTO full canvas with blur", TINTO, dict(submatrix=False, blur=True, distance=0.3)),
            ("Clusters mixture", Clusters,
             dict(algorithm="mixMethod", ensamMethod=["kmeans", "gaussianMix"])),
        ):
            with self.subTest(label):
                self.check(cls, *unlabelled, format="both", **kwargs)


if __name__ == "__main__":
    unittest.main()
