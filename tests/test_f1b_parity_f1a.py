"""Byte parity with F1A of the files on disk, for the parameters that 1.4.3 does not have.

``png_channels=1`` in the seven methods that have it and ``target=0`` in the twelve. The
rest is covered by ``test_f1a_parity_143.py``. The F1A tree is read from
``F1B_BASE_F1A_DIR`` (default: ``base_f1a`` next to the candidate).
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import CANDIDATE_DIR, finish, popen_in_tree, tree_bytes  # noqa: E402
from e4_support import FORMATS, Base, arial_available  # noqa: E402


def base_f1a_dir() -> Path:
    path = Path(os.environ.get("F1B_BASE_F1A_DIR") or CANDIDATE_DIR.parent / "base_f1a")
    if not (path / "TINTOlib" / "__init__.py").is_file():
        raise unittest.SkipTest(f"HOLD_COVERAGE: F1A tree not available at {path}")
    return path.resolve()


def run_in_both(code, args, roots):
    """Run ``code`` in the F1A tree and in the candidate at the same time."""
    running = [
        popen_in_tree(base_f1a_dir(), code, [roots["base"]] + args, roots["base"]),
        popen_in_tree(CANDIDATE_DIR, code, [roots["new"]] + args, roots["new"]),
    ]
    try:
        return [finish(process) for process in running]
    finally:
        for process in running:
            if process.poll() is None:
                process.kill()
                process.communicate()


CODE = """
import warnings
from e1_support import synthetic_frame
from e4_support import ALL_TWELVE, MAPPING, arial_available, make, refined_without_mpi
from TINTOlib.bie import BIE
from TINTOlib.featureWrap import FeatureWrap
from TINTOlib.supertml import SuperTML

out, fmt = Path(sys.argv[2]), sys.argv[3]
warnings.simplefilter("ignore")


def frame(rows, seed, first):
    data = synthetic_frame(rows, 8, seed, target=True)
    return data[["label"] + [c for c in data.columns if c != "label"]] if first else data


cases = [("target0_" + cls.__name__, cls, {"target": 0}, True) for cls in ALL_TWELVE
         if cls is not SuperTML or arial_available()]
if fmt != "npy":
    cases += [("channels_" + cls.__name__, cls,
               {"png_channels": 1, **({"cmap": "gray"} if cls in MAPPING else {})}, False)
              for cls in MAPPING + (BIE, FeatureWrap)]
for name, cls, extra, first in cases:
    train, probe = frame(16, 341, first), frame(4, 342, first)
    root = out / name
    root.mkdir()
    with refined_without_mpi():
        model = make(cls, problem="classification", format=fmt, **extra)
        model.fit(train)
        model.transform(probe, str(root / "probe"))
        make(cls, problem="classification", format=fmt, **extra).fit_transform(
            train, str(root / "fit_transform"))
"""


class ParityWithF1ATests(Base):
    def test_new_parameters_give_the_same_files(self):
        for fmt in FORMATS:
            roots = {name: self.folder(f"{name}-{fmt}") for name in ("base", "new")}
            for root in roots.values():
                root.mkdir()
            run_in_both(CODE, [fmt], roots)
            cases = sorted(p.name for p in roots["base"].iterdir())
            expected = (12 if arial_available() else 11) + (0 if fmt == "npy" else 7)
            self.assertEqual(len(cases), expected, cases)
            self.assertEqual(cases, sorted(p.name for p in roots["new"].iterdir()))
            for name in cases:
                with self.subTest(case=name, format=fmt):
                    base, new = tree_bytes(roots["base"] / name), tree_bytes(roots["new"] / name)
                    self.assertTrue(base)
                    self.assertEqual(sorted(base), sorted(new))
                    self.assertEqual([k for k in base if base[k] != new[k]], [])


if __name__ == "__main__":
    unittest.main()
