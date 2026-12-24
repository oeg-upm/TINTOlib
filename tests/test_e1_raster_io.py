"""RASTER-IO-02: standalone NPY exports of the mapping encoders, BIE and Clusters."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import CANDIDATE_DIR, base_dir, run_in_tree, synthetic_frame, tree_bytes  # noqa: E402

from TINTOlib.bie import BIE  # noqa: E402
from TINTOlib.clusters import Clusters  # noqa: E402
from TINTOlib.deepInsight import DeepInsight  # noqa: E402
from TINTOlib.igtd import IGTD  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

ENCODERS = {
    "TINTO": lambda **kw: TINTO(problem="unsupervised", pixels=8, blur=False, **kw, relocate=None),
    "IGTD": lambda **kw: IGTD(problem="unsupervised", scale=[2, 3], max_step=20, val_step=5, **kw),
    "DeepInsight": lambda **kw: DeepInsight(problem="unsupervised", image_dim=4, **kw, relocate=None),
    "BIE": lambda **kw: BIE(problem="unsupervised", **kw),
    "Clusters": lambda **kw: Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, **kw),
}
MAPPING = ("TINTO", "IGTD", "DeepInsight")

# Records bytes and permissions of a first export and of an overwrite.
PARITY_CODE = """
import os, pickle, stat
from TINTOlib.bie import BIE
from TINTOlib.clusters import Clusters
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.igtd import IGTD
from TINTOlib.tinto import TINTO
from e1_support import synthetic_frame

out = Path(sys.argv[2])
makers = {
    "TINTO": lambda f: TINTO(problem="unsupervised", pixels=8, blur=False, format=f, relocate=None),
    "IGTD": lambda f: IGTD(problem="unsupervised", scale=[2, 3], max_step=20, val_step=5, format=f),
    "DeepInsight": lambda f: DeepInsight(problem="unsupervised", image_dim=4, format=f, relocate=None),
    "BIE": lambda f: BIE(problem="unsupervised", format=f),
    "Clusters": lambda f: Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, format=f),
}
frame = synthetic_frame(6, 6, 41)
record = {}

def snapshot(tag, root):
    for p in sorted(root.rglob("*")):
        if p.is_file():
            record[(tag, p.relative_to(root).as_posix())] = (p.read_bytes(), stat.S_IMODE(p.stat().st_mode))

for name, make in makers.items():
    model = make("npy")
    model.fit(frame)
    target = out / name
    model.transform(frame, str(target))
    snapshot(name + ":first", target)
    for p in target.rglob("*"):
        if p.is_file():
            os.chmod(p, 0o640)
    model.transform(frame, str(target))
    snapshot(name + ":overwrite", target)
    for fmt in ("png", "both"):
        other = out / (name + "-" + fmt)
        make(fmt).fit_transform(frame, str(other))
        snapshot(name + ":" + fmt, other)
with open(out.parent / (out.name + ".pkl"), "wb") as handle:
    pickle.dump(record, handle)
"""


class NpyDestinationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="e1-raster-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.frame = synthetic_frame(6, 6, 41)
        self.other = synthetic_frame(6, 6, 42)

    def fitted(self, name):
        model = ENCODERS[name](format="npy")
        model.fit(self.frame)
        return model

    def link(self, link, target):
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError):
            self.skipTest("HOLD_COVERAGE: symlinks are not available")

    def assert_refused(self, model, folder):
        for method in ("transform", "fit_transform"):
            with self.assertRaises(ValueError):
                getattr(model, method)(self.frame, str(folder))
            model.fit(self.frame)

    def test_symlinked_folder_or_ancestor_is_refused(self):
        outside = self.root / "outside"
        outside.mkdir()
        self.link(self.root / "link", outside)
        for name in ENCODERS:
            for label, folder in (("leaf", self.root / "link"), ("ancestor", self.root / "link" / "out")):
                with self.subTest(f"{name}-{label}"):
                    self.assert_refused(self.fitted(name), folder)
                    self.assertEqual(os.listdir(outside), [])

    def test_symlinked_subfolder_is_refused(self):
        for name in ENCODERS:
            with self.subTest(name):
                outside = self.root / f"{name}-outside"
                outside.mkdir()
                out = self.root / name
                out.mkdir()
                self.link(out / "images", outside)
                self.assert_refused(self.fitted(name), out)
                self.assertEqual(os.listdir(outside), [])

    def test_symlinked_output_file_is_refused_and_its_target_kept(self):
        cases = [(name, "images/000000.npy") for name in ENCODERS]
        cases += [(name, "unsupervised.csv") for name in ENCODERS]
        cases += [(name, "features_positions.csv") for name in MAPPING]
        for serial, (name, relative) in enumerate(cases):
            with self.subTest(f"{name}:{relative}"):
                out = self.root / f"case{serial}"
                (out / "images").mkdir(parents=True)
                target = self.root / f"target{serial}"
                target.write_bytes(b"keep")
                self.link(out / relative, target)
                with self.assertRaises(ValueError):
                    self.fitted(name).transform(self.frame, str(out))
                self.assertEqual(target.read_bytes(), b"keep")
                self.assertTrue((out / relative).is_symlink())

    def test_parent_references_still_work_without_symlinks(self):
        previous = os.getcwd()
        (self.root / "cwd").mkdir()
        os.chdir(self.root / "cwd")
        self.addCleanup(os.chdir, previous)
        for name in ENCODERS:
            with self.subTest(name):
                self.fitted(name).transform(self.frame, os.path.join("..", "up", name))
                self.assertTrue((self.root / "up" / name / "images" / "000005.npy").is_file())
                self.assertTrue((self.root / "up" / name / "unsupervised.csv").is_file())

    def test_parent_reference_after_a_symlink_is_refused(self):
        (self.root / "real" / "inner").mkdir(parents=True)
        self.link(self.root / "link", self.root / "real" / "inner")
        with self.assertRaises(ValueError):
            self.fitted("TINTO").transform(self.frame, str(self.root / "link") + "/../out")
        self.assertFalse((self.root / "out").exists())
        self.assertFalse((self.root / "real" / "out").exists())

    def test_failed_raster_write_keeps_previous_files_and_leaves_no_partials(self):
        for name in ENCODERS:
            with self.subTest(name):
                out = self.root / name
                model = self.fitted(name)
                model.transform(self.frame, str(out))
                before = tree_bytes(out)
                with patch("numpy.save", side_effect=OSError("synthetic disk error")):
                    with self.assertRaisesRegex(OSError, "synthetic disk error"):
                        model.transform(self.other, str(out))
                self.assertEqual(tree_bytes(out), before)

    def test_failed_csv_write_keeps_previous_csv_files(self):
        for name in ENCODERS:
            with self.subTest(name):
                out = self.root / name
                model = self.fitted(name)
                model.transform(self.frame, str(out))
                before = tree_bytes(out)
                with patch.object(pd.DataFrame, "to_csv", side_effect=OSError("synthetic disk error")):
                    with self.assertRaisesRegex(OSError, "synthetic disk error"):
                        model.transform(self.frame, str(out))
                self.assertEqual(tree_bytes(out), before)

    def test_overwrite_replaces_values_and_keeps_dtype(self):
        for name in ENCODERS:
            with self.subTest(name):
                out, reference = self.root / name, self.root / f"{name}-ref"
                model = self.fitted(name)
                model.transform(self.frame, str(out))
                model.transform(self.other, str(out))
                model.transform(self.other, str(reference))
                self.assertEqual(tree_bytes(out), tree_bytes(reference))
                expected = {"BIE": np.uint8, "Clusters": np.uint8}.get(name, np.float64)
                self.assertEqual(np.load(out / "images" / "000000.npy").dtype, expected)


class BaseParityTests(unittest.TestCase):
    def test_bytes_names_and_permissions_match_base(self):
        import pickle

        if os.name == "nt":
            self.skipTest("HOLD_COVERAGE: POSIX permissions only")
        with tempfile.TemporaryDirectory(prefix="e1-raster-parity-") as tmp:
            records = {}
            for label, tree in (("base", base_dir()), ("candidate", CANDIDATE_DIR)):
                out = Path(tmp) / label
                out.mkdir()
                run_in_tree(tree, PARITY_CODE, [out], out)
                with open(Path(tmp) / f"{label}.pkl", "rb") as handle:
                    records[label] = pickle.load(handle)
            base, candidate = records["base"], records["candidate"]
            self.assertEqual(sorted(base), sorted(candidate))
            for key in base:
                with self.subTest(key):
                    self.assertEqual(base[key][0], candidate[key][0], "bytes differ")
                    self.assertEqual(oct(base[key][1]), oct(candidate[key][1]), "permissions differ")


if __name__ == "__main__":
    unittest.main()
