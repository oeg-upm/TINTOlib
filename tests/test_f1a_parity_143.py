"""Byte parity with 1.4.3: the same parameters give the same files on disk.

Every image, CSV file and manifest is compared. ``target`` is omitted in one run of the
candidate and passed as ``-1`` in another. States saved by 1.4.3 are loaded in receivers
created with other values. The 1.4.3 tree is read from ``F1A_BASE_143_DIR`` (default:
``base_143`` next to the candidate).
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import CANDIDATE_DIR, finish, popen_in_tree, run_in_tree, tree_bytes  # noqa: E402
from e4_support import (  # noqa: E402
    ALL_TWELVE, FORMATS, Base, arial_available, make, refined_without_mpi, synthetic_frame,
)
from TINTOlib.bie import BIE  # noqa: E402
from TINTOlib.featureWrap import FeatureWrap  # noqa: E402
from TINTOlib.supertml import SuperTML  # noqa: E402

PROBLEMS = ("classification", "regression", "unsupervised")
WITH_PNG_CHANNELS = ALL_TWELVE[:5] + (BIE, FeatureWrap)


def base_143_dir() -> Path:
    path = Path(os.environ.get("F1A_BASE_143_DIR") or CANDIDATE_DIR.parent / "base_143")
    if not (path / "TINTOlib" / "__init__.py").is_file():
        raise unittest.SkipTest(f"HOLD_COVERAGE: 1.4.3 tree not available at {path}")
    return path.resolve()


# Runs in both trees; ``modes`` are the output folders ("omitted", "minus1").
CODE = """
import warnings
from unittest.mock import patch
import numpy as np
from TINTOlib.barGraph import BarGraph
from TINTOlib.bie import BIE
from TINTOlib.clusters import Clusters
from TINTOlib.combination import Combination
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.distanceMatrix import DistanceMatrix
from TINTOlib.featureWrap import FeatureWrap
from TINTOlib.fotomics import Fotomics
from TINTOlib.igtd import IGTD
from TINTOlib.refined import REFINED
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO
from e1_refined_common import fake_hill_climbing
from e1_support import arial_available, synthetic_frame

out, fmt, problem, modes = Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5].split(",")
warnings.simplefilter("ignore")
NONE = {"relocate": None}
IG = dict(max_step=20, val_step=5)
RF = dict(hcIterations=1, n_processors=2)


def canvas(height, width):
    return {"image_size": (height, width)}


# Each case: name, class, arguments, number of features.
CASES = [
    # Default configuration of the twelve methods.
    ("default_tinto", TINTO, {}, 8),
    ("default_igtd", IGTD, {}, 8),
    ("default_refined", REFINED, {}, 8),
    ("default_deepinsight", DeepInsight, {}, 8),
    ("default_fotomics", Fotomics, {}, 8),
    ("default_clusters", Clusters, {}, 8),
    ("default_bargraph", BarGraph, {}, 8),
    ("default_distancematrix", DistanceMatrix, {}, 8),
    ("default_combination", Combination, {}, 8),
    ("default_bie", BIE, {}, 8),  # cBIE when there is a target
    ("default_featurewrap", FeatureWrap, {}, 8),
    # Omitted relocation: applied, and not applied because there are more features than pixels.
    ("tinto_omitted", TINTO, canvas(6, 6), 8),
    ("tinto_few_pixels", TINTO, canvas(3, 3), 10),
    ("tinto_few_pixels_blur", TINTO, {**canvas(3, 3), "blur": True}, 10),
    ("di_omitted", DeepInsight, canvas(4, 4), 10),
    ("di_few_pixels", DeepInsight, canvas(3, 3), 10),
    ("ft_omitted", Fotomics, canvas(4, 4), 10),
    ("ft_few_pixels", Fotomics, canvas(3, 3), 10),
    # Variants of test_e4_parity_142.py.
    ("tinto_default", TINTO, NONE, 8),
    ("tinto_pixels", TINTO, {**canvas(8, 8), **NONE}, 8),
    ("tinto_blur", TINTO, {**canvas(9, 9), "blur": True, **NONE}, 8),
    ("tinto_full", TINTO, {**canvas(7, 7), "submatrix": False, **NONE}, 8),
    ("tinto_full_blur", TINTO, {**canvas(7, 7), "submatrix": False, "blur": True, "distance": 0.3,
                                "train_m": True, **NONE}, 8),
    ("tinto_lsa", TINTO, {**canvas(6, 6), "relocate": "lsa"}, 8),
    ("igtd_small", IGTD, {**IG, **canvas(6, 6)}, 8),
    ("igtd_30_features", IGTD, IG, 30),
    ("igtd_scale", IGTD, {**IG, **canvas(3, 4)}, 8),
    ("refined", REFINED, RF, 8),
    ("di", DeepInsight, {**canvas(8, 8), **NONE}, 8),
    ("di_collisions", DeepInsight, {**canvas(4, 4), **NONE}, 10),
    ("di_quantile", DeepInsight, {**canvas(4, 4), "assignment_method": "quantile_transform",
                                  "group_method": "rev", **NONE}, 10),
    ("di_lsa", DeepInsight, {**canvas(4, 4), "relocate": "lsa"}, 10),
    ("ft", Fotomics, {**canvas(8, 8), **NONE}, 8),
    ("ft_collisions", Fotomics, {**canvas(4, 4), **NONE}, 10),
    ("ft_lsa", Fotomics, {**canvas(4, 4), "relocate": "lsa"}, 10),
    ("clusters", Clusters, {"n_clusters": 4}, 8),
    ("clusters_kde", Clusters, {"algorithm": "kde"}, 8),
    ("clusters_mix", Clusters, {"algorithm": "mixMethod", "ensamMethod": ["kmeans", "gaussianMix"],
                                "n_clusters": 4}, 8),
    ("bargraph_clip", BarGraph, {"clip_bars": True, "pixel_width": 2, "gap": 1, "zoom": 2}, 8),
    ("combination_clip", Combination, {"clip_bars": True}, 8),
    ("bie_original_order", BIE, {"correlated": False}, 8),
    ("featurewrap_bins", FeatureWrap, {"bins": 4}, 8),
]
if arial_available():
    CASES += [
        ("default_supertml", SuperTML, {}, 8),
        ("supertml_ef", SuperTML, {"font_size": 4, "feature_importance": False, **canvas(64, 64)}, 8),
    ]
    if problem != "unsupervised":  # SuperTML-VF needs a target
        CASES.append(("supertml_vf", SuperTML, {"font_size": 4, "feature_importance": True,
                                                "random_seed": 7, **canvas(64, 64)}, 8))
# Repeated feature names. Some encoders reject them: the outcome must be the same.
# transformer=None, because scikit-learn may reject such names before TINTOlib sees them.
CASES += [("dup_" + cls.__name__, cls, kwargs if cls is Clusters else {**kwargs, "transformer": None}, 8)
          for cls, kwargs in (
    (TINTO, canvas(6, 6)), (IGTD, IG), (REFINED, RF), (DeepInsight, canvas(4, 4)),
    (Fotomics, canvas(4, 4)), (Clusters, {"n_clusters": 4}), (BarGraph, {}), (DistanceMatrix, {}),
    (Combination, {}), (BIE, {}), (BIE, {"correlated": False}), (FeatureWrap, {"bins": 4}))]


def frame(rows, features, seed, repeated):
    data = synthetic_frame(rows, features, seed, target=problem != "unsupervised")
    if problem == "regression":
        data["label"] = np.random.default_rng(seed + 1000).uniform(-3.0, 3.0, size=rows)
    if repeated:
        data.columns = ["f0", "f0"] + list(data.columns[2:])
    return data


for index, (name, cls, extra, features) in enumerate(CASES):
    repeated = name.startswith("dup_")
    train, probe = frame(20, features, 251, repeated), frame(5, features, 252, repeated)
    for mode in modes:
        root = out / mode / f"{index:02d}_{name}"
        root.mkdir(parents=True)
        kwargs = dict(problem=problem, format=fmt, **extra)
        if mode == "minus1":
            kwargs["target"] = -1
        try:
            with patch("TINTOlib.refined.subprocess.run", side_effect=fake_hill_climbing):
                model = cls(**kwargs)
                model.fit(train)
                model.transform(train, str(root / "train"))
                model.transform(probe, str(root / "probe"))
                cls(**kwargs).fit_transform(train, str(root / "fit_transform"))
        except Exception as error:
            # The message may hold the output path, so only the type is compared for repeated names.
            text = type(error).__name__ if repeated else type(error).__name__ + ": " + str(error)
            (root / "ERROR.txt").write_text(text, encoding="utf-8")
"""

# Runs in the 1.4.3 tree: fitted and unfitted states of the twelve methods, and their images.
STATES_CODE = """
import warnings
from unittest.mock import patch
from e1_support import arial_available, synthetic_frame
from e4_support import ALL_TWELVE, make, refined_without_mpi
from TINTOlib.supertml import SuperTML

out, fmt, problem = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
warnings.simplefilter("ignore")
labelled = problem != "unsupervised"
train = synthetic_frame(16, 8, 261, target=labelled)
probe = synthetic_frame(4, 8, 262, target=labelled)
for cls in ALL_TWELVE:
    if cls is SuperTML and not arial_available():
        continue
    folder = out / cls.__name__
    folder.mkdir()
    model = make(cls, problem=problem, format=fmt)
    model.saveHyperparameters(str(folder / "unfitted.pkl"))
    with refined_without_mpi():
        model.fit(train)
    model.saveHyperparameters(str(folder / "fitted.pkl"))
    model.transform(probe, str(folder / "images"))
"""


class ParityWith143Tests(Base):
    def test_same_parameters_give_the_same_files(self):
        base_tree = base_143_dir()
        for problem in PROBLEMS:
            for fmt in FORMATS:
                roots = {name: self.folder(f"{name}-{problem}-{fmt}") for name in ("base", "new")}
                for root in roots.values():
                    root.mkdir()
                # The two trees run at the same time, each in its own process.
                running = [
                    popen_in_tree(base_tree, CODE, [roots["base"], fmt, problem, "omitted"], roots["base"]),
                    popen_in_tree(CANDIDATE_DIR, CODE, [roots["new"], fmt, problem, "omitted,minus1"],
                                  roots["new"]),
                ]
                try:
                    for process in running:
                        finish(process)
                finally:
                    for process in running:
                        if process.poll() is None:
                            process.kill()
                            process.communicate()
                self.compare(roots, problem, fmt)

    def compare(self, roots, problem, fmt):
        cases = sorted(p.name for p in (roots["base"] / "omitted").iterdir())
        expected = 54  # 42 cases and 12 with repeated names
        if arial_available():
            expected += 2 if problem == "unsupervised" else 3
        self.assertEqual(len(cases), expected, cases)
        for name in cases:
            base = tree_bytes(roots["base"] / "omitted" / name)
            for mode in ("omitted", "minus1"):
                with self.subTest(case=name, problem=problem, format=fmt, target=mode):
                    new = tree_bytes(roots["new"] / mode / name)
                    # These two must write files with repeated names, or the comparison would be empty.
                    if "dup_" not in name or name.endswith(("dup_BarGraph", "dup_DistanceMatrix")):
                        self.assertNotIn("ERROR.txt", base, base.get("ERROR.txt"))
                    self.assertTrue(base)
                    self.assertEqual(sorted(base), sorted(new), new.get("ERROR.txt"))
                    self.assertEqual([k for k in base if base[k] != new[k]], [])


class StatesSavedBy143Tests(Base):
    def test_states_recover_the_defaults_and_the_images(self):
        base_tree = base_143_dir()
        for problem, fmt in (("classification", "png"), ("classification", "npy"),
                             ("classification", "both"), ("regression", "png"),
                             ("unsupervised", "both")):
            old = self.folder(f"states-{problem}-{fmt}")
            old.mkdir()
            run_in_tree(base_tree, STATES_CODE, [old, fmt, problem], old)
            labelled = problem != "unsupervised"
            train = synthetic_frame(16, 8, 261, target=labelled)
            probe = synthetic_frame(4, 8, 262, target=labelled)
            for cls in ALL_TWELVE:
                if cls is SuperTML and not arial_available():
                    continue
                with self.subTest(cls=cls.__name__, problem=problem, format=fmt):
                    self.check(cls, old / cls.__name__, problem, train, probe)

    def receiver(self, cls):
        other = {"target": 0, "problem": "classification", "format": "png"}
        if cls in WITH_PNG_CHANNELS:
            other["png_channels"] = 1
            if cls in ALL_TWELVE[:5]:
                other["cmap"] = "gray"
        return make(cls, **other)

    def check(self, cls, saved, problem, train, probe):
        reference = tree_bytes(saved / "images")
        self.assertTrue(reference)

        fresh = self.receiver(cls)
        fresh.loadHyperparameters(str(saved / "unfitted.pkl"))
        self.assertEqual((fresh.target, fresh._fit_target, fresh._fit_target_label), (-1, None, None))

        receiver = self.receiver(cls)
        receiver.loadHyperparameters(str(saved / "fitted.pkl"))
        self.assertEqual(receiver.target, -1)
        self.assertEqual(receiver._fit_target, None if problem == "unsupervised" else -1)
        self.assertIsNone(receiver._fit_target_label)
        if cls in WITH_PNG_CHANNELS:
            self.assertIsNone(fresh.png_channels)
            self.assertIsNone(receiver.png_channels)
        self.assertEqual(tree_bytes(self.export(receiver, probe)), reference)
        with refined_without_mpi():
            receiver.fit(train)
        self.assertEqual(tree_bytes(self.export(receiver, probe)), reference)

    def test_png_channels_exists_only_where_expected(self):
        for cls in ALL_TWELVE:
            self.assertEqual(hasattr(make(cls), "png_channels"), cls in WITH_PNG_CHANNELS, cls.__name__)
        self.assertEqual(len(WITH_PNG_CHANNELS), 7)


if __name__ == "__main__":
    unittest.main()
