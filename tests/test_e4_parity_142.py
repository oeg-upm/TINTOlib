"""Cumulative parity with 1.4.2: the explicit values of the migration guide give the same bytes.

Images, CSV files and manifests are compared. Intentional differences, not compared here:

1. File permissions (usual permissions instead of 0600): test_e4_files.py.
2. FeatureWrap on data other than TRAIN: 1.4.2 rescaled every batch, 1.4.3 reuses TRAIN
   (checked below to differ).
3. TINTO full canvas with blur and ``train_m`` omitted: test_e4_train_m.py.
4. Saved pickles hold new entries; they are not compared byte by byte.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import CANDIDATE_DIR, run_in_tree, tree_bytes  # noqa: E402
from e4_support import Base, FORMATS, arial_available, base_142_dir  # noqa: E402

# Each case: name, class, arguments for 1.4.2, arguments for 1.4.3, data key, labelled.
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

out, mode, fmt = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
warnings.simplefilter("ignore")
NONE = {"relocate": None}


def canvas(height, width):
    return {"image_size": (height, width)}


IG = dict(max_step=20, val_step=5)
RF = dict(hcIterations=1, n_processors=2)
ST = dict(font_size=4, feature_importance=False)
CASES = [
    ("tinto_default", TINTO, {}, NONE, 8, False),
    ("tinto_pixels", TINTO, {"pixels": 8}, {**canvas(8, 8), **NONE}, 8, False),
    ("tinto_blur", TINTO, {"pixels": 9, "blur": True}, {**canvas(9, 9), "blur": True, **NONE}, 8, False),
    ("tinto_full", TINTO, {"pixels": 7, "submatrix": False}, {**canvas(7, 7), "submatrix": False, **NONE}, 8, False),
    ("tinto_full_blur", TINTO, {"pixels": 7, "submatrix": False, "blur": True, "distance": 0.3},
     {**canvas(7, 7), "submatrix": False, "blur": True, "distance": 0.3, "train_m": True, **NONE}, 8, False),
    ("tinto_lsa", TINTO, {"pixels": 6, "relocate": "lsa"}, {**canvas(6, 6), "relocate": "lsa"}, 8, True),
    ("igtd_small", IGTD, IG, {**IG, **canvas(6, 6)}, 8, False),
    ("igtd_30_features", IGTD, IG, IG, 30, False),
    ("igtd_scale", IGTD, {**IG, "scale": [3, 4]}, {**IG, **canvas(3, 4)}, 8, True),
    ("refined", REFINED, RF, RF, 8, False),
    ("di", DeepInsight, {"image_dim": 8}, {**canvas(8, 8), **NONE}, 8, False),
    ("di_collisions", DeepInsight, {"image_dim": 4}, {**canvas(4, 4), **NONE}, 10, True),
    ("di_quantile", DeepInsight, {"image_dim": 4, "assignment_method": "quantile_transform", "group_method": "rev"},
     {**canvas(4, 4), "assignment_method": "quantile_transform", "group_method": "rev", **NONE}, 10, False),
    ("di_lsa", DeepInsight, {"image_dim": 4, "relocate": "lsa"}, {**canvas(4, 4), "relocate": "lsa"}, 10, False),
    ("ft", Fotomics, {"image_dim": 8}, {**canvas(8, 8), **NONE}, 8, False),
    ("ft_collisions", Fotomics, {"image_dim": 4}, {**canvas(4, 4), **NONE}, 10, True),
    ("ft_lsa", Fotomics, {"image_dim": 4, "relocate": "lsa"}, {**canvas(4, 4), "relocate": "lsa"}, 10, False),
    ("clusters", Clusters, {"n_clusters": 4}, {"n_clusters": 4}, 8, True),
    ("clusters_kde", Clusters, {"algorithm": "kde"}, {"algorithm": "kde"}, 8, False),
    ("clusters_mix", Clusters, {"algorithm": "mixMethod", "ensamMethod": ["kmeans", "gaussianMix"], "n_clusters": 4},
     {"algorithm": "mixMethod", "ensamMethod": ["kmeans", "gaussianMix"], "n_clusters": 4}, 8, False),
    ("bargraph", BarGraph, {}, {}, 8, False),
    ("bargraph_clip", BarGraph, {"clip_bars": True, "pixel_width": 2, "gap": 1, "zoom": 2},
     {"clip_bars": True, "pixel_width": 2, "gap": 1, "zoom": 2}, 8, True),
    ("distancematrix", DistanceMatrix, {}, {}, 8, False),
    ("combination", Combination, {}, {}, 8, True),
    ("combination_clip", Combination, {"clip_bars": True}, {"clip_bars": True}, 8, False),
    ("bie", BIE, {}, {}, 8, False),
    ("cbie", BIE, {}, {}, 8, True),
    ("featurewrap", FeatureWrap, {"bins": 4}, {"bins": 4}, 8, False),
]
if arial_available():
    CASES += [
        ("supertml_ef", SuperTML, {**ST, "pixels": 64}, {**ST, **canvas(64, 64)}, 8, False),
        ("supertml_vf", SuperTML, {"font_size": 4, "feature_importance": True, "pixels": 64, "random_seed": 7},
         {"font_size": 4, "feature_importance": True, "random_seed": 7, **canvas(64, 64)}, 8, True),
    ]

for name, cls, base_kwargs, new_kwargs, features, labelled in CASES:
    kwargs = dict(problem="classification" if labelled else "unsupervised", format=fmt)
    if cls in (TINTO, IGTD, REFINED, DeepInsight, Fotomics, Clusters) and name != "clusters_kde":
        kwargs["random_seed"] = 1  # kde takes no seed
    kwargs.update(base_kwargs if mode == "base" else new_kwargs)
    train = synthetic_frame(12, features, 151, target=labelled)
    probe = synthetic_frame(5, features, 152, target=labelled)

    def seeded():
        if name == "supertml_vf" and mode == "base":
            np.random.seed(7)  # 1.4.2 shuffled with the global generator

    with patch("TINTOlib.refined.subprocess.run", side_effect=fake_hill_climbing):
        model = cls(**kwargs)
        seeded()
        model.fit(train)
        model.transform(train, str(out / name / "train"))
        if cls is not FeatureWrap:
            model.transform(probe, str(out / name / "probe"))
        else:
            model.transform(probe, str(out / "featurewrap_probe"))
        model = cls(**kwargs)
        seeded()
        model.fit_transform(train, str(out / name / "fit_transform"))
"""


# FactorAnalysis returns min(n_clusters, TRAIN samples) components: (samples, canvas side).
FACTOR_CASES = {"few": (4, 2), "enough": (12, 3)}

FACTOR_CODE = """
import warnings
from TINTOlib.clusters import Clusters
from e1_support import synthetic_frame

out, fmt = Path(sys.argv[2]), sys.argv[3]
warnings.simplefilter("ignore")
probe = synthetic_frame(3, 10, 154)
for name, rows in (("few", 4), ("enough", 12)):
    train = synthetic_frame(rows, 10, 153)
    kwargs = dict(problem="unsupervised", algorithm="factor", n_clusters=6, random_seed=1, format=fmt)
    model = Clusters(**kwargs)
    model.fit(train)
    model.transform(train, str(out / name / "train"))
    model.transform(probe, str(out / name / "probe"))
    Clusters(**kwargs).fit_transform(train, str(out / name / "fit_transform"))
"""


class ParityWith142Tests(Base):
    def test_explicit_values_reproduce_1_4_2(self):
        trees = {"base": base_142_dir(), "new": CANDIDATE_DIR}
        for fmt in FORMATS:
            roots = {}
            for mode, tree in trees.items():
                roots[mode] = self.folder(f"{mode}-{fmt}")
                roots[mode].mkdir()
                run_in_tree(tree, CODE, [roots[mode], mode, fmt], roots[mode])
            cases = sorted(p.name for p in roots["base"].iterdir()
                           if p.is_dir() and p.name != "featurewrap_probe")
            self.assertEqual(len(cases), 30 if arial_available() else 28, cases)
            for name in cases:
                with self.subTest(case=name, format=fmt):
                    base = tree_bytes(roots["base"] / name)
                    new = tree_bytes(roots["new"] / name)
                    self.assertEqual(sorted(base), sorted(new))
                    self.assertTrue(base)
                    self.assertEqual([k for k in base if base[k] != new[k]], [])
            with self.subTest(case="featurewrap on new data (intentional difference)", format=fmt):
                base = tree_bytes(roots["base"] / "featurewrap_probe")
                new = tree_bytes(roots["new"] / "featurewrap_probe")
                self.assertEqual(sorted(base), sorted(new))
                self.assertNotEqual(base, new)

    def test_factor_canvas_follows_the_fitted_components(self):
        trees = {"base": base_142_dir(), "new": CANDIDATE_DIR}
        for fmt in FORMATS:
            roots = {}
            for mode, tree in trees.items():
                roots[mode] = self.folder(f"factor-{mode}-{fmt}")
                roots[mode].mkdir()
                run_in_tree(tree, FACTOR_CODE, [roots[mode], fmt], roots[mode])
            for name, (_, side) in FACTOR_CASES.items():
                with self.subTest(case=name, format=fmt):
                    base = tree_bytes(roots["base"] / name)
                    self.assertTrue(base)
                    self.assertEqual(tree_bytes(roots["new"] / name), base)
                    if fmt != "png":
                        shapes = {np.load(p).shape for p in (roots["new"] / name).rglob("*.npy")}
                        self.assertEqual(shapes, {(side, side)})


if __name__ == "__main__":
    unittest.main()
