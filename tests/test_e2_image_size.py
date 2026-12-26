"""``image_size`` and the transition of the old size arguments (synthetic data only)."""

from __future__ import annotations

import importlib.util
import inspect
import pickle
import sys
import tempfile
import unittest
import warnings
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_refined_common import fake_hill_climbing, is_hill_climbing  # noqa: E402
from e1_support import (  # noqa: E402
    CANDIDATE_DIR,
    arial_available,
    base_dir,
    run_in_tree,
    synthetic_frame,
    tree_bytes,
)
from e2_support import is_size_notice  # noqa: E402
from TINTOlib.barGraph import BarGraph  # noqa: E402
from TINTOlib.bie import BIE  # noqa: E402
from TINTOlib.clusters import Clusters  # noqa: E402
from TINTOlib.combination import Combination  # noqa: E402
from TINTOlib.deepInsight import DeepInsight  # noqa: E402
from TINTOlib.distanceMatrix import DistanceMatrix  # noqa: E402
from TINTOlib.featureWrap import FeatureWrap  # noqa: E402
from TINTOlib.fotomics import Fotomics  # noqa: E402
from TINTOlib.igtd import IGTD  # noqa: E402
from TINTOlib.refined import REFINED  # noqa: E402
from TINTOlib.supertml import SuperTML  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402
from TINTOlib.utils import image_size as sizes  # noqa: E402
from TINTOlib.utils import paraHill  # noqa: E402
from TINTOlib.utils.assigner import AssignerFactory  # noqa: E402

ADAPTIVE = (IGTD, REFINED, Clusters)
SIZED = (TINTO, IGTD, REFINED, DeepInsight, Fotomics, Clusters, SuperTML, FeatureWrap)
RUN = "TINTOlib.refined.subprocess.run"
RECTANGLES = ((3, 5), (5, 3))


def quick(cls, **kwargs):
    """A small, deterministic, unsupervised encoder that writes PNG and NPY."""
    base = {"problem": "unsupervised", "format": "both"}
    if cls in (TINTO, IGTD, REFINED, DeepInsight, Fotomics):
        base.update(transformer=None, random_seed=1)
    if cls is IGTD:
        base.update(max_step=20, val_step=5)
    if cls is REFINED:
        base.update(hcIterations=1, n_processors=2)
    if cls is Fotomics:
        base.update(outliers=False)
    if cls is Clusters:
        base.update(algorithm="kmeans")
        if kwargs.get("algorithm") != "kde":  # kde accepts neither
            base.update(n_clusters=4, random_seed=1)
    if cls is SuperTML:
        base.update(font_size=4)
    if cls is FeatureWrap:
        base.update(transformer=None)
    if cls in (TINTO, DeepInsight, Fotomics):
        base.update(relocate=None)
    base.update(kwargs)
    return cls(**base)


def exports(folder) -> list:
    """The NPY rasters of a dual export, in sample order."""
    manifest = pd.read_csv(Path(folder) / "image_exports.csv")
    return [np.load(Path(folder) / row["npy"]) for _, row in manifest.iterrows()]


def png_sizes(folder) -> set:
    manifest = pd.read_csv(Path(folder) / "image_exports.csv")
    found = set()
    for _, row in manifest.iterrows():
        with Image.open(Path(folder) / row["png"]) as image:
            found.add(image.size)  # (width, height)
    return found


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="e2-size-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.serial = 0
        patcher = patch(RUN, side_effect=fake_hill_climbing)
        self.hill_climbing = patcher.start()
        self.addCleanup(patcher.stop)

    def folder(self, label="out") -> Path:
        self.serial += 1
        return self.root / f"{self.serial:03d}-{label}"

    def need_arial(self, cls):
        if cls is SuperTML and not arial_available():
            self.skipTest("HOLD_COVERAGE: 'arial.ttf' not resolvable")


# ---------------------------------------------------------------- resolution


def oracle_auto(n):
    shapes = [(h, w) for h in range(1, n + 2) for w in range(h, 2 * h + 1) if h * w >= n]
    return min(shapes, key=lambda s: (s[0] * s[1], Fraction(s[1], s[0])))


def oracle_squared(n):
    side = 1
    while side * side < n:
        side += 1
    return (side, side)


class ResolutionTests(Base):
    def test_auto_and_squared_against_brute_force(self):
        for n in range(1, 201):
            self.assertEqual(sizes.resolve_shape("auto", n), oracle_auto(n), f"auto F={n}")
            self.assertEqual(sizes.resolve_shape("squared", n), oracle_squared(n), f"squared F={n}")

    def test_auto_reference_values(self):
        expected = {1: (1, 1), 2: (1, 2), 3: (2, 2), 7: (2, 4), 10: (3, 4), 12: (3, 4), 13: (3, 5),
                    16: (4, 4), 17: (3, 6), 30: (5, 6), 41: (6, 7), 57: (6, 10), 60: (6, 10),
                    71: (8, 9), 72: (8, 9), 120: (10, 12), 144: (12, 12), 180: (12, 15)}
        for n, shape in expected.items():
            self.assertEqual(sizes.resolve_shape("auto", n), shape, n)

    def test_one_place_holds_every_default(self):
        self.assertEqual(
            sizes.DEFAULT_IMAGE_SIZE,
            {"IGTD": "squared", "REFINED": "squared", "Clusters": "squared", "TINTO": (20, 20),
             "DeepInsight": (20, 20), "Fotomics": (20, 20), "SuperTML": (224, 224),
             "FeatureWrap": (8, 8)},
        )
        for cls in SIZED:
            parameter = inspect.signature(cls.__init__).parameters["image_size"]
            self.assertEqual(parameter.default, "default", cls.__name__)
            self.assertEqual(parameter.kind, inspect.Parameter.KEYWORD_ONLY, cls.__name__)
            # 1.5.0 adds png_channels (encoders with a colormapped or bit PNG) and target after it.
            added = ["target"] if cls in (Clusters, SuperTML) else ["png_channels", "target"]
            self.assertEqual(list(inspect.signature(cls.__init__).parameters)[-len(added) - 1:],
                             ["image_size"] + added, cls.__name__)

    def test_fitted_shape_follows_the_number_of_features(self):
        for cls in (IGTD, REFINED):
            for features in (7, 10, 13):
                for request, oracle in (("default", oracle_squared), ("auto", oracle_auto),
                                        ("squared", oracle_squared)):
                    with self.subTest(cls=cls.__name__, features=features, request=request):
                        model = quick(cls, image_size=request)
                        model.fit(synthetic_frame(12, features, 3))
                        self.assertEqual(model.spatial_metadata_["logical_shape"], oracle(features))

    def test_clusters_shape_follows_the_number_of_clusters(self):
        frame = synthetic_frame(20, 12, 4)
        for k in (2, 5, 7, 10):
            for request, oracle in (("default", oracle_squared), ("auto", oracle_auto),
                                    ("squared", oracle_squared)):
                with self.subTest(k=k, request=request):
                    model = quick(Clusters, n_clusters=k, image_size=request)
                    out = self.folder()
                    model.fit_transform(frame, str(out))
                    self.assertEqual(exports(out)[0].shape, oracle(k))

    def test_search_of_the_number_of_clusters_ignores_image_size(self):
        if importlib.util.find_spec("skimage") is None:
            self.skipTest("scikit-image not installed")
        frame = synthetic_frame(24, 5, 9)
        chosen = set()
        for request in ("auto", "squared", (4, 6), (6, 4)):
            model = quick(Clusters, n_clusters=[9, 12], image_size=request)
            model.fit(frame)
            chosen.add(model.n_clusters)
        self.assertEqual(len(chosen), 1, chosen)


# ---------------------------------------------------------- values and notices

LEGACY = (
    (TINTO, "pixels", 20, "(20, 20)"),
    (TINTO, "pixels", 8, "(8, 8)"),
    (IGTD, "scale", [6, 6], "(6, 6)"),
    (IGTD, "scale", [3, 5], "(3, 5)"),
    (DeepInsight, "image_dim", 8, "(8, 8)"),
    (DeepInsight, "image_dim", np.int64(8), "(8, 8)"),
    (Fotomics, "image_dim", 8, "(8, 8)"),
    (SuperTML, "pixels", 224, "(224, 224)"),
    (FeatureWrap, "size", (8, 8), "(8, 8)"),
    (FeatureWrap, "size", (6, 9), "(6, 9)"),
)


def message(name, shown):
    return (f"`{name}` is deprecated and will be removed in a future version; "
            f"use `image_size={shown}` instead.")


def record(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, caught


class ValueTests(Base):
    TYPE_ERRORS = (None, 8, np.int64(8), 8.0, True, [8, 8], (8.0, 8), (True, 8), (8, None))
    VALUE_ERRORS = ((8,), (8, 8, 8), (0, 8), (8, -1), "big", "Auto")

    def test_wrong_types_and_values(self):
        for cls in SIZED:
            for value in self.TYPE_ERRORS:
                with self.subTest(cls=cls.__name__, value=value):
                    with self.assertRaisesRegex(TypeError, "image_size"):
                        cls(image_size=value)
            for value in self.VALUE_ERRORS:
                with self.subTest(cls=cls.__name__, value=value):
                    with self.assertRaisesRegex(ValueError, "image_size"):
                        cls(image_size=value)

    def test_a_single_integer_suggests_a_square_tuple(self):
        for cls in SIZED:
            with self.assertRaisesRegex(TypeError, r"image_size=\(8, 8\)"):
                cls(image_size=8)

    def test_policies_only_where_the_shape_comes_from_the_data(self):
        for cls in SIZED:
            for value in ("auto", "squared"):
                with self.subTest(cls=cls.__name__, value=value):
                    if cls in ADAPTIVE:
                        cls(image_size=value)
                    else:
                        with self.assertRaisesRegex(ValueError, "'default' or a"):
                            cls(image_size=value)

    def test_numpy_integers_are_accepted(self):
        for cls in SIZED:
            with self.subTest(cls=cls.__name__):
                cls(image_size=(np.int64(8), np.uint8(9)))
                cls(image_size="default")

    def test_encoders_with_a_data_fixed_shape_have_no_image_size(self):
        for cls in (BIE, BarGraph, DistanceMatrix, Combination):
            with self.subTest(cls=cls.__name__):
                with self.assertRaises(TypeError):
                    cls(image_size=(8, 8))
                self.assertIn("image_size", cls.__doc__)


class DeprecationTests(Base):
    def test_one_exact_notice_at_the_caller_when_the_old_argument_is_passed(self):
        for cls, name, value, shown in LEGACY:
            with self.subTest(cls=cls.__name__, value=value):
                _, caught = record(lambda: cls(**{name: value}))
                notices = [w for w in caught if is_size_notice(w)]
                self.assertEqual([str(w.message) for w in notices], [message(name, shown)])
                self.assertEqual(notices[0].filename, __file__)

    def test_positional_image_dim(self):
        for cls in (DeepInsight, Fotomics):
            with self.subTest(cls=cls.__name__):
                model, caught = record(lambda: cls(8))
                self.assertEqual([str(w.message) for w in caught if is_size_notice(w)],
                                 [message("image_dim", "(8, 8)")])
                self.assertEqual(model._image_dim, 8)

    def test_no_notice_when_omitted(self):
        for cls in SIZED:
            for kwargs in ({}, {"image_size": "default"}, {"image_size": (8, 9)}):
                with self.subTest(cls=cls.__name__, kwargs=kwargs):
                    _, caught = record(lambda: cls(**kwargs))
                    self.assertEqual([w for w in caught if is_size_notice(w)], [])

    def test_conflict_and_invalid_calls_raise_without_a_notice(self):
        calls = [(cls, {name: value, "image_size": (8, 8)}, ValueError)
                 for cls, name, value, _ in LEGACY]
        calls += [
            (TINTO, {"pixels": 8, "relocate": "bogus"}, ValueError),
            (IGTD, {"scale": [6, 6], "format": "bogus"}, ValueError),
            (SuperTML, {"pixels": 0}, ValueError),
            (FeatureWrap, {"size": (0, 8)}, ValueError),
            (Fotomics, {"image_dim": 8, "outliers_treatment": "bogus"}, ValueError),
            (DeepInsight, {"image_dim": 8, "algorithm_rd": "bogus"}, TypeError),
        ]
        for cls, kwargs, error in calls:
            with self.subTest(cls=cls.__name__, kwargs=kwargs):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with self.assertRaises(error):
                        cls(**kwargs)
                self.assertEqual([w for w in caught if is_size_notice(w)], [])

    def test_no_notice_in_fit_transform_save_or_load(self):
        frame = synthetic_frame(8, 6, 2)
        for cls, legacy in ((TINTO, {"pixels": 8}), (IGTD, {"scale": [3, 3]}),
                            (DeepInsight, {"image_dim": 8}), (Fotomics, {"image_dim": 8}),
                            (SuperTML, {"pixels": 64}), (FeatureWrap, {"size": (8, 8)})):
            with self.subTest(cls=cls.__name__):
                if cls is SuperTML and not arial_available():
                    continue
                model, _ = record(lambda: quick(cls, **legacy))
                receiver = quick(cls)
                path = self.folder(cls.__name__).with_suffix(".pkl")

                def use():
                    model.fit_transform(frame, str(self.folder()))
                    model.fit(frame)
                    model.transform(frame, str(self.folder()))
                    model.saveHyperparameters(str(path))
                    receiver.loadHyperparameters(str(path))
                    receiver.transform(frame, str(self.folder()))

                _, caught = record(use)
                self.assertEqual([w for w in caught if is_size_notice(w)], [])
                state = pickle.loads(path.read_bytes())
                for value in state.values():
                    self.assertNotIsInstance(value, type(sizes.UNSET))


# ------------------------------------------------------------- square parity

PARITY_CODE = """
import warnings
from unittest.mock import patch
from TINTOlib.clusters import Clusters
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.featureWrap import FeatureWrap
from TINTOlib.fotomics import Fotomics
from TINTOlib.igtd import IGTD
from TINTOlib.refined import REFINED
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO
from e1_refined_common import fake_hill_climbing
from e1_support import arial_available, synthetic_frame

out, mode = Path(sys.argv[2]), sys.argv[3]
warnings.simplefilter("ignore")
frame = synthetic_frame(8, 7, 5)
labelled = synthetic_frame(8, 7, 5, target=True)


def run(name, cls, base, old, new, data=frame, **common):
    size = {"base": base, "old": old, "new": new}[mode]
    kwargs = dict(problem="unsupervised", format="both")
    kwargs.update(common)
    kwargs.update(size)
    if cls in (TINTO, DeepInsight, Fotomics):
        kwargs.setdefault("relocate", None)
    folder = out / name
    model = cls(**kwargs)
    with patch("TINTOlib.refined.subprocess.run", side_effect=fake_hill_climbing):
        model.fit_transform(data, str(folder))
    if cls is Clusters:
        model.entity_coordinates_.to_csv(folder / "entities.csv", index=False)
    if cls is SuperTML and not kwargs.get("feature_importance"):
        model.get_feature_regions().to_csv(folder / "regions.csv", index=False)


def both(n):
    return dict(image_size=(n, n))


run("tinto_default", TINTO, {}, {}, {"image_size": "default"})
run("tinto", TINTO, {"pixels": 8}, {"pixels": 8}, both(8))
run("tinto_blur", TINTO, {"pixels": 9}, {"pixels": 9}, both(9), blur=True)
run("tinto_full", TINTO, {"pixels": 7}, {"pixels": 7}, both(7), blur=True, submatrix=False,
    distance=1, steps=2, train_m=True)
run("tinto_full_noblur", TINTO, {"pixels": 7}, {"pixels": 7}, both(7), submatrix=False)
run("tinto_lsa", TINTO, {"pixels": 6}, {"pixels": 6}, both(6), relocate="lsa")
run("igtd_default", IGTD, {}, {"scale": [6, 6]}, both(6), max_step=40, val_step=5)
for label, shape in (("igtd_wide", (3, 5)), ("igtd_tall", (5, 3))):
    run(label, IGTD, {"scale": list(shape)}, {"scale": list(shape)}, {"image_size": shape},
        max_step=40, val_step=5)
# IGTD without a size against the fixed 6x6 canvas of BASE: up to F=25 it needs image_size=(6, 6),
# from F=26 to F=36 the omitted size already gives the same canvas.
for n in (25, 26, 36):
    run(f"igtd_f{n}", IGTD, {}, {} if n > 25 else {"scale": [6, 6]}, both(6),
        data=synthetic_frame(8, n, 5), max_step=40, val_step=5)
# REFINED and Clusters: omitted ("old" mode) and "squared" ("new" mode) both equal BASE.
squared = {"image_size": "squared"}
run("refined", REFINED, {}, {}, squared, hcIterations=1, n_processors=2, random_seed=3)
for label, extra in (("kmeans", dict(algorithm="kmeans", n_clusters=5)),
                     ("kmedoids", dict(algorithm="kmedoids", n_clusters=5, RBFMethod=True)),
                     ("mix", dict(algorithm="mixMethod", ensamMethod=["kmeans", "gaussianMix"],
                                  n_clusters=5)),
                     ("kde", dict(algorithm="kde"))):
    if label != "kde":  # kde accepts neither n_clusters nor random_seed
        extra["random_seed"] = 1
    run("clusters_" + label, Clusters, {}, {}, squared, **extra)
# An explicit tuple equal to the squared canvas of K=4.
run("clusters_square_k", Clusters, {}, {}, {"image_size": (2, 2)}, algorithm="kmeans",
    n_clusters=4, random_seed=1)
for name, cls, extra in (("di", DeepInsight, {}), ("ft", Fotomics, {})):
    run(name + "_default", cls, {"image_dim": 20}, {}, {"image_size": "default"}, **extra)
    for method in ("bin", "bin_digitize", "quantile_transform", "pixel_centroids_assigner"):
        run(name + "_" + method, cls, {"image_dim": 5}, {"image_dim": 5}, both(5),
            assignment_method=method, **extra)
    run(name + "_lsa", cls, {"image_dim": 3}, {"image_dim": 3}, both(3), relocate="lsa",
        group_method="rev", **extra)
run("di_tsne", DeepInsight, {"image_dim": 4}, {"image_dim": 4}, both(4), algorithm_rd="t-SNE")
run("fw", FeatureWrap, {}, {"size": (8, 8)}, both(8))
run("fw_rect", FeatureWrap, {"size": (6, 12)}, {"size": (6, 12)}, {"image_size": (6, 12)})
# zoom > 1 where the method has it (not Clusters nor SuperTML); every case here is format="both".
run("tinto_zoom", TINTO, {"pixels": 8}, {"pixels": 8}, both(8), zoom=2)
run("tinto_blur_zoom", TINTO, {"pixels": 9}, {"pixels": 9}, both(9), blur=True, zoom=3)
run("igtd_zoom", IGTD, {}, {"scale": [6, 6]}, both(6), zoom=2, max_step=40, val_step=5)
for label, shape in (("igtd_wide_zoom", (3, 5)), ("igtd_tall_zoom", (5, 3))):
    run(label, IGTD, {"scale": list(shape)}, {"scale": list(shape)}, {"image_size": shape},
        zoom=3, max_step=40, val_step=5)
run("refined_zoom", REFINED, {}, {}, squared, zoom=2, hcIterations=1, n_processors=2,
    random_seed=3)
for name, cls in (("di", DeepInsight), ("ft", Fotomics)):
    run(name + "_zoom", cls, {"image_dim": 5}, {"image_dim": 5}, both(5), zoom=2)
run("fw_zoom", FeatureWrap, {}, {"size": (8, 8)}, both(8), zoom=2)
for label, shape in (("fw_wide_zoom", (8, 9)), ("fw_tall_zoom", (9, 8))):
    run(label, FeatureWrap, {"size": shape}, {"size": shape}, {"image_size": shape}, zoom=2)
if arial_available():
    run("stml_default", SuperTML, {}, {"pixels": 224}, both(224))
    run("stml", SuperTML, {"pixels": 64}, {"pixels": 64}, both(64), font_size=8)
    run("stml_vf", SuperTML, {"pixels": 96}, {"pixels": 96}, both(96), font_size=12,
        feature_importance=True, data=labelled, problem="classification")
"""


class BaseParityTests(Base):
    def test_square_canvases_give_the_same_maps_and_bytes_as_base(self):
        outputs = {}
        for mode, tree in (("base", base_dir()), ("old", CANDIDATE_DIR), ("new", CANDIDATE_DIR)):
            out = self.folder(mode)
            out.mkdir()
            run_in_tree(tree, PARITY_CODE, [out, mode], out)
            outputs[mode] = tree_bytes(out)
        self.assertGreater(len(outputs["base"]), 0)
        for mode in ("old", "new"):
            with self.subTest(mode=mode):
                self.assertEqual(sorted(outputs[mode]), sorted(outputs["base"]))
                different = [k for k, v in outputs["base"].items() if outputs[mode][k] != v]
                self.assertEqual(different, [])


# ---------------------------------------------------------------- rectangles


class RectangleTests(Base):
    def check_common(self, model, out, shape, zoom):
        h, w = shape
        for image in exports(out):
            self.assertEqual(image.shape[:2], (h * zoom, w * zoom))
        self.assertEqual(png_sizes(out), {(w * zoom, h * zoom)})
        self.assertEqual(model.spatial_metadata_["logical_shape"][:2], shape)

    def check_anchors(self, model, out, frame, shape, zoom, *, values=True):
        """Coordinates lie on the canvas and agree with the raster and the CSV."""
        h, w = shape
        coordinates = model.coordinates_
        self.assertTrue(coordinates["row"].between(0, h - 1).all())
        self.assertTrue(coordinates["column"].between(0, w - 1).all())
        anchors = set(zip(coordinates["row"], coordinates["column"]))
        positions = pd.read_csv(out / "features_positions.csv")
        np.testing.assert_array_equal(positions["row"], coordinates["row"])
        np.testing.assert_array_equal(positions["column"], coordinates["column"])
        background = 255 if isinstance(model, IGTD) else 0
        for index, image in enumerate(exports(out)):
            logical = image[::zoom, ::zoom]
            painted = {(int(r), int(c)) for r, c in np.argwhere(logical != background)}
            self.assertLessEqual(painted, anchors)
            if not values:
                continue
            for _, row in coordinates.iterrows():
                if row["collision_group_size"] == 1:
                    self.assertAlmostEqual(logical[row["row"], row["column"]],
                                           frame[row["feature"]].iloc[index], places=12)

    def test_full_canvas_is_addressed_as_rows_by_columns(self):
        frame = synthetic_frame(12, 15, 6)
        for cls, extra in ((TINTO, {"relocate": "lsa"}), (DeepInsight, {"relocate": "lsa"}),
                           (Fotomics, {"relocate": "lsa"}), (REFINED, {}), (IGTD, {})):
            for shape in RECTANGLES:
                for zoom in (1, 2):
                    with self.subTest(cls=cls.__name__, shape=shape, zoom=zoom):
                        model = quick(cls, image_size=shape, zoom=zoom, **extra)
                        out = self.folder()
                        model.fit_transform(frame, str(out))
                        self.check_common(model, out, shape, zoom)
                        coordinates = model.coordinates_
                        self.assertEqual(
                            len(set(zip(coordinates["row"], coordinates["column"]))), 15)
                        self.check_anchors(model, out, frame, shape, zoom, values=cls is not IGTD)
                        heatmap = np.arange(1.0, shape[0] * shape[1] + 1).reshape(shape)
                        if zoom == 1:
                            projected = model.project_attributions(
                                heatmap, space="logical", max_items=100)["features"]
                            np.testing.assert_array_equal(
                                projected["signed"],
                                heatmap[coordinates["row"], coordinates["column"]])

    def test_shared_pixels_stay_on_the_canvas(self):
        frame = synthetic_frame(12, 8, 7)
        cases = [(TINTO, {}), (TINTO, {"submatrix": False})]
        for cls in (DeepInsight, Fotomics):
            cases += [(cls, {"assignment_method": method})
                      for method in ("bin", "bin_digitize", "quantile_transform",
                                     "pixel_centroids_assigner")]
        for cls, extra in cases:
            for shape, zoom in [(s, z) for s in RECTANGLES for z in (1, 2)] + [
                    (s, 1) for s in ((1, 9), (9, 1), (2, 7))]:
                with self.subTest(cls=cls.__name__, shape=shape, zoom=zoom, **extra):
                    model = quick(cls, image_size=shape, zoom=zoom, **extra)
                    out = self.folder()
                    model.fit_transform(frame, str(out))
                    self.check_common(model, out, shape, zoom)
                    exact = cls is TINTO and not extra  # the other renderers average or repaint
                    self.check_anchors(model, out, frame, shape, zoom, values=exact)

    def test_blur_on_a_rectangle(self):
        frame = synthetic_frame(12, 8, 8)
        for extra in ({}, {"submatrix": False, "distance": 1, "steps": 2}):
            for shape, zoom in [(s, z) for s in RECTANGLES for z in (1, 2)]:
                with self.subTest(shape=shape, zoom=zoom, **extra):
                    model = quick(TINTO, image_size=shape, zoom=zoom, blur=True, **extra)
                    out = self.folder()
                    model.fit_transform(frame, str(out))
                    self.check_common(model, out, shape, zoom)
                    self.assertTrue(all(np.isfinite(image).all() for image in exports(out)))

    def test_clusters(self):
        frame = synthetic_frame(16, 6, 9)
        for extra in ({"algorithm": "kmeans"}, {"algorithm": "kmedoids"},
                      {"algorithm": "mixMethod", "ensamMethod": ["kmeans", "gaussianMix"]}):
            for shape in RECTANGLES + ((1, 5), (5, 1)):
                with self.subTest(shape=shape, **extra):
                    model = quick(Clusters, n_clusters=4, image_size=shape, **extra)
                    out = self.folder()
                    model.fit_transform(frame, str(out))
                    h, w = shape
                    mix = extra["algorithm"] == "mixMethod"
                    self.assertEqual(exports(out)[0].shape, (h, w, 3) if mix else (h, w))
                    self.assertEqual(png_sizes(out), {(w, h)})
                    self.assertEqual(model.spatial_metadata_["logical_shape"],
                                     (h, w, 3) if mix else (h, w))
                    entities = model.get_entity_coordinates(include_padding=True)
                    self.assertTrue(entities["row"].between(0, h - 1).all())
                    self.assertTrue(entities["column"].between(0, w - 1).all())
                    channel = entities[entities["channel"] == entities["channel"].iloc[0]]
                    self.assertEqual(len(channel), h * w)
                    cells = list(zip(channel["row"], channel["column"]))
                    self.assertEqual(len(set(cells)), h * w)
                    np.testing.assert_array_equal(
                        channel["slot_index"].to_numpy(dtype=int),
                        channel["row"].to_numpy(dtype=int) * w + channel["column"].to_numpy(dtype=int))

    def test_clusters_png_keeps_sides_of_one(self):
        frame = synthetic_frame(16, 6, 9)
        for extra in ({"algorithm": "kmeans"},
                      {"algorithm": "mixMethod", "ensamMethod": ["kmeans", "gaussianMix"]}):
            mix = extra["algorithm"] == "mixMethod"
            for request, k, shape in (((1, 5), 4, (1, 5)), ((5, 1), 4, (5, 1)), ("auto", 2, (1, 2))):
                for fmt in ("png", "both"):
                    with self.subTest(request=request, k=k, format=fmt, **extra):
                        model = quick(Clusters, n_clusters=k, image_size=request, format=fmt, **extra)
                        out = self.folder()
                        model.fit_transform(frame, str(out))
                        h, w = shape
                        paths = sorted(out.rglob("*.png"))
                        self.assertEqual(len(paths), len(frame))
                        for path in paths:
                            with Image.open(path) as image:
                                self.assertEqual((image.size, image.mode),
                                                 ((w, h), "RGB" if mix else "L"))
                        if fmt == "both":
                            manifest = pd.read_csv(out / "image_exports.csv")
                            for _, row in manifest.iterrows():
                                with Image.open(out / row["png"]) as image:
                                    np.testing.assert_array_equal(np.asarray(image),
                                                                  np.load(out / row["npy"]))

    def test_tinto_full_blur_radius_follows_the_shorter_side(self):
        frame = synthetic_frame(8, 6, 22)
        for shape in ((20, 40), (40, 20)):
            with self.subTest(shape=shape):
                model = quick(TINTO, image_size=shape, blur=True, submatrix=False,
                              distance=0.1, steps=1)
                out = self.folder()
                model.fit_transform(frame, str(out))
                radius = model.spatial_metadata_["blur_radius_logical"]
                self.assertEqual(radius, 2)  # int(min(20, 40) * 0.1 * 1) for both shapes
                # What is painted is exactly the union of the disks of that radius.
                rows, columns = np.ogrid[:shape[0], :shape[1]]
                expected = np.zeros(shape, dtype=bool)
                for _, anchor in model.coordinates_.iterrows():
                    expected |= ((rows - anchor["row"]) ** 2
                                 + (columns - anchor["column"]) ** 2) <= radius ** 2
                for image in exports(out):
                    np.testing.assert_array_equal(image != 0, expected)

    def test_greedy_relocation_on_a_rectangle(self):
        if importlib.util.find_spec("numba") is None:
            self.skipTest("HOLD_COVERAGE_GREEDY: optional dependency 'numba' not installed")
        frame = synthetic_frame(12, 13, 23)
        for cls in (TINTO, DeepInsight, Fotomics):
            for shape in RECTANGLES:
                with self.subTest(cls=cls.__name__, shape=shape):
                    model = quick(cls, image_size=shape, relocate="greedy")
                    out = self.folder()
                    model.fit_transform(frame, str(out))
                    self.check_common(model, out, shape, 1)
                    coordinates = model.coordinates_
                    self.assertTrue(coordinates["row"].between(0, shape[0] - 1).all())
                    self.assertTrue(coordinates["column"].between(0, shape[1] - 1).all())
                    self.assertEqual(len(set(zip(coordinates["row"], coordinates["column"]))), 13)

    def test_supertml(self):
        self.need_arial(SuperTML)
        frame = synthetic_frame(6, 8, 10)
        for shape in ((60, 100), (100, 60)):
            with self.subTest(shape=shape):
                model = quick(SuperTML, image_size=shape)
                out = self.folder()
                model.fit_transform(frame, str(out))
                h, w = shape
                self.assertEqual(exports(out)[0].shape, (h, w, 3))
                self.assertEqual(png_sizes(out), {(w, h)})
                self.assertEqual(model.spatial_metadata_["logical_shape"], (h, w, 3))
                regions = model.get_feature_regions()
                columns = 3  # ceil(sqrt(8))
                self.assertEqual(set(regions["col_end"] - regions["col_start"]), {w // columns})
                self.assertEqual(set(regions["row_end"] - regions["row_start"]), {h // 3})
                self.assertLessEqual(regions["row_end"].max(), h)
                self.assertLessEqual(regions["col_end"].max(), w)
                labelled = synthetic_frame(6, 4, 10, target=True)
                variable = quick(SuperTML, image_size=shape, feature_importance=True,
                                 problem="classification")
                out = self.folder()
                variable.fit_transform(labelled, str(out))
                self.assertEqual(exports(out)[0].shape, (h, w, 3))

    def test_feature_wrap(self):
        frame = synthetic_frame(6, 8, 11)
        for shape in RECTANGLES:
            for zoom in (1, 2):
                with self.subTest(shape=shape, zoom=zoom):
                    model = quick(FeatureWrap, image_size=shape, zoom=zoom)
                    out = self.folder()
                    model.fit_transform(frame, str(out))
                    h, w = shape
                    self.assertEqual(exports(out)[0].shape, (h * zoom, w * zoom))
                    self.assertEqual(png_sizes(out), {(w * zoom, h * zoom)})
                    self.assertEqual(model.size, shape)


# ------------------------------------------------ persistence and second fit


class PersistenceTests(Base):
    def test_save_load_and_single_row(self):
        frame = synthetic_frame(10, 8, 12)
        for cls in SIZED:
            with self.subTest(cls=cls.__name__):
                if cls is SuperTML and not arial_available():
                    continue
                shape = (60, 100) if cls is SuperTML else (3, 5)
                model = quick(cls, image_size=shape)
                model.fit(frame)
                first = self.folder()
                model.transform(frame, str(first))
                path = self.folder().with_suffix(".pkl")
                model.saveHyperparameters(str(path))
                for receiver in (quick(cls), quick(cls, image_size=(9, 9))):
                    receiver.loadHyperparameters(str(path))
                    again = self.folder()
                    receiver.transform(frame, str(again))
                    self.assertEqual(tree_bytes(again), tree_bytes(first))
                single = self.folder()
                model.transform(frame.iloc[[3]], str(single))
                np.testing.assert_array_equal(exports(single)[0], exports(first)[3])

    def test_second_fit_decides_the_shape_again(self):
        for cls in (IGTD, REFINED):
            for request, shapes in (("auto", ((2, 4), (3, 4))), ("squared", ((3, 3), (4, 4))),
                                    ("default", ((3, 3), (4, 4))), ((3, 5), ((3, 5), (3, 5)))):
                with self.subTest(cls=cls.__name__, request=request):
                    model = quick(cls, image_size=request)
                    for features, shape in zip((7, 12), shapes):
                        model.fit(synthetic_frame(10, features, 13))
                        self.assertEqual(model.spatial_metadata_["logical_shape"], shape)
        model = quick(Clusters, n_clusters=5, image_size="auto")
        for k, shape in ((5, (2, 3)), (10, (3, 4))):
            model.n_clusters = k
            model.fit(synthetic_frame(20, 6, 13))
            self.assertEqual(model.spatial_metadata_["logical_shape"], shape)

    def test_a_scale_assigned_before_fit_wins(self):
        model = quick(IGTD)
        self.assertIsNone(model.scale)
        model.scale = [3, 5]
        model.fit(synthetic_frame(10, 7, 14))
        self.assertEqual(model.spatial_metadata_["logical_shape"], (3, 5))


OLD_STATE_CODE = """
import warnings
from unittest.mock import patch
from TINTOlib.clusters import Clusters
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.featureWrap import FeatureWrap
from TINTOlib.fotomics import Fotomics
from TINTOlib.igtd import IGTD
from TINTOlib.refined import REFINED
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO
from e1_refined_common import fake_hill_climbing
from e1_support import arial_available, synthetic_frame

out = Path(sys.argv[2])
warnings.simplefilter("ignore")
frame = synthetic_frame(10, 8, 15)
models = {
    "TINTO": TINTO(problem="unsupervised", format="both", pixels=8),
    "IGTD": IGTD(problem="unsupervised", format="both", max_step=20, val_step=5),
    "REFINED": REFINED(problem="unsupervised", format="both", hcIterations=1, n_processors=2),
    "DeepInsight": DeepInsight(8, problem="unsupervised", format="both"),
    "Fotomics": Fotomics(8, problem="unsupervised", format="both"),
    "Clusters": Clusters(problem="unsupervised", format="both", n_clusters=5, random_seed=1),
    "FeatureWrap": FeatureWrap(problem="unsupervised", format="both", size=(6, 12)),
}
if arial_available():
    models["SuperTML"] = SuperTML(problem="unsupervised", format="both", pixels=64, font_size=4)
for name, model in models.items():
    with patch("TINTOlib.refined.subprocess.run", side_effect=fake_hill_climbing):
        model.fit(frame)
    model.saveHyperparameters(str(out / (name + ".pkl")))
    model.transform(frame, str(out / name))
"""


class OldStateTests(Base):
    def test_states_saved_by_base_keep_shape_and_layout(self):
        old = self.folder("base-states")
        old.mkdir()
        run_in_tree(base_dir(), OLD_STATE_CODE, [old], old)
        frame = synthetic_frame(10, 8, 15)
        shapes = {"TINTO": (8, 8), "IGTD": (6, 6), "REFINED": (3, 3), "DeepInsight": (8, 8),
                  "Fotomics": (8, 8), "Clusters": (3, 3), "FeatureWrap": (6, 12),
                  "SuperTML": (64, 64)}
        for cls in SIZED:
            name = cls.__name__
            path = old / f"{name}.pkl"
            if not path.is_file():
                continue  # SuperTML without arial.ttf
            for label, kwargs in (("default", {}), ("rectangle", {"image_size": (7, 9)})):
                with self.subTest(cls=name, receiver=label):
                    receiver = quick(cls, **kwargs)
                    _, caught = record(lambda: receiver.loadHyperparameters(str(path)))
                    self.assertEqual([w for w in caught if issubclass(w.category, FutureWarning)], [])
                    out = self.folder(name)
                    receiver.transform(frame, str(out))
                    self.assertEqual(tree_bytes(out), tree_bytes(old / name))
                    self.assertEqual(exports(out)[0].shape[:2], shapes[name])
                    receiver.fit(frame)
                    again = self.folder(name)
                    receiver.transform(frame, str(again))
                    self.assertEqual(exports(again)[0].shape[:2], shapes[name])


# ------------------------------------------------------------------ capacity

BASE_37_CODE = """
from TINTOlib.igtd import IGTD
from e1_support import synthetic_frame

out = Path(sys.argv[2])
model = IGTD(problem="unsupervised", format="npy", max_step=20, val_step=5)
try:
    model.fit_transform(synthetic_frame(10, 37, 21), str(out / "images"))
except ValueError as error:
    (out / "error.txt").write_text("ValueError: " + str(error), encoding="utf-8")
"""


class CapacityTests(Base):
    def check_rejected(self, model, frame, pattern):
        out = self.folder("rejected")
        with self.assertRaisesRegex(ValueError, pattern):
            model.fit_transform(frame, str(out))
        self.assertFalse(out.exists())
        self.assertFalse(model._fitted)
        self.assertIsNone(getattr(model, "_features_mapping", None))

    def test_adaptive_methods_need_one_pixel_per_item(self):
        frame = synthetic_frame(12, 7, 16)
        for cls in (IGTD, REFINED):
            with self.subTest(cls=cls.__name__):
                self.check_rejected(quick(cls, image_size=(2, 3)), frame, "image_size")
        self.assertEqual([c for c in self.hill_climbing.call_args_list
                          if c.args and is_hill_climbing(c.args[0])], [])
        for extra in ({"n_clusters": 7}, {"algorithm": "kde"}, {"n_clusters": [8, 9]}):
            with self.subTest(**extra):
                model = quick(Clusters, image_size=(2, 3), **extra)
                requested = model.n_clusters
                self.check_rejected(model, frame, "image_size")
                self.assertEqual(model.n_clusters, requested)
                self.assertFalse(hasattr(model.scale, "mean_"))

    def test_igtd_without_a_size_around_the_old_6x6_canvas(self):
        for features, side in ((25, 5), (26, 6), (36, 6), (37, 7)):
            with self.subTest(features=features):
                model = quick(IGTD)
                model.fit(synthetic_frame(10, features, 21))
                self.assertEqual(model.spatial_metadata_["logical_shape"], (side, side))
                self.assertEqual(model.scale, [side, side])
        self.check_rejected(quick(IGTD, image_size=(6, 6)), synthetic_frame(10, 37, 21),
                            "image_size")

    def test_base_could_not_hold_37_features_by_default(self):
        out = self.folder("base-37")
        out.mkdir()
        run_in_tree(base_dir(), BASE_37_CODE, [out], out)
        self.assertIn("can't be wrapped", (out / "error.txt").read_text(encoding="utf-8"))

    def test_igtd_capacity_error_names_both_arguments(self):
        for kwargs in ({"image_size": (1, 2)}, {"scale": [1, 2]}):
            with self.subTest(**kwargs):
                model, _ = record(lambda: quick(IGTD, **kwargs))
                with self.assertRaisesRegex(ValueError, "image_size.*scale"):
                    model.fit(synthetic_frame(8, 4, 24))

    def test_relocation_needs_one_pixel_per_feature(self):
        frame = synthetic_frame(12, 7, 17)
        for cls in (TINTO, DeepInsight, Fotomics):
            with self.subTest(cls=cls.__name__):
                self.check_rejected(quick(cls, image_size=(2, 3), relocate="lsa"), frame,
                                    "CAPACITY_EXCEEDED")

    def test_tinto_relocation_needs_both_sides_of_two(self):
        with self.assertRaisesRegex(ValueError, "width|height"):
            TINTO(image_size=(1, 8), relocate="lsa")

    def test_feature_wrap_keeps_its_check(self):
        self.check_rejected(quick(FeatureWrap, image_size=(1, 2)), synthetic_frame(6, 8, 18),
                            "too small")

    def test_tsne_perplexity_is_the_shorter_side(self):
        for shape, perplexity in (((4, 6), 4), ((6, 4), 4), ((5, 5), 5)):
            with self.subTest(shape=shape):
                model = quick(DeepInsight, image_size=shape, algorithm_rd="t-SNE")
                with patch("TINTOlib.deepInsight.TSNE", wraps=TSNE) as spy:
                    model.fit(synthetic_frame(12, 9, 19))
                self.assertEqual(spy.call_args.kwargs["perplexity"], perplexity)
                self.assertEqual(model.spatial_metadata_["logical_shape"], shape)

    def test_tsne_on_a_rectangle_needs_more_features_than_the_shorter_side(self):
        for shape in ((4, 6), (6, 4)):
            with self.subTest(shape=shape):
                model = quick(DeepInsight, image_size=shape, algorithm_rd="t-SNE")
                self.check_rejected(model, synthetic_frame(12, 4, 19), "perplexity=")
                model.fit(synthetic_frame(12, 5, 19))


# ------------------------------------------------- assigners and hill climbing


class GeometryHelpersTests(Base):
    def test_assigners_work_per_axis(self):
        rng = np.random.default_rng(20)
        points = rng.uniform(size=(11, 2))
        for name in ("bin", "bin_digitize", "quantile_transform", "pixel_centroids_assigner"):
            for shape in RECTANGLES + ((1, 12), (12, 1)):
                with self.subTest(name=name, shape=shape):
                    positions = np.asarray(
                        AssignerFactory.get_assigner(name, algorithm="lsa").assign(points.copy(), shape))
                    self.assertTrue((positions >= 0).all())
                    self.assertTrue((positions[:, 0] < shape[0]).all())
                    self.assertTrue((positions[:, 1] < shape[1]).all())

    def hill_map(self, shape):
        """A grid whose distances are exactly those of the features."""
        h, w = shape
        cells = np.array([(r, c) for r in range(h) for c in range(w)], dtype=float)
        dist = np.sqrt(((cells[:, None, :] - cells[None, :, :]) ** 2).sum(axis=2))
        return dist, np.arange(h * w).reshape(h, w)

    def test_hill_climbing_reaches_the_last_column_and_row(self):
        for shape, centroid, neighbour, direction in (
            ((3, 4), (0, 2), (0, 3), 6),
            ((4, 3), (2, 0), (3, 0), 8),
            ((2, 5), (1, 3), (1, 4), 6),
        ):
            with self.subTest(shape=shape):
                dist, grid = self.hill_map(shape)
                swapped = grid.copy()
                swapped[centroid], swapped[neighbour] = grid[neighbour], grid[centroid]
                change = paraHill.evaluate_swap(list(centroid), list(neighbour), dist, swapped)
                self.assertTrue(np.isfinite(change))
                self.assertLess(change, 0)
                best = paraHill.evaluate_centroid(centroid, dist, swapped)
                self.assertEqual(best, direction)
                restored = paraHill.execute_direction_swap(centroid, swapped.copy(), best)
                np.testing.assert_array_equal(restored, grid)

    def test_hill_climbing_stays_inside(self):
        dist, grid = self.hill_map((3, 4))
        for outside in ([3, 0], [0, 4], [-1, 0]):
            self.assertTrue(np.isnan(paraHill.evaluate_swap([0, 0], outside, dist, grid)))


if __name__ == "__main__":
    unittest.main()
