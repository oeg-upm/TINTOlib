"""``transform_to_arrays``: the images in memory are those of the files, and nothing else changes.

The reference is always what ``transform`` writes: the NPY files of the same configuration
created with ``format="npy"`` for ``"native"``, and the PNG files read with ``load_images``
for ``"exported"``. Synthetic data only; REFINED runs without MPI.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import os
import re
import sys
import threading
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import TINTOlib.utils.constants as constants  # noqa: E402
from e1_support import run_in_tree, tree_bytes  # noqa: E402
from e4_support import (  # noqa: E402
    ALL_TWELVE, CANDIDATE_DIR, MAPPING, Base, arial_available, make, np, refined_without_mpi,
    require_arial, synthetic_frame,
)
from test_f1a_parity_143 import STATES_CODE, base_143_dir  # noqa: E402
from test_f1b_parity_f1a import run_in_both  # noqa: E402
from TINTOlib.abstractImageMethod import AbstractImageMethod  # noqa: E402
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
from TINTOlib.utils.image_io import load_images  # noqa: E402

WITH_MATPLOTLIB = MAPPING + (BIE, FeatureWrap)
REPRESENTATIONS = ("native", "exported")
MIX = {"algorithm": "mixMethod", "n_clusters": 4}


def available(classes=ALL_TWELVE):
    """Without the Arial font SuperTML cannot draw; its own tests are then skipped."""
    return [cls for cls in classes if cls is not SuperTML or arial_available()]


def canvas(height, width):
    return {"image_size": (height, width)}


def data(problem="classification", features=8, train=20, probe=5):
    frames = []
    for rows, seed in ((train, 301), (probe, 302)):
        frame = synthetic_frame(rows, features, seed, target=problem != "unsupervised")
        if problem == "regression":
            frame["label"] = np.random.default_rng(seed + 1000).uniform(-3.0, 3.0, size=rows)
        frames.append(frame)
    return frames


def only_features(frame):
    """The features as ``transform`` separates them, with the same memory layout."""
    return frame.drop(columns="label") if "label" in frame else frame


def build(cls, fmt, **kwargs):
    if fmt == "npy":  # these belong to the PNG files
        kwargs.pop("png_clip", None)
        kwargs.pop("png_channels", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(format=fmt, **kwargs)


def files(folder, suffix, problem="classification"):
    """Paths of the images in row order, from the CSV file and the manifest."""
    folder = Path(folder)
    if (folder / "image_exports.csv").is_file():
        routes = pd.read_csv(folder / "image_exports.csv")[suffix]
    else:
        routes = pd.read_csv(folder / f"{problem}.csv")["images"]
    paths = [folder / route for route in routes]
    assert paths and all(path.suffix == "." + suffix for path in paths), paths
    return paths


class ArrayBase(Base):
    def setUp(self):
        super().setUp()
        patcher = refined_without_mpi()
        patcher.start()
        self.addCleanup(patcher.stop)

    def fit(self, model, frame):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(frame)
        return model

    def assert_images(self, batch, images):
        """``batch`` stacks ``images``: same values bit by bit, dtype and shape."""
        self.assertIs(type(batch), np.ndarray)
        self.assertEqual(len(batch), len(images))
        for index, image in enumerate(images):
            self.assertEqual((batch.dtype, batch.shape[1:]), (image.dtype, image.shape))
            self.assertEqual(batch[index].tobytes(), image.tobytes(), f"image {index}")

    def assert_arrays(self, found, expected):
        self.assert_images(found, list(expected))

    def assert_rejected(self, error, pattern, function, /, *args, **kwargs):
        with self.assertRaisesRegex(error, pattern) as caught:
            function(*args, **kwargs)
        self.assertIs(type(caught.exception), error)
        return str(caught.exception)


# ----------------------------------------------------------------- A. native parity

ALL = ("npy", "png", "both")
FLOAT = ("npy", "both")  # npy_dtype="float64" is not valid with format="png"
DEFAULTS = [(cls.__name__.lower(), cls, {}, 8, ALL) for cls in ALL_TWELVE if cls is not SuperTML]
VARIANTS = {
    "tinto": [
        ("none", TINTO, dict(canvas(8, 8), relocate=None), 8, ALL),
        ("lsa", TINTO, dict(canvas(6, 6), relocate="lsa"), 8, ALL),
        ("few_pixels", TINTO, canvas(3, 3), 10, ALL),
        ("blur_mean", TINTO, dict(canvas(9, 9), blur=True, relocate=None), 8, ALL),
        ("blur_maximum", TINTO, dict(canvas(9, 9), blur=True, option="maximum", relocate=None), 8, ALL),
        ("full", TINTO, dict(canvas(7, 7), submatrix=False, relocate=None), 8, ALL),
        ("full_blur", TINTO, dict(canvas(7, 7), submatrix=False, blur=True, distance=0.3,
                                  relocate=None), 8, ALL),
        ("full_blur_train_m", TINTO, dict(canvas(7, 7), submatrix=False, blur=True, distance=0.3,
                                          train_m=True, relocate=None), 8, ALL),
        ("rectangle", TINTO, canvas(5, 8), 8, ALL),
        ("zoom", TINTO, dict(canvas(6, 6), zoom=2), 8, ALL),
    ],
    "igtd": [
        ("zoom", IGTD, dict(max_step=20, val_step=5, zoom=2), 8, ALL),
        ("clip_none", IGTD, dict(max_step=20, val_step=5, png_clip=None), 8, ALL),
        ("clip_pair", IGTD, dict(max_step=20, val_step=5, png_clip=(0.2, 0.8)), 8, ALL),
    ],
    "refined": [("zoom", REFINED, dict(hcIterations=1, n_processors=2, zoom=2), 8, ALL)],
    "deepinsight_fotomics": [
        ("di_collisions", DeepInsight, dict(canvas(4, 4), relocate=None), 10, ALL),
        ("di_rev", DeepInsight, dict(canvas(4, 4), assignment_method="quantile_transform",
                                     group_method="rev", relocate=None), 10, ALL),
        ("ft_collisions", Fotomics, dict(canvas(4, 4), relocate=None), 10, ALL),
    ],
    "clusters": [
        ("kmeans", Clusters, dict(algorithm="kmeans", n_clusters=4, RBFMethod=False), 8, ALL),
        ("kmeans_rbf", Clusters, dict(algorithm="kmeans", n_clusters=4, RBFMethod=True), 8, ALL),
        ("kmedoids", Clusters, dict(algorithm="kmedoids", n_clusters=4, metric="euclidean",
                                    RBFMethod=False), 8, ALL),
        ("kmedoids_rbf", Clusters, dict(algorithm="kmedoids", n_clusters=4, metric="euclidean",
                                        RBFMethod=True), 8, ALL),
        ("gaussian", Clusters, dict(algorithm="gaussianMix", n_clusters=4), 8, ALL),
        ("agglo", Clusters, dict(algorithm="aggloKNN", n_clusters=4, metric="euclidean"), 8, ALL),
        ("factor", Clusters, dict(algorithm="factor", n_clusters=3), 8, ALL),
        ("kde", Clusters, dict(algorithm="kde", metric="euclidean"), 8, ALL),
        ("mix_1", Clusters, dict(MIX, ensamMethod=["kmeans"]), 8, ALL),
        ("mix_2", Clusters, dict(MIX, ensamMethod=["kmeans", "gaussianMix"]), 8, ALL),
        ("mix_3", Clusters, dict(MIX, ensamMethod=["gaussianMix", "aggloKNN", "kmedoids"],
                                 metric="euclidean"), 8, ALL),
        ("kmeans_float", Clusters, dict(algorithm="kmeans", n_clusters=4, npy_dtype="float64"), 8, FLOAT),
        ("gaussian_float", Clusters, dict(algorithm="gaussianMix", n_clusters=4,
                                          npy_dtype="float64"), 8, FLOAT),
        ("kde_float", Clusters, dict(algorithm="kde", metric="euclidean", npy_dtype="float64"), 8, FLOAT),
        ("mix_float", Clusters, dict(MIX, ensamMethod=["kmeans", "gaussianMix"],
                                     npy_dtype="float64"), 8, FLOAT),
    ],
    "other": [
        ("bargraph", BarGraph, dict(gap=1, pixel_width=2, zoom=2, clip_bars=True), 8, ALL),
        ("distance_zoom", DistanceMatrix, dict(zoom=2), 8, ALL),
        ("combination_zoom", Combination, dict(zoom=2), 8, ALL),
        ("bie_original", BIE, dict(correlated=False), 8, ALL),
        ("bie_64", BIE, dict(precision=64), 8, ALL),
        ("bie_zoom", BIE, dict(zoom=2), 8, ALL),
        ("wrap_bins", FeatureWrap, dict(bins=4), 8, ALL),
        ("wrap_zoom", FeatureWrap, dict(zoom=2), 8, ALL),
        ("wrap_rectangle", FeatureWrap, canvas(6, 12), 8, ALL),
    ],
}
SUPERTML_EF = ("supertml_ef", SuperTML, dict(canvas(64, 64), font_size=4, feature_importance=False), 8, ALL)
SUPERTML_VF = ("supertml_vf", SuperTML, dict(canvas(64, 64), font_size=4, feature_importance=True,
                                             random_seed=7), 8, ALL)


class NativeParityTests(ArrayBase):
    def check(self, cases, problem="classification"):
        for name, cls, kwargs, features, formats in cases:
            train, probe = data(problem, features)
            X = only_features(probe)
            batches = {}
            for fmt in formats:
                model = self.fit(build(cls, fmt, problem=problem, **kwargs), train)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    batches[fmt] = model.transform_to_arrays(X)
                    if fmt == "npy":
                        images = [np.load(p) for p in files(self.export(model, probe), "npy", problem)]
            for fmt, batch in batches.items():
                with self.subTest(case=name, format=fmt, problem=problem):
                    self.assert_images(batch, images)

    def test_defaults_classification(self):
        self.check(DEFAULTS)

    def test_defaults_unsupervised(self):
        self.check(DEFAULTS, "unsupervised")

    def test_defaults_regression(self):  # BIE is cBIE here
        self.check(DEFAULTS, "regression")

    def test_tinto(self):
        self.check(VARIANTS["tinto"])

    def test_igtd(self):
        self.check(VARIANTS["igtd"])

    def test_refined(self):
        self.check(VARIANTS["refined"])

    def test_deepinsight_and_fotomics(self):
        self.check(VARIANTS["deepinsight_fotomics"])

    def test_clusters(self):
        self.check(VARIANTS["clusters"])

    def test_other_methods(self):
        self.check(VARIANTS["other"])

    def test_supertml(self):
        require_arial(self, SuperTML)
        default = ("supertml", SuperTML, {}, 8, ALL)
        self.check([default, SUPERTML_EF, SUPERTML_VF])
        self.check([default], "unsupervised")
        self.check([default, SUPERTML_VF], "regression")


# --------------------------------------------------------------- B. exported parity


class ExportedParityTests(ArrayBase):
    def check(self, cls, **kwargs):
        train, probe = data()
        for fmt in ("png", "both"):
            with self.subTest(cls=cls.__name__, format=fmt, **kwargs):
                model = self.fit(build(cls, fmt, problem="classification", **kwargs), train)
                batch = model.transform_to_arrays(only_features(probe), representation="exported")
                paths = files(self.export(model, probe), "png")
                self.assert_arrays(batch, load_images(paths))
                with Image.open(paths[0]) as image:
                    mode, (width, height) = image.mode, image.size
                self.assertEqual(batch.dtype, np.uint8)
                self.assertEqual(batch.shape, (5, height, width) + {"L": (), "RGB": (3,), "RGBA": (4,)}[mode])
                if cls in WITH_MATPLOTLIB:
                    self.assertEqual(mode, "L" if kwargs.get("png_channels") else "RGBA")
                else:
                    self.assertIn(mode, ("L", "RGB"))

    def test_defaults(self):
        for cls in available():
            self.check(cls)

    def test_zoom_and_channels(self):
        for cls in WITH_MATPLOTLIB:
            gray = {"cmap": "gray"} if cls in MAPPING else {}
            self.check(cls, zoom=2)
            self.check(cls, png_channels=1, **gray)

    def test_png_clip(self):
        for cls in MAPPING:
            for clip in (None, "auto", (0.2, 0.8)):
                self.check(cls, png_clip=clip)

    def test_clusters_channels(self):
        self.check(Clusters, ensamMethod=["kmeans", "gaussianMix"], **MIX)


# ------------------------------------------------------------------------ C. state


def freeze(value, path=()):
    """Comparable copy of the contents of ``value``."""
    if id(value) in path:
        return "cycle"
    path += (id(value),)
    if isinstance(value, np.ndarray):
        body = [freeze(v, path) for v in value.ravel().tolist()] if value.dtype == object else value.tobytes()
        return ("array", str(value.dtype), value.shape, body)
    if isinstance(value, pd.DataFrame):
        return ("frame", repr(list(value.columns)), repr(list(value.index)),
                [freeze(value.iloc[:, i].to_numpy(), path) for i in range(value.shape[1])])
    if isinstance(value, (pd.Series, pd.Index)):
        return (type(value).__name__, repr(value.name), freeze(value.to_numpy(), path))
    if isinstance(value, dict):
        return ("dict", [(repr(k), freeze(v, path)) for k, v in value.items()])
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [freeze(v, path) for v in value])
    if isinstance(value, (set, frozenset)):
        return ("set", sorted(map(repr, value)))
    if isinstance(value, np.random.RandomState):
        return ("random", freeze(value.get_state(), path))
    if hasattr(value, "__dict__") and not (
        inspect.isclass(value) or inspect.isroutine(value) or inspect.ismodule(value)
    ):
        return (type(value).__name__, freeze(vars(value), path))
    return repr(value)


def state(model):
    return {key: (value, freeze(value)) for key, value in model.__dict__.items()}


def failing_second_image(cls, error):
    """Replace ``_img_to_files`` of ``cls`` by one that raises ``error`` in its second call."""
    original, calls = cls._img_to_files, []

    def write(self, *args):
        calls.append(None)
        if len(calls) == 2:
            raise error
        return original(self, *args)

    return patch.object(cls, "_img_to_files", write)


class StateTests(ArrayBase):
    def configurations(self):
        yield from ((cls, {}) for cls in available())
        yield Clusters, dict(MIX, ensamMethod=["kmeans", "gaussianMix"])
        yield TINTO, dict(canvas(7, 7), submatrix=False, blur=True, distance=0.3, relocate=None)

    def assert_state(self, model, before):
        after = state(model)
        self.assertEqual(list(after), list(before))
        for key in before:
            self.assertIs(after[key][0], before[key][0], key)
            self.assertTrue(after[key][1] == before[key][1], f"{key} changed")

    def test_nothing_changes_also_on_error(self):
        train, probe = data()
        X = only_features(probe)
        X_before = X.copy(deep=True)
        for cls, kwargs in self.configurations():
            with self.subTest(cls=cls.__name__, **kwargs):
                model = self.fit(make(cls, problem="classification", format="both", **kwargs), train)
                before = state(model)  # fitted, never transformed
                for representation in REPRESENTATIONS:
                    model.transform_to_arrays(X, representation=representation)
                self.assert_state(model, before)
                reference = tree_bytes(self.export(model, probe))
                before = state(model)
                for representation in REPRESENTATIONS:
                    model.transform_to_arrays(X, representation=representation)
                    self.assert_state(model, before)
                    with self.assertRaisesRegex(ValueError, "max_batch_bytes=1:"):
                        model.transform_to_arrays(X, representation=representation, max_batch_bytes=1)
                    self.assert_state(model, before)
                    for error in (OSError("second image"), KeyboardInterrupt()):
                        with failing_second_image(cls, error):
                            with self.assertRaises(type(error)) as caught:
                                model.transform_to_arrays(X, representation=representation)
                        self.assertIs(caught.exception, error)
                        self.assert_state(model, before)
                self.assertEqual(tree_bytes(self.export(model, probe)), reference)
                pd.testing.assert_frame_equal(X, X_before, check_exact=True)

    def test_verbose_encoder_prints_nothing(self):
        train, probe = data()
        for cls in available():
            with self.subTest(cls=cls.__name__):
                model = self.fit(make(cls, problem="classification"), train)
                model.verbose = True
                console = io.StringIO()
                with contextlib.redirect_stdout(console), contextlib.redirect_stderr(console):
                    for representation in REPRESENTATIONS:
                        model.transform_to_arrays(only_features(probe), representation=representation)
                self.assertEqual(console.getvalue(), "")


# ------------------------------------------------------------------------- D. disk

# argv: tree, report. The current directory and TMPDIR are empty folders of the test.
WRITES_CODE = """
import json, os, warnings
from e1_support import synthetic_frame
from e4_support import ALL_TWELVE, arial_available, make, refined_without_mpi
from TINTOlib.clusters import Clusters
from TINTOlib.supertml import SuperTML

warnings.simplefilter("ignore")
train, X = synthetic_frame(16, 8, 311), synthetic_frame(4, 8, 312)
models = {}
with refined_without_mpi():
    for cls in ALL_TWELVE:
        if cls is not SuperTML or arial_available():
            models[cls.__name__] = make(cls, format="both")
    kde = make(Clusters, algorithm="kde", n_clusters=None, random_seed=None, format="both")
    for model in list(models.values()) + [kde]:
        model.fit(train)


def call(model):
    for representation in ("native", "exported"):
        model.transform_to_arrays(X, representation=representation)


def listing():
    return sorted(str(p) for root in (os.getcwd(), os.environ["TMPDIR"]) for p in Path(root).rglob("*"))


for model in list(models.values()) + [kde]:  # lazy imports and caches
    call(model)

WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
CHANGES = ("os.mkdir", "os.rename", "os.link", "os.symlink", "os.remove")
seen, active = [], [False]


def hook(event, args):
    if not active[0]:
        return
    if event == "open":
        path, mode, flags = args
        if isinstance(mode, str):
            writes = any(letter in mode for letter in "wax+")
        else:
            writes = bool((flags or 0) & WRITE)
        if writes and path != os.devnull:
            seen.append([event, str(path), str(mode)])
    elif event in CHANGES:
        seen.append([event, str(args[0]), ""])


sys.addaudithook(hook)
events, before = {}, listing()
for name, model in models.items():
    seen.clear()
    active[0] = True
    call(model)
    active[0] = False
    events[name] = list(seen)
middle = listing()
call(kde)  # joblib may use its own temporary files: only the folders are compared
after = listing()

report = Path(sys.argv[2])
seen.clear()
active[0] = True
with open(report.with_suffix(".control"), "w") as handle:  # the hook does see a write
    handle.write("x")
os.mkdir(report.with_suffix(".folder"))
active[0] = False
control = [event for event, _, _ in seen]
report.write_text(json.dumps({"events": events, "control": control, "before": before,
                              "middle": middle, "after": after}))
"""


class DiskTests(ArrayBase):
    def test_nothing_is_written(self):
        current, temporary, reports = (self.folder(name) for name in ("cwd", "tmp", "report"))
        for folder in (current, temporary, reports):
            folder.mkdir()
        report = reports / "report.json"
        with patch.dict(os.environ, {"TMPDIR": str(temporary)}):
            run_in_tree(CANDIDATE_DIR, WRITES_CODE, [report], current)
        found = json.loads(report.read_text())
        self.assertEqual(sorted(found["events"]), sorted(cls.__name__ for cls in available()))
        self.assertEqual({name: events for name, events in found["events"].items() if events}, {})
        self.assertEqual(found["control"], ["open", "os.mkdir"])
        self.assertEqual(found["middle"], found["before"])
        self.assertEqual(found["after"], found["before"])


# ----------------------------------------------------------------------- E. errors


def documented_encoder(both):
    """The class ``Strip`` of docs/custom_encoders.md, without or with its BOTH section."""
    text = (CANDIDATE_DIR / "docs" / "custom_encoders.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    source = blocks[0] + (next(b for b in blocks if "def _img_to_files" in b) if both else "")
    namespace = {"__name__": "documented_encoder"}
    exec(compile(source, "custom_encoders.md", "exec"), namespace)
    return namespace["Strip"]


class IdentityScaler:
    """Transformer that passes the values through and counts its ``transform`` calls."""

    calls = 0

    def fit_transform(self, x, y=None):
        return np.asarray(x, dtype=float)

    def transform(self, x):
        self.calls += 1
        return np.asarray(x, dtype=float)


class ErrorTests(ArrayBase):
    def fitted(self, cls, **kwargs):
        train, probe = data()
        kwargs.setdefault("problem", "classification")
        return self.fit(make(cls, **kwargs), train), only_features(probe), probe

    def test_arguments_are_checked_first(self):
        encoder = make(TINTO)  # not fitted, and X is not valid either
        for value in (None, 1, b"native", ["native"]):
            self.assert_rejected(TypeError, "representation must be of type str",
                                 encoder.transform_to_arrays, "x.csv", representation=value)
        for value in ("", "Native", "png", "both"):
            self.assert_rejected(ValueError, "'native' or 'exported'",
                                 encoder.transform_to_arrays, "x.csv", representation=value)
        for value in (True, 1.5, "1", [1]):
            self.assert_rejected(TypeError, "max_batch_bytes must be an integer",
                                 encoder.transform_to_arrays, "x.csv", max_batch_bytes=value)
        for value in (0, -1):
            self.assert_rejected(ValueError, "max_batch_bytes must be >= 1",
                                 encoder.transform_to_arrays, "x.csv", max_batch_bytes=value)
        with self.assertRaises(TypeError):
            encoder.transform_to_arrays(data()[1], "native")  # keyword-only

    def test_unfitted(self):
        message = re.escape(constants.untrained_model_message)
        for encoder in (make(TINTO), make(TINTO, format="npy"), documented_encoder(False)("unsupervised")):
            self.assert_rejected(RuntimeError, message, encoder.transform_to_arrays, "x.csv",
                                 representation="exported")

    def test_class_without_both(self):
        train, probe = data("unsupervised")
        encoder = documented_encoder(False)("unsupervised")
        encoder.fit(train)
        encoder.format = "npy"  # this check goes before that of exported images
        for representation in REPRESENTATIONS:
            message = self.assert_rejected(NotImplementedError, "Strip", encoder.transform_to_arrays,
                                           probe, representation=representation)
            self.assertIn("_supports_dual_export()", message)
            self.assertIn("_img_to_files()", message)

    def test_exported_needs_png(self):
        for cls in available():
            with self.subTest(cls=cls.__name__):
                model, X, _ = self.fitted(cls, format="npy")
                if cls in MAPPING:
                    model.png_clip = "auto"  # the configuration is checked later
                message = self.assert_rejected(ValueError, "representation='exported'",
                                               model.transform_to_arrays, "x.csv",
                                               representation="exported")
                for text in ("'native'", "format='png'", "format='both'"):
                    self.assertIn(text, message)

    def test_configuration_changed_after_fit_fails_as_in_transform(self):
        for cls in WITH_MATPLOTLIB:
            changes = [("npy", "png_channels", 1), ("png", "png_channels", 3)]
            if cls in MAPPING:
                changes += [("npy", "png_clip", "auto"), ("png", "png_clip", "wide"), ("both", "png_clip", (1, 0))]
            for fmt, name, value in changes:
                with self.subTest(cls=cls.__name__, format=fmt, **{name: value}):
                    model, _, probe = self.fitted(cls, format=fmt)
                    setattr(model, name, value)
                    with self.assertRaises((TypeError, ValueError)) as expected:
                        model.transform(probe, str(self.folder()))
                    # X is not valid: the configuration is checked before it.
                    self.assert_rejected(type(expected.exception), re.escape(str(expected.exception)),
                                         model.transform_to_arrays, "x.csv")

    def test_x_is_a_frame_with_rows(self):
        model, X, _ = self.fitted(BarGraph)
        for value in ("x.csv", Path("x.csv"), X.to_numpy(), X["f0"], None):
            self.assert_rejected(TypeError, "X must be a pandas DataFrame",
                                 model.transform_to_arrays, value)
        self.assert_rejected(ValueError, "at least one row", model.transform_to_arrays,
                             X.iloc[:0, :3])  # before the columns

    def test_target_not_removed(self):
        for cls in available():
            for label, values in (("numeric", [0, 1, 0, 1, 0]), ("text", list("ababa"))):
                with self.subTest(cls=cls.__name__, target=label):
                    model, X, _ = self.fitted(cls)
                    message = self.assert_rejected(
                        ValueError, re.escape("X.drop(columns=['label'])"), model.transform_to_arrays,
                        X.assign(label=values))
                    self.assertIn("'label' was the target column of fit", message)
        model, X, _ = self.fitted(TINTO)
        self.assertEqual(model.relocate, "lsa")  # the relocated case is among the previous ones

    def test_extra_columns(self):
        model, X, _ = self.fitted(BarGraph)
        message = self.assert_rejected(ValueError, "'other'", model.transform_to_arrays, X.assign(other=0.5))
        self.assertNotIn("was the target", message)
        wide = X.assign(**{f"z{i:02d}": 0.5 for i in range(12)})
        message = self.assert_rejected(ValueError, "'z09' and 2 more", model.transform_to_arrays, wide)
        self.assertNotIn("z10", message)

    def test_missing_and_reordered_columns(self):
        for cls in available():
            with self.subTest(cls=cls.__name__):
                model, X, _ = self.fitted(cls)
                self.assert_rejected(ValueError, "missing 'f7'", model.transform_to_arrays, X.iloc[:, :-1])
                self.assert_rejected(ValueError, "different order", model.transform_to_arrays,
                                     X[list(X.columns[::-1])])

    def test_correlated_bie_without_transformer_accepts_any_order(self):
        model, X, _ = self.fitted(BIE, transformer=None)
        self.assert_arrays(model.transform_to_arrays(X[list(X.columns[::-1])]), model.transform_to_arrays(X))

    def test_missing_text_and_infinite_values(self):
        for cls in available():
            scaler = {} if cls is Clusters else {"transformer": IdentityScaler()}
            with self.subTest(cls=cls.__name__):
                model, X, _ = self.fitted(cls, **scaler)
                bad = X.copy()
                bad.iloc[2, 3], bad.iloc[1, 0] = np.nan, np.inf
                self.assert_rejected(TypeError, "missing values", model.transform_to_arrays, bad)
                self.assert_rejected(TypeError, "non-numeric", model.transform_to_arrays,
                                     X.assign(f1=list("abcde")))
                for value in (np.inf, -np.inf):
                    bad = X.copy()
                    bad.iloc[2, 3], bad.iloc[4, 6] = value, value
                    message = self.assert_rejected(ValueError, "infinite values", model.transform_to_arrays, bad)
                    self.assertTrue(message.endswith(": 'f3', 'f6'"), message)
                if scaler:
                    self.assertEqual(model.transformer.calls, 0)
                    model.transform_to_arrays(X)
                    self.assertEqual(model.transformer.calls, 1)  # the counter does count

    def test_infinite_values_that_transform_accepts(self):
        model, X, probe = self.fitted(BIE, transformer=None)
        probe = probe.copy()
        probe.iloc[2, 3] = np.inf
        self.export(model, probe)
        self.assert_rejected(ValueError, "'f3'", model.transform_to_arrays, only_features(probe))

    def test_many_infinite_columns(self):
        train, probe = data("unsupervised", features=13)
        model = self.fit(make(BarGraph), train)
        probe = probe.copy()
        probe.iloc[0, :] = np.inf
        message = self.assert_rejected(ValueError, "'f9' and 3 more", model.transform_to_arrays, probe)
        self.assertNotIn("f10", message)

    def test_image_with_nan(self):
        model, X, _ = self.fitted(DistanceMatrix, transformer=None)
        X = X.copy()
        X.iloc[1] = 0.5  # its distances are all zero
        for representation in REPRESENTATIONS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self.assert_rejected(ValueError, "Non-finite values", model.transform_to_arrays, X,
                                     representation=representation)


# ------------------------------------------------------------------------ F. limit


class LimitTests(ArrayBase):
    def test_limit_of_each_representation(self):
        train, probe = data()
        X = only_features(probe)
        model = self.fit(make(TINTO, problem="classification"), train)
        original = TINTO._img_to_files
        totals = {}
        for representation, shape, dtype, size in (
            ("native", (6, 6), "float64", 8), ("exported", (6, 6, 4), "uint8", 1)
        ):
            with self.subTest(representation=representation):
                expected = model.transform_to_arrays(X, representation=representation, max_batch_bytes=None)
                one = int(np.prod(shape)) * size
                totals[representation] = total = 5 * one
                self.assertEqual((expected.shape[1:], str(expected.dtype), expected.nbytes), (shape, dtype, total))
                self.assert_arrays(model.transform_to_arrays(
                    X, representation=representation, max_batch_bytes=total), expected)
                drawn = []

                def write(encoder, *args):
                    drawn.append(None)
                    return original(encoder, *args)

                with patch.object(TINTO, "_img_to_files", write):
                    message = self.assert_rejected(
                        ValueError, f"max_batch_bytes={total - 1}", model.transform_to_arrays, X,
                        representation=representation, max_batch_bytes=total - 1)
                self.assertEqual(len(drawn), 1)
                for text in ("5 images", str(shape), dtype, f"{total} bytes", "at most 4 ", "X.iloc[0:4]"):
                    self.assertIn(text, message)
                message = self.assert_rejected(
                    ValueError, "max_batch_bytes=1:", model.transform_to_arrays, X,
                    representation=representation, max_batch_bytes=1)
                self.assertNotIn("iloc", message)
        self.assertLess(totals["exported"], totals["native"])


# -------------------------------------------------------------------- G. isolation


class NestedScaler:
    """Transformer that uses another encoder while it transforms."""

    folder = None

    def __init__(self, inner):
        self.inner = inner

    def fit_transform(self, x, y=None):
        return np.asarray(x, dtype=float)

    def transform(self, x):
        if self.folder is not None:
            self.inner.transform(x, str(self.folder))
            self.found = self.inner.transform_to_arrays(x, representation="exported")
        return np.asarray(x, dtype=float)


class IsolationTests(ArrayBase):
    def test_encoder_inside_the_transformer_of_another(self):
        train, X = data("unsupervised")
        inner = self.fit(make(BarGraph, format="both"), train)
        inner_files = tree_bytes(self.export(inner, X))
        inner_images = inner.transform_to_arrays(X, representation="exported")
        scaler = NestedScaler(inner)
        outer = self.fit(make(TINTO, format="both", transformer=scaler), train)
        for representation in REPRESENTATIONS:
            with self.subTest(representation=representation):
                scaler.folder = None
                expected = outer.transform_to_arrays(X, representation=representation)
                scaler.folder = self.folder("inner")
                found = outer.transform_to_arrays(X, representation=representation)
                self.assert_arrays(found, expected)
                self.assert_arrays(scaler.found, inner_images)
                self.assertEqual(tree_bytes(scaler.folder), inner_files)

    def in_threads(self, calls):
        """Run every ``(encoder, X, representation)`` at the same time, several times."""
        barrier = threading.Barrier(len(calls))

        def work(encoder, X, representation):
            barrier.wait(60)
            return [encoder.transform_to_arrays(X, representation=representation) for _ in range(5)]

        with ThreadPoolExecutor(len(calls)) as pool:
            running = [pool.submit(work, *call) for call in calls]
            return [future.result(300) for future in running]

    def check_threads(self, first, second, X):
        calls = [(first, X, "native"), (second, X, "exported")]
        expected = [encoder.transform_to_arrays(X, representation=r) for encoder, X, r in calls]
        for found, reference in zip(self.in_threads(calls), expected):
            for batch in found:
                self.assert_arrays(batch, reference)

    def test_two_encoders_in_two_threads(self):
        train, X = data("unsupervised", probe=20)
        self.check_threads(self.fit(make(TINTO), train), self.fit(make(DeepInsight), train), X)

    def test_one_encoder_in_two_threads(self):
        train, X = data("unsupervised", probe=20)
        for cls, kwargs in ((TINTO, {}), (Clusters, dict(MIX, ensamMethod=["kmeans", "gaussianMix"]))):
            with self.subTest(cls=cls.__name__):
                model = self.fit(make(cls, **kwargs), train)
                self.check_threads(model, model, X)


# --------------------------------------------------------------- H. custom classes


class CustomClassTests(ArrayBase):
    def fitted(self, cls, fmt="png"):
        train, probe = data()
        encoder = cls("classification", format=fmt)
        encoder.fit(train)
        return encoder, only_features(probe), probe

    def test_documented_class(self):
        Strip = documented_encoder(True)
        encoder, X, probe = self.fitted(Strip, "both")
        out = self.export(encoder, probe)
        native = [np.load(path) for path in files(out, "npy")]
        exported = load_images(files(out, "png"))
        self.assertEqual(exported.shape, (5, 1, 8))
        for fmt in ("png", "both"):
            with self.subTest(format=fmt):
                encoder, X, _ = self.fitted(Strip, fmt)
                self.assert_images(encoder.transform_to_arrays(X), native)
                self.assert_arrays(encoder.transform_to_arrays(X, representation="exported"), exported)

    def test_classes_that_do_not_follow_the_contract(self):
        Strip = documented_encoder(True)

        class Short(Strip):
            def _transformAlg(self, x, y):
                super()._transformAlg(x.iloc[:-1], y)

        class Long(Strip):
            def _transformAlg(self, x, y):
                super()._transformAlg(x, y)
                self._save_image(np.zeros((1, self.width), np.uint8), None, len(x))

        class Reversed(Strip):
            def _transformAlg(self, x, y):
                for i in reversed(range(len(x))):
                    self._save_image(np.zeros((1, self.width), np.uint8), None, i)

        class Growing(Strip):
            def _transformAlg(self, x, y):
                for i in range(len(x)):
                    self._save_image(np.zeros((1, i + 1), np.uint8), None, i)

        class Silent(Strip):
            def _img_to_files(self, image_matrix, png_file, npy_file):
                pass

        for cls, error, words in (
            (Short, RuntimeError, "Short saved 4 images for 5 rows"),
            (Long, RuntimeError, "Long must save one image per row.*image 5 after 5 of 5"),
            (Reversed, RuntimeError, "Reversed must save one image per row.*image 4 after 0 of 5"),
            (Growing, ValueError, "identical shape and dtype"),
        ):
            encoder, X, _ = self.fitted(cls)
            for representation in REPRESENTATIONS:
                with self.subTest(cls=cls.__name__, representation=representation):
                    self.assert_rejected(error, words, encoder.transform_to_arrays, X,
                                         representation=representation)
        encoder, X, _ = self.fitted(Silent)
        for representation, kind in (("native", "NPY"), ("exported", "PNG")):
            with self.subTest(cls="Silent", representation=representation):
                self.assert_rejected(RuntimeError, f"Silent wrote no {kind} data for image 0",
                                     encoder.transform_to_arrays, X, representation=representation)


# ---------------------------------------------------------------- I. saved models


class SavedModelTests(ArrayBase):
    def test_saved_and_loaded(self):
        train, probe = data()
        X = only_features(probe)
        for cls in available():
            with self.subTest(cls=cls.__name__):
                model = self.fit(make(cls, problem="classification", format="both"), train)
                path = self.root / f"{cls.__name__}.pkl"
                model.saveHyperparameters(str(path))
                loaded = make(cls)
                loaded.loadHyperparameters(str(path))
                for representation in REPRESENTATIONS:
                    self.assert_arrays(loaded.transform_to_arrays(X, representation=representation),
                                       model.transform_to_arrays(X, representation=representation))

    def test_states_saved_by_143(self):
        old = self.folder("states")
        old.mkdir()
        run_in_tree(base_143_dir(), STATES_CODE, [old, "both", "classification"], old)
        X = only_features(synthetic_frame(4, 8, 262, target=True))  # the rows of STATES_CODE
        for cls in available():
            with self.subTest(cls=cls.__name__):
                saved = old / cls.__name__
                loaded = make(cls)
                loaded.loadHyperparameters(str(saved / "fitted.pkl"))
                self.assert_images(loaded.transform_to_arrays(X),
                                   [np.load(path) for path in files(saved / "images", "npy")])
                self.assert_arrays(loaded.transform_to_arrays(X, representation="exported"),
                                   load_images(files(saved / "images", "png")))


# ------------------------------------------------------- J. batch, and K. contract

KEYS_CODE = """
import json, warnings
from e1_support import synthetic_frame
from e4_support import ALL_TWELVE, make, refined_without_mpi

warnings.simplefilter("ignore")
keys = {}
for cls in ALL_TWELVE:
    model = make(cls, problem="classification", format="both")
    created = sorted(model.__dict__)
    with refined_without_mpi():
        model.fit(synthetic_frame(16, 8, 321, target=True))
    keys[cls.__name__] = [created, sorted(model.__dict__)]
Path(sys.argv[2], "keys.json").write_text(json.dumps(keys))
"""


class ContractTests(ArrayBase):
    def test_some_rows(self):
        train, probe = data(probe=8)
        X = only_features(probe)
        for cls in available():
            model = self.fit(make(cls, problem="classification", format="both"), train)
            for representation in REPRESENTATIONS:
                with self.subTest(cls=cls.__name__, representation=representation):
                    whole = model.transform_to_arrays(X, representation=representation)
                    for rows in (slice(2, 5), [6, 1]):
                        self.assert_arrays(
                            model.transform_to_arrays(X.iloc[rows], representation=representation),
                            whole[rows])

    def test_image_that_depends_on_the_batch(self):
        train, probe = data()
        X = only_features(probe)
        for train_m in (True, False):
            with self.subTest(train_m=train_m):
                model = self.fit(make(TINTO, problem="classification", format="npy", blur=True, submatrix=False,
                                      distance=0.3, steps=2, train_m=train_m, relocate=None), train)
                batch = model.transform_to_arrays(X)
                self.assert_images(batch, [np.load(p) for p in files(self.export(model, probe), "npy")])
                alone = model.transform_to_arrays(X.iloc[[0]])
                self.assert_images(
                    alone, [np.load(p) for p in files(self.export(model, probe.iloc[[0]]), "npy")])
                self.assertEqual(alone[0].tobytes() == batch[0].tobytes(), not train_m)

    def test_signature(self):
        method = AbstractImageMethod.transform_to_arrays
        parameters = inspect.signature(method).parameters
        self.assertEqual(list(parameters), ["self", "X", "representation", "max_batch_bytes"])
        self.assertIs(parameters["X"].default, inspect.Parameter.empty)
        self.assertEqual(parameters["X"].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for name, default in (("representation", "native"), ("max_batch_bytes", 2 * 1024 ** 3)):
            self.assertEqual(parameters[name].kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertEqual(parameters[name].default, default)
        for cls in ALL_TWELVE:
            self.assertIs(cls.transform_to_arrays, method, cls.__name__)

    def test_no_new_attributes(self):
        roots = {name: self.folder(name) for name in ("base", "new")}
        for root in roots.values():
            root.mkdir()
        run_in_both(KEYS_CODE, [], roots)
        base, new = (json.loads((roots[name] / "keys.json").read_text()) for name in ("base", "new"))
        self.assertEqual(len(base), 12)
        self.assertEqual(new, base)

    def test_supertml_vf_warns_once_at_the_line_of_the_user(self):
        require_arial(self, SuperTML)
        frame = synthetic_frame(3, 8, 17, target=True, prefix="var_")
        model = self.fit(SuperTML(problem="classification", feature_importance=True, random_seed=7,
                                  image_size=(40, 40), font_size=16, transformer=None), frame)
        model.feature_importances = np.full(8, 1 / 8)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.transform_to_arrays(only_features(frame))
        found = [w for w in caught if "SuperTML-VF" in str(w.message)]
        self.assertEqual(len(found), 1)
        self.assertIn("3 of 3 samples", str(found[0].message))
        self.assertEqual(Path(found[0].filename).name, Path(__file__).name)


if __name__ == "__main__":
    unittest.main()
