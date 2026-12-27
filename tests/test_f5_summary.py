"""The summary of the morphology report that ``fit`` and ``fit_transform`` print.

Synthetic data, and the wine data of scikit-learn for the approved text; REFINED runs without
MPI. This file removes the variable ``TINTOLIB_REPORT`` itself.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import pickle
import random
import shutil
import sys
import unittest
import warnings
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.datasets import load_wine  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from e1_support import finish, popen_in_tree, tree_bytes  # noqa: E402
from e4_support import (  # noqa: E402
    ALL_TWELVE, Base, make, np, refined_without_mpi, require_arial, synthetic_frame,
)
from test_f2_morphology import Annul, Drawn, NoDualExport  # noqa: E402
import TINTOlib  # noqa: E402
from TINTOlib.barGraph import BarGraph  # noqa: E402
from TINTOlib.bie import BIE  # noqa: E402
from TINTOlib.clusters import Clusters  # noqa: E402
from TINTOlib.combination import Combination  # noqa: E402
from TINTOlib.deepInsight import DeepInsight  # noqa: E402
from TINTOlib.distanceMatrix import DistanceMatrix  # noqa: E402
from TINTOlib.featureWrap import FeatureWrap  # noqa: E402
from TINTOlib.fotomics import Fotomics  # noqa: E402
from TINTOlib.igtd import IGTD  # noqa: E402
from TINTOlib.morphology import (  # noqa: E402
    _document_text, _probe, _reasons, _report, _summary, analyze_morphology, order_audit,
    seed_audit,
)
from TINTOlib.refined import REFINED  # noqa: E402
from TINTOlib.supertml import SuperTML  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

TITLE = "MORPHOLOGY REPORT: what your synthetic images hold"
UNAVAILABLE = "MORPHOLOGY REPORT: not available for this fit"
SECTIONS = (
    "YOUR FEATURES", "YOUR PIXELS", "LOOK AT THIS BEFORE YOU TRAIN", "ALSO WORTH KNOWING",
    "NOT CHECKED", "This describes the synthetic images.", "SEE THE COMPLETE REPORT",
    "Examples and tutorials:", "Documentation:", "Source code:", "Python package:",
    "Please cite:", "To hide this summary, use report=False.",
)
# The approved text, with the wine data and TINTO by default.
WINE_TEXT = """MORPHOLOGY REPORT: what your synthetic images hold
==================================================
TINTO (no blur, relocated): 13 features, synthetic images of 20x20 pixels, 133 training
rows.

YOUR FEATURES
  All 13 features change the synthetic image, and no two of them share a pixel.
  In this check, no feature was lost.

YOUR PIXELS
  The features change 13 of the 400 pixels (3.2%). The other 387 do not hold any
  feature. These 13 pixels do not touch each other, so it cannot be measured whether
  neighboring pixels are alike. The smallest square image size for 13 features is 4x4.

LOOK AT THIS BEFORE YOU TRAIN
  The PNG changes the meaning of the gray levels. Each synthetic image is scaled to
  its own minimum and maximum, so the same gray can mean different values in two of them.
  What to do: create the encoder with png_clip="auto", or save with format="npy".

ALSO WORTH KNOWING
  - Flips and rotations move the features: the position of a pixel says which one it is.
  - The layout can change between fits: keep the fitted encoder with your model.

This describes the synthetic images. It does not predict the performance of a model:
compare your options with validation data.

SEE THE COMPLETE REPORT: all the figures, why each thing happens and how to fix it
  from TINTOlib.morphology import analyze_morphology
  report = analyze_morphology(encoder, X_train)   # only the features of your training data
  report.save("report.html")                      # or "report.pdf"
  report.save("short.html", detail="basic")       # the essentials

Examples and tutorials: https://www.manuelcastillo.eu/blog/
Documentation:          https://tintolib.readthedocs.io/en/latest/
Source code:            https://github.com/oeg-upm/TINTOlib
Python package:         https://pypi.org/project/TINTOlib/
Please cite: Liu et al. (2025). TINTOlib. SoftwareX 32, 102444.
             https://doi.org/10.1016/j.softx.2025.102444

To hide this summary, use report=False."""
SHORT_END = """
  from TINTOlib.morphology import analyze_morphology
  report = analyze_morphology(encoder, X_train)   # only the features of your training data"""
MEANINGS = ("BarGraph", "DistanceMatrix", "Combination", "SuperTML", "FeatureWrap", "BIE")
# The variants where BP6 says that the layout is the order of the columns.
IN_ORDER = {
    "kde", "bargraph", "distance_matrix", "combination", "bie", "supertml_ef", "featurewrap",
}


def flat(text):
    return " ".join(text.split())


def section(out, title):
    """The first block under ``title``, on one line."""
    return flat(out.split(title + "\n", 1)[1].split("\n\n", 1)[0])


def in_output(encoding, action):
    """What ``action`` writes to a standard output with that encoding."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding)
    with contextlib.redirect_stdout(stream), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        action()
    stream.flush()
    return raw.getvalue().decode(encoding)


def captured(action):
    """``(what was printed, the warnings)`` of ``action()``."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        action()
    return out.getvalue(), Counter((w.category.__name__, str(w.message)) for w in caught)


def content(value):
    """``value`` as nested tuples, to compare two loaded models."""
    if isinstance(value, dict):
        return ("dict", [(content(k), content(v)) for k, v in value.items()])
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [content(v) for v in value])
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return ("objects", value.shape, [content(v) for v in value.ravel()])
        return ("array", str(value.dtype), value.shape, value.tobytes())
    if isinstance(value, (pd.DataFrame, pd.Series, pd.Index)):
        labels = list(value.columns) if isinstance(value, pd.DataFrame) else None
        return ("pandas", content(labels), content(value.to_numpy()))
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if value is None or isinstance(value, (bool, int, float, str, bytes, type)):
        return value
    if isinstance(value, np.generic):
        return ("scalar", value.dtype.str, value.tobytes())
    if hasattr(value, "__dict__") and not callable(value):
        return (type(value).__name__, content(vars(value)))
    return pickle.dumps(value)


def wine():
    """The split of the wine data behind the approved text: TRAIN with the target last."""
    frame = load_wine(as_frame=True).frame
    train, _ = train_test_split(frame, test_size=0.25, random_state=42, stratify=frame["target"])
    return train


class SummaryBase(Base):
    def setUp(self):
        super().setUp()
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("TINTOLIB_REPORT", None)

    def tearDown(self):
        plt.close("all")
        super().tearDown()

    def printed(self, model, frame, **kwargs):
        """What ``fit`` prints."""
        return captured(lambda: model.fit(frame, **kwargs))[0]

    def brief(self, model, frame):
        """The report behind the summary; ``frame`` can have the target."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(frame, report=False)
            features = frame.drop(columns="label", errors="ignore")
            return _report._analyze(model, features.copy(), brief=True)

    def check_shape(self, text):
        """ASCII, and 88 columns except code and addresses."""
        text.encode("ascii")
        long = [
            line for line in text.splitlines()
            if len(line) > 88 and not line.startswith("  report") and "https://" not in line
        ]
        self.assertEqual(long, [])


# ----------------------------------------------------------------- the twelve methods


def unsupervised(cls, **overrides):
    return lambda fmt: make(cls, format=fmt, **overrides)


BLUR = dict(image_size=(9, 9), blur=True, relocate=None, distance=1, steps=2)
# name, class, factory(format), supervised, formats
VARIANTS = [
    ("tinto", TINTO, unsupervised(TINTO), False, ("png", "npy", "both")),
    ("tinto_blur", TINTO, unsupervised(TINTO, **BLUR), False, ("both",)),
    ("igtd", IGTD, unsupervised(IGTD), False, ("both",)),
    ("refined", REFINED, unsupervised(REFINED), False, ("both",)),
    ("deepinsight", DeepInsight, unsupervised(DeepInsight), False, ("both",)),
    ("fotomics", Fotomics, unsupervised(Fotomics), False, ("both",)),
    ("kmeans", Clusters, unsupervised(Clusters), False, ("png", "npy", "both")),
    ("kmedoids", Clusters, unsupervised(Clusters, algorithm="kmedoids"), False, ("png",)),
    ("gaussianMix", Clusters, unsupervised(Clusters, algorithm="gaussianMix"), False, ("png",)),
    ("aggloKNN", Clusters, lambda fmt: Clusters(  # it admits no random_seed
        problem="unsupervised", algorithm="aggloKNN", n_clusters=4, format=fmt
    ), False, ("png",)),
    ("factor", Clusters, unsupervised(Clusters, algorithm="factor"), False, ("png",)),
    ("kde", Clusters, lambda fmt: Clusters(
        problem="unsupervised", algorithm="kde", metric="euclidean", format=fmt
    ), False, ("png",)),
    ("mixMethod", Clusters, unsupervised(
        Clusters, algorithm="mixMethod", ensamMethod=["kmeans", "gaussianMix"]
    ), False, ("png",)),
    ("bargraph", BarGraph, unsupervised(BarGraph), False, ("png", "npy", "both")),
    ("distance_matrix", DistanceMatrix, unsupervised(DistanceMatrix), False, ("both",)),
    ("combination", Combination, unsupervised(Combination), False, ("both",)),
    ("bie", BIE, unsupervised(BIE, correlated=False), False, ("png", "npy", "both")),
    ("bie_correlated", BIE, unsupervised(BIE, problem="classification"), True, ("png",)),
    ("supertml_ef", SuperTML, unsupervised(SuperTML), False, ("both",)),
    ("supertml_vf", SuperTML, unsupervised(
        SuperTML, problem="classification", feature_importance=True
    ), True, ("png",)),
    ("featurewrap", FeatureWrap, unsupervised(FeatureWrap), False, ("both",)),
]


class NothingChangesTests(SummaryBase):
    def run_once(self, factory, fmt, frame, report):
        """One ``fit_transform`` and one ``transform``, always in the same folders."""
        folder, after = self.root / "out", self.root / "after"
        saved, work = self.root / "model.pkl", self.root / "work"
        for path in (folder, after, work):
            shutil.rmtree(path, ignore_errors=True)
        work.mkdir()
        previous = os.getcwd()
        os.chdir(work)
        try:
            np.random.seed(5)
            random.seed(5)
            model = factory(fmt)
            out, caught = captured(
                lambda: model.fit_transform(frame.copy(), str(folder), report=report)
            )
            states = content(np.random.get_state()), random.getstate()
            figures = plt.get_fignums()
            left = sorted(p.name for p in work.iterdir())
        finally:
            os.chdir(previous)
        model.saveHyperparameters(str(saved))
        with open(saved, "rb") as file:
            loaded = content(pickle.load(file))
        fitted = content(model.fitted_state_)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.transform(frame.copy(), str(after))
        return {
            "out": out, "warnings": caught, "random": states, "figures": figures, "left": left,
            "saved": loaded, "fitted": fitted,
            "files": tree_bytes(folder), "after": tree_bytes(after),
        }

    def test_the_twelve_methods(self):
        self.assertEqual({entry[1] for entry in VARIANTS}, set(ALL_TWELVE))
        for name, cls, factory, supervised, formats in VARIANTS:
            for fmt in formats:
                with self.subTest(name, format=fmt):
                    require_arial(self, cls)
                    frame = synthetic_frame(40, 8, 701, target=supervised)
                    patcher = refined_without_mpi() if cls is REFINED else contextlib.nullcontext()
                    with patcher:
                        without = self.run_once(factory, fmt, frame, False)
                        with_it = self.run_once(factory, fmt, frame, True)
                    for key in ("files", "after", "saved", "fitted", "random"):
                        self.assertEqual(with_it[key], without[key], key)
                    self.assertTrue(without["files"])
                    self.assertEqual((without["left"], with_it["left"]), ([], []))
                    self.assertEqual((without["figures"], with_it["figures"]), ([], []))
                    self.assertEqual(with_it["warnings"] - without["warnings"], Counter())
                    self.assertNotIn("MORPHOLOGY", without["out"])
                    out = with_it["out"]
                    self.assertEqual(out.count("MORPHOLOGY REPORT"), 1)
                    self.assertNotIn(UNAVAILABLE, out)
                    self.assertIn(TITLE, out)
                    self.assertNotIn("`", out)
                    self.check_shape(out)
                    meaning = cls.__name__ in MEANINGS
                    self.assertEqual("What a pixel means:" in out, meaning)
                    clusters = cls is Clusters and name != "kde"
                    self.assertEqual("Each synthetic image has " in flat(out), clusters)

    def test_fit_prints_once_and_changes_nothing(self):
        frame = synthetic_frame(40, 8, 702)
        first, second = make(TINTO), make(TINTO)
        self.assertEqual(self.printed(first, frame, report=False), "")
        out = self.printed(second, frame)
        self.assertEqual(out.count(TITLE), 1)
        self.assertEqual(content(second.fitted_state_), content(first.fitted_state_))
        self.assertEqual(
            content(second.transform_to_arrays(frame)), content(first.transform_to_arrays(frame))
        )


class TransformerTests(SummaryBase):
    class Counting:
        """Keeps every call that it receives."""

        def __init__(self):
            self.calls = []

        def fit_transform(self, x, y=None):
            self.calls.append("fit_transform")
            return np.array(x, dtype=np.float64)

        def transform(self, x):
            self.calls.append("transform")
            return np.array(x, dtype=np.float64)

    class InPlace:
        """Changes the frame that ``fit_transform`` receives, as ``copy=False`` can do."""

        def fit_transform(self, x, y=None):
            x.iloc[:, :] = x.to_numpy() * 0.5
            return x.to_numpy().copy()

        def transform(self, x):
            return np.array(x, dtype=np.float64) * 0.5

    def test_the_transformer_of_the_encoder_is_not_called(self):
        frame = synthetic_frame(30, 4, 711)
        calls = []
        for report in (False, True):
            model = make(TINTO, transformer=self.Counting())
            captured(lambda: model.fit(frame, report=report))
            calls.append(model.transformer.calls)
        self.assertIn("fit_transform", calls[0])
        self.assertEqual(calls[1], calls[0])

    def test_the_summary_gets_the_values_from_before_the_transformer(self):
        for method in ("fit", "fit_transform"):
            with self.subTest(method):
                frame = synthetic_frame(30, 4, 712)
                seen, original = [], _report._analyze

                def spy(encoder, X_train, **kwargs):
                    seen.append(X_train.copy())
                    return original(encoder, X_train, **kwargs)

                model = make(TINTO, transformer=self.InPlace())
                arguments = [frame.copy()]
                if method == "fit_transform":
                    arguments.append(str(self.folder()))
                with patch.object(_report, "_analyze", spy):
                    out = captured(lambda: getattr(model, method)(*arguments))[0]
                self.assertNotIn(UNAVAILABLE, out)
                self.assertEqual(len(seen), 1)
                pd.testing.assert_frame_equal(seen[0], frame)


# ----------------------------------------------------------------- the text


class WineTests(SummaryBase):
    def encoder(self):
        return TINTO(problem="classification", random_seed=42)

    def test_the_approved_text(self):
        train = wine()
        self.assertEqual(train.shape, (133, 14))
        out = self.printed(self.encoder(), train)
        self.assertEqual(flat(out), flat(WINE_TEXT))
        self.check_shape(out)
        places = [out.index(part) for part in SECTIONS if part != "NOT CHECKED"]
        self.assertEqual(places, sorted(places))

    def test_the_code_of_the_summary_runs_as_it_is(self):
        train = wine()
        encoder = self.encoder()
        out = self.printed(encoder, train)
        lines = out.split("SEE THE COMPLETE REPORT", 1)[1].splitlines()[1:5]
        code = "\n".join(line[2:] for line in lines)
        previous = os.getcwd()
        os.chdir(self.root)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exec(code, {"encoder": encoder, "X_train": train.drop(columns="target")})
        finally:
            os.chdir(previous)
        self.assertTrue((self.root / "report.html").is_file())
        self.assertTrue((self.root / "short.html").is_file())


class FeatureSentenceTests(SummaryBase):
    """5.3: the sentences about the features."""

    def test_shared_and_lost(self):
        frame = synthetic_frame(30, 8, 721)
        out = self.printed(make(TINTO, image_size=(2, 2), relocate=None), frame)
        self.assertIn("of 8 features share their pixel with others.", flat(out))
        self.assertIn("features change the synthetic image: see why below.", flat(out))
        self.assertIn("never reach", flat(out))
        self.assertNotIn("no two of them share a pixel", flat(out))
        self.assertNotIn("In this check, no feature was lost.", flat(out))

    def test_a_constant_feature(self):
        frame = synthetic_frame(30, 8, 722)
        frame["f2"] = 0.5
        out = flat(self.printed(make(TINTO), frame))
        self.assertIn(
            "7 of 8 features change the synthetic image, and no two of them share a pixel.", out
        )
        self.assertIn("1 is constant in the rows: f2.", out)
        self.assertNotIn("In this check, no feature was lost.", out)

    def test_no_observed_influence_and_not_evaluable(self):
        frame = synthetic_frame(30, 3, 723)
        cells = [[(0, 0)], [(0, 1)], [(1, 0)]]
        report = self.brief(Drawn(cells, (2, 2), transformer=Annul()), frame)
        out = flat(_summary.compose(report))
        self.assertIn("1 had no observed influence: f2.", out)
        report.features.loc[0, "state"] = "not_evaluable"
        out = flat(_summary.compose(report))
        self.assertIn("1 could not be evaluated: f0.", out)


class NamesTests(SummaryBase):
    """The names of the data stay as they are written, if the output can write them."""

    def frame(self):
        frame = synthetic_frame(30, 3, 724)
        frame.columns = ["ñandú " + "x" * 120, "b", "c"]
        frame.iloc[:, 0] = 0.5
        return frame

    def test_an_utf8_output(self):
        model = make(TINTO)
        out = in_output("utf-8", lambda: model.fit(self.frame()))
        self.assertEqual(out.count(TITLE), 1)
        self.assertIn("ñandú", out)
        self.assertNotIn("\\xf1", out)

    def test_an_ascii_output(self):
        model = make(TINTO)
        out = in_output("ascii", lambda: model.fit(self.frame()))
        self.assertEqual(out.count("MORPHOLOGY REPORT"), 1)
        self.assertNotIn(UNAVAILABLE, out)
        self.assertIn("\\xf1and\\xfa", out)
        self.assertTrue(model._fitted)
        self.check_shape(out)

    def test_the_short_text(self):
        for encoding, name in (("utf-8", "ñandú"), ("ascii", "\\xf1and\\xfa")):
            with self.subTest(encoding):
                model = make(TINTO)
                with patch.object(_report, "_analyze", side_effect=RuntimeError("ñandú")):
                    out = in_output(encoding, lambda: model.fit(synthetic_frame(30, 4, 725)))
                self.assertEqual(out.count(UNAVAILABLE), 1)
                self.assertIn(f"(RuntimeError: {name}).", flat(out))
                self.assertTrue(model._fitted)


class PixelSentenceTests(SummaryBase):
    """5.2 and 5.4: the header and the pixels."""

    def test_one_pixel_left(self):
        out = flat(self.printed(make(TINTO, image_size=(2, 2)), synthetic_frame(30, 3, 731)))
        self.assertIn("The other one does not hold any feature.", out)
        self.assertIn("On these pixels, Moran's I is", out)
        self.assertIn("Moran's I would be -0.50 on average.", out)
        self.assertIn(
            "Neighboring pixels tend to be alike when Moran's I is above that value and Geary's "
            "C is below 1.", out,
        )
        self.assertNotIn("The smallest square", out)

    def test_no_pixel_left(self):
        out = flat(self.printed(make(TINTO, image_size=(2, 2)), synthetic_frame(30, 4, 732)))
        self.assertIn("The features change 4 of the 4 pixels (100%).", out)
        self.assertNotIn("do not hold any", out)

    def test_an_image_size_that_is_too_small(self):
        model = make(TINTO, image_size=(2, 2), relocate=None)
        out = flat(self.printed(model, synthetic_frame(30, 8, 733)))
        self.assertIn(
            "The image size is too small to give each of the 8 features its own pixel.", out
        )

    def test_a_count_that_is_not_exact(self):
        cells = [[(0, 0)], [(0, 1)], [(1, 0)]]
        model = Drawn(cells, (2, 2), transformer=Annul())
        out = flat(self.printed(model, synthetic_frame(30, 3, 734)))
        self.assertIn("In this check, the features change 2 of the 4 pixels (50%).", out)
        self.assertIn("No change was seen in the other 2.", out)

    def test_several_channels(self):
        out = flat(self.printed(make(Combination), synthetic_frame(30, 8, 736)))
        self.assertIn("On these pixels, by channel: R, Moran's I ", out)
        self.assertIn(" at random) and Geary's C ", out)
        self.assertIn("; G, Moran's I ", out)
        self.assertEqual(out.count("Neighboring pixels tend to be alike when"), 1)
        self.assertIn(_document_text.SUMMARY_SPATIAL_READ_CHANNELS, out)
        self.assertNotIn("could not be computed in channel", out)

    def test_blur(self):
        out = flat(self.printed(make(TINTO, **BLUR), synthetic_frame(30, 8, 737)))
        self.assertIn(_document_text.SPATIAL_BLUR, out)

    def test_fewer_rows_drawn(self):
        with patch.object(_report, "_BRIEF_ROWS", 30):
            out = flat(self.printed(make(TINTO), synthetic_frame(40, 4, 738)))
        self.assertIn("40 training rows, 30 of them drawn.", out)

    def test_the_header_with_zoom(self):
        out = flat(self.printed(make(TINTO, zoom=2), synthetic_frame(30, 4, 739)))
        self.assertIn(
            "4 features, synthetic images of 6x6 pixels before zoom, 30 training rows.", out
        )


class ProblemSentenceTests(SummaryBase):
    """5.5: what to look at before training."""

    def test_no_problem(self):
        cells = [[(0, 0)], [(0, 1)], [(1, 0)]]
        out = self.printed(Drawn(cells, (2, 2)), synthetic_frame(30, 3, 741))
        self.assertIn("No problem was found in what was checked.", out)
        self.assertNotIn("ALSO WORTH KNOWING", out)
        self.assertNotIn("What to do:", out)

    def test_the_limits_of_the_png(self):
        frame = synthetic_frame(30, 4, 742)
        out = flat(self.printed(make(TINTO, transformer=None), frame))
        self.assertIn("create the encoder with png_clip=(", out)
        self.assertNotIn('png_clip="auto"', out)

    def test_a_color_map(self):
        out = flat(self.printed(make(TINTO, cmap="viridis"), synthetic_frame(30, 4, 743)))
        self.assertIn("The PNG changes the meaning of the colors.", out)
        self.assertIn("so the same color can mean different values", out)
        self.assertIn(_document_text.SUMMARY_BP12, out)

    def test_without_limits(self):
        model = make(TINTO, transformer=None)
        with patch.object(_report, "_BRIEF_STAGE_SECONDS", 1e-9):
            out = flat(self.printed(model, synthetic_frame(30, 4, 744)))
        self.assertIn('What to do: save with format="npy".', out)

    def test_two_problems(self):
        model = make(TINTO, image_size=(2, 2), relocate=None)
        out = self.printed(model, synthetic_frame(30, 8, 745))
        self.assertIn("Some features do not reach the synthetic image.", flat(out))
        self.assertIn("The complete report has the code.", flat(out))
        section = out.split("LOOK AT THIS BEFORE YOU TRAIN\n", 1)[1]
        section = section.split("\nALSO WORTH KNOWING", 1)[0]
        self.assertGreaterEqual(len(section.strip("\n").split("\n\n")), 2)
        self.assertNotIn("`", out)


class OtherSentenceTests(SummaryBase):
    """5.6: what is also worth knowing."""

    def lines(self, out):
        section = out.split("ALSO WORTH KNOWING\n", 1)[1].split("\n\n", 1)[0]
        return [flat(line) for line in section.split("  - ")[1:]]

    def test_blur_and_attributions(self):
        lines = self.lines(self.printed(make(TINTO, **BLUR), synthetic_frame(30, 8, 751)))
        self.assertEqual(lines, [
            _document_text.SUMMARY_BP11, _document_text.SUMMARY_BP6,
            _document_text.SUMMARY_BP9, _document_text.SUMMARY_BP3,
        ])

    def test_the_cells_of_clusters(self):
        texts = _document_text
        rows, factor = texts.SUMMARY_CLUSTER_PIXELS, texts.SUMMARY_FACTOR_PIXELS
        mixed = dict(algorithm="mixMethod")
        cases = (  # settings, start of the features, start of the pixels, what moves
            (dict(n_clusters=5), rows,
             "Each synthetic image has 9 pixels for 5 clusters. The other 4 are empty.",
             "clusters"),
            (dict(algorithm="factor"), factor,
             "Each synthetic image has 4 pixels for 4 latent factors.", "latent factors"),
            (dict(mixed, ensamMethod=["kmeans", "gaussianMix"]), rows,
             "Each synthetic image has 4 pixels for 4 clusters.", "clusters"),
            (dict(mixed, ensamMethod=["kmeans", "factor"]),
             rows + " In channel G, each pixel is one latent factor.",
             "Each synthetic image has 4 pixels for 4 clusters or factors.",
             "clusters or factors"),
            (dict(mixed, ensamMethod=["factor", "kmeans"]),
             rows + " In channel R, each pixel is one latent factor.",
             "Each synthetic image has 4 pixels for 4 clusters or factors.",
             "clusters or factors"),
        )
        frame = synthetic_frame(60, 8, 752)
        for settings, features, pixels, moved in cases:
            with self.subTest(**settings):
                out = self.printed(make(Clusters, **settings), frame)
                self.assertNotIn(UNAVAILABLE, out)
                self.assertNotIn("What a pixel means", out)
                self.assertTrue(section(out, "YOUR FEATURES").startswith(features))
                found = section(out, "YOUR PIXELS")
                self.assertTrue(found.startswith(pixels), found)
                self.assertNotIn("features", found)
                self.assertNotIn("groups", found)
                # mixMethod leaves B empty with two algorithms: it is not mentioned
                self.assertNotRegex(found, r"computed in channels? [^.]*B")
                lines = self.lines(out)
                self.assertIn(texts.SUMMARY_BP11_CLUSTERS.format(things=moved), lines)
                self.assertNotIn(texts.SUMMARY_BP11, lines)
                self.assertNotIn(texts.SUMMARY_BP9, lines)
                self.assertEqual([line for line in lines if "not a feature" in line], [])

    def test_kde_keeps_one_pixel_for_each_feature(self):
        model = Clusters(problem="unsupervised", algorithm="kde", metric="euclidean")
        out = self.printed(model, synthetic_frame(60, 8, 753))
        self.assertNotIn("CLUSTERS groups rows", flat(out))
        self.assertNotIn("Each synthetic image has ", flat(out))
        self.assertNotIn("What a pixel means", out)
        self.assertIn(_document_text.SUMMARY_BP11, self.lines(out))

class NotCheckedTests(SummaryBase):
    """5.7 and the limits of 4.3."""

    THREE = (
        "This summary has a limit of about 30 seconds, so it left out: the probe of the "
        "features, the TRAIN rows and the batch check. The complete report has more time."
    )

    def test_each_stage_above_its_estimate(self):
        with patch.object(_report, "_BRIEF_STAGE_SECONDS", 1e-9):
            out = self.printed(make(TINTO), synthetic_frame(30, 8, 761))
        text = flat(out)
        self.assertIn(
            "8 features, synthetic images of 6x6 pixels, 30 training rows, none of them drawn.",
            text,
        )
        self.assertIn(
            "The features were not checked one by one: it takes longer than this summary "
            "allows.", text,
        )
        self.assertIn(self.THREE, text)
        self.assertNotIn("In this check, no feature was lost.", text)
        places = [out.index(part) for part in ("NOT CHECKED", "This describes")]
        self.assertEqual(places, sorted(places))

    def test_no_stage_starts_after_thirty_seconds(self):
        ticks = iter([0.0])
        with patch.object(_report, "_clock", lambda: next(ticks, 100.0)):
            out = flat(self.printed(make(TINTO), synthetic_frame(30, 8, 762)))
        self.assertIn(self.THREE, out)
        self.assertNotIn(UNAVAILABLE, out)

    def test_only_the_stages_after_the_probe(self):
        ticks = iter([0.0, 0.0])  # the start and the probe are in time
        with patch.object(_report, "_clock", lambda: next(ticks, 100.0)):
            out = flat(self.printed(make(TINTO), synthetic_frame(30, 8, 763)))
        self.assertIn(
            "left out: the probe of the exported PNG files, the TRAIN rows and the batch "
            "check.", out,
        )
        self.assertNotIn(UNAVAILABLE, out)

    def test_a_reason_that_is_not_time(self):
        with patch.object(_probe, "_PROBE_BYTES", 1):
            out = flat(self.printed(make(TINTO), synthetic_frame(30, 8, 764)))
        why = _reasons.sentence("too_many_features_to_probe")
        self.assertIn(f"The probe of the features: {why}.", out)
        self.assertIn("The features were not checked one by one.", out)
        self.assertNotIn("This summary has a limit", out)

    def test_without_a_canvas_and_without_png(self):
        cells = [[(0, 0)], [(0, 1)], [(1, 0)]]
        with patch.object(_report, "_clock", lambda ticks=iter([0.0]): next(ticks, 100.0)):
            out = flat(self.printed(Drawn(cells, (2, 2)), synthetic_frame(30, 3, 765)))
        self.assertIn("Drawn: 3 features, 30 training rows, none of them drawn.", out)
        self.assertNotIn("PNG files", out)
        self.assertNotIn(UNAVAILABLE, out)


class SummaryWordsTests(SummaryBase):
    """The changes of the text after the first run."""

    def test_nothing_is_said_twice(self):
        frame = synthetic_frame(30, 8, 801)
        frame["f2"] = 0.5
        out = self.printed(make(TINTO, image_size=(2, 2), relocate=None), frame)
        self.assertRegex(
            section(out, "YOUR FEATURES"),
            r"^\d of 8 features change the synthetic image: see why below\. "
            r"1 is constant in the rows: f2\.$",
        )
        self.assertIn("never reach", flat(out))
        self.assertIn("share their pixel with others.", flat(out))

    def test_nothing_is_said_twice_without_the_probe(self):
        model = make(TINTO, image_size=(2, 2), relocate=None)
        with patch.object(_report, "_BRIEF_STAGE_SECONDS", 1e-9):
            out = self.printed(model, synthetic_frame(30, 8, 802))
        self.assertEqual(section(out, "YOUR FEATURES"), _document_text.SUMMARY_UNPROBED_TIME)
        self.assertIn("share their pixel with others.", flat(out))

    def test_every_feature_represented_and_some_share_a_pixel(self):
        model = make(DeepInsight, image_size=(2, 2), relocate=None)
        report = self.brief(model, synthetic_frame(30, 8, 810))
        self.assertEqual(report.features["state"].tolist(), ["represented"] * 8)
        self.assertGreater(report.assignment["n_features_in_collisions"], 0)
        out = _summary.compose(report)
        self.assertEqual(
            section(out, "YOUR FEATURES"),
            "All 8 features change the synthetic image, but some of them share a pixel: see "
            "below.",
        )
        self.assertIn("share their pixel with others.", flat(out))

    def test_the_pixels_that_hold_a_cluster(self):
        mixed = dict(algorithm="mixMethod")
        cases = (  # settings, how the sentence starts with 4 pixels or more left empty
            (dict(), "On the pixels with a cluster, Moran's I is "),
            (dict(algorithm="factor"), "On the pixels with a latent factor, Moran's I is "),
            (dict(mixed, ensamMethod=["kmeans", "kmedoids"]),
             "On the pixels with a cluster, by channel: R, "),
            (dict(mixed, ensamMethod=["kmeans", "factor"]),
             "On the pixels with a cluster or factor, by channel: R, "),
        )
        frame = synthetic_frame(60, 8, 811)
        for settings, start in cases:
            with self.subTest(**settings):
                # 5 clusters in 3x3 pixels leave 4 empty; 4 clusters in 2x2 leave none
                out = self.printed(make(Clusters, n_clusters=5, **settings), frame)
                found = section(out, "YOUR PIXELS")
                self.assertIn("The other 4 are empty. " + start, found)
                self.assertNotIn("On these pixels", found)
                out = self.printed(make(Clusters, n_clusters=4, **settings), frame)
                found = section(out, "YOUR PIXELS")
                self.assertNotIn("are empty.", found)
                self.assertNotIn("On the pixels with", found)
                self.assertIn("On these pixels, ", found)

    def test_channels_without_statistics(self):
        report = self.brief(make(Combination), synthetic_frame(30, 8, 803))
        spatial = report.spatial
        read = _document_text.SUMMARY_SPATIAL_READ_CHANNELS
        spatial.loc[(spatial["domain"] == "J") & (spatial["channel"] == "G"), "quality"] = (
            "not_evaluable"
        )
        out = flat(_summary.compose(report))
        self.assertIn(f"It could not be computed in channel G. {read}", out)
        self.assertNotIn("G, Moran's I", out)
        spatial.loc[(spatial["domain"] == "J") & (spatial["channel"] == "B"), "quality"] = (
            "not_evaluable"
        )
        out = flat(_summary.compose(report))
        self.assertIn(f"It could not be computed in channels G and B. {read}", out)

    def test_blur_keeps_the_centers_apart(self):
        model = TINTO(problem="classification", random_seed=42, blur=True)
        out = flat(self.printed(model, wine()))
        self.assertIn(
            "All 13 features change the synthetic image, and no two of them have the same "
            "center.", out,
        )
        self.assertNotIn("share a pixel", out)

    def test_the_order_of_the_columns(self):
        for name, cls, factory, supervised, formats in VARIANTS:
            with self.subTest(name):
                require_arial(self, cls)
                frame = synthetic_frame(40, 8, 804, target=supervised)
                patcher = refined_without_mpi() if cls is REFINED else contextlib.nullcontext()
                with patcher:
                    report = self.brief(factory(formats[0]), frame)
                out = flat(_summary.compose(report))
                self.assertEqual(_document_text.SUMMARY_BP6_ORDER in out, name in IN_ORDER)
                self.assertEqual(
                    _document_text.SUMMARY_BP6 in out, name not in IN_ORDER | {"aggloKNN"}
                )

    def test_one_pixel_without_a_change(self):
        cells = [[(0, 0)], [(0, 1)], [(1, 0)], [(1, 1)]]
        model = Drawn(cells, (2, 2), transformer=Annul())
        out = flat(self.printed(model, synthetic_frame(30, 4, 805)))
        self.assertIn("In this check, the features change 3 of the 4 pixels (75%).", out)
        self.assertIn("No change was seen in the other one.", out)

    def test_what_to_do_goes_on_in_lower_case(self):
        report = self.brief(make(TINTO), synthetic_frame(30, 4, 806))
        note = dict(
            id="BP1", title="A title", problem="What happens.",
            what_to_do="Use a larger `image_size`.", code=None,
        )
        self.assertEqual(
            _summary._problem(report, note),
            ["A title. What happens.", "What to do: use a larger image_size."],
        )
        note["what_to_do"] = "TINTOlib does it."
        self.assertEqual(_summary._problem(report, note)[1], "What to do: TINTOlib does it.")

    def test_the_pixels_of_a_bar(self):
        sentence = "of the bar of one feature, which is longer when the value is larger."
        frame = synthetic_frame(30, 4, 807)
        model = make(BarGraph)
        out = self.printed(model, frame)
        self.assertIn(f"What a pixel means: part {sentence}", flat(out))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = analyze_morphology(model, frame)
        self.assertIn(f"Part {sentence}", flat(report.to_text()))

    def test_no_text_says_canvas(self):
        seen = set()
        for name, cls, factory, supervised, formats in VARIANTS:
            if cls in seen:
                continue
            seen.add(cls)
            with self.subTest(name):
                require_arial(self, cls)
                frame = synthetic_frame(40, 8, 808, target=supervised)
                patcher = refined_without_mpi() if cls is REFINED else contextlib.nullcontext()
                with patcher:
                    self.check_words(factory(formats[0]), frame)
        self.assertEqual(seen, set(ALL_TWELVE))

    def test_no_text_says_canvas_when_it_is_too_small(self):
        model = make(TINTO, image_size=(2, 2), relocate=None)
        summary = self.check_words(model, synthetic_frame(30, 8, 809))
        self.assertIn("What to do: use an image size with at least 8 pixels.", flat(summary))

    def check_words(self, model, frame):
        """The summary and both texts of the report; ``canvas`` is only a name of the code."""
        summary = self.printed(model, frame)
        features = frame.drop(columns="label", errors="ignore")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = analyze_morphology(model, features)
        self.assertNotIn(UNAVAILABLE, summary)
        for text in (summary, report.to_text(), report.to_text(detail="basic")):
            self.assertNotIn("canvas", text.replace("canvas_sizes()", "").lower())
        return summary


class AuditedSummaryTests(SummaryBase):
    """The sentences changed after the audit of the reports."""

    HELD = "Some of them can hold a feature that is constant in these rows."
    HELD_ONE = "It can hold a feature that is constant in these rows."

    def test_a_pixel_of_a_constant_feature_is_not_said_to_be_empty(self):
        for features, image_size, sentence, held in (
            (8, (6, 6), "The other 29 did not change.", self.HELD),
            (4, (2, 2), "The other one did not change.", self.HELD_ONE),
        ):
            with self.subTest(features=features):
                frame = synthetic_frame(30, features, 901)
                frame["f1"] = 0.5
                out = flat(self.printed(make(TINTO, image_size=image_size), frame))
                self.assertIn(f"{sentence} {held}", out)
                self.assertNotIn("hold any feature", out)

    def test_blur_leaves_no_smallest_size(self):
        out = self.printed(make(TINTO, **BLUR), synthetic_frame(30, 8, 902))
        self.assertNotIn("The smallest square", flat(out))
        small = dict(BLUR, image_size=(2, 2))  # too few pixels is still said
        out = self.printed(make(TINTO, **small), synthetic_frame(30, 8, 902))
        self.assertIn("too small to give each of the 8 features", flat(out))

    def test_the_scale_of_each_row(self):
        start = {DistanceMatrix: "Each row has", Combination: "In channels R and B, each row has"}
        end = (
            ' its own scale, also with format="npy": the same gray can mean different values in '
            "two synthetic images."
        )
        for cls, first in start.items():
            with self.subTest(cls.__name__):
                out = self.printed(make(cls), synthetic_frame(30, 8, 903))
                lines = out.split("ALSO WORTH KNOWING\n", 1)[1].split("\n\n", 1)[0]
                self.assertEqual(flat(lines.split("  - ")[1]), first + end)

    def test_rows_that_cannot_be_measured(self):
        frame = pd.DataFrame({
            "a": [0.0, 0.1, 0.9, 0.05, 0.6], "b": [0.2, 0.9, 1.0, 0.95, 0.6],
        })
        model = make(DistanceMatrix, transformer=None)  # the last row gives 0 / 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(frame.iloc[:4], report=False)
            report = _report._analyze(model, frame.copy(), brief=True)
        self.assertEqual((report.rows["n_drawn"], report.rows["n_invalid"]), (5, 1))
        self.assertIn(
            "1 of the 5 rows drawn gave values that are not finite and are left out.",
            flat(_summary.compose(report)),
        )

    def test_neighbors_without_a_value(self):
        report = self.brief(make(TINTO, image_size=(2, 2)), synthetic_frame(30, 4, 904))
        sentence = "It could not be computed whether neighboring pixels are alike."
        self.assertNotIn(sentence, flat(_summary.compose(report)))
        report.spatial.loc[report.spatial["domain"] == "J", "quality"] = "not_evaluable"
        out = flat(_summary.compose(report))
        self.assertIn(sentence, out)
        self.assertNotIn("Moran's I", out)

    def test_a_random_value_that_rounds_to_zero(self):
        report = self.brief(make(TINTO, image_size=(2, 2)), synthetic_frame(30, 4, 905))
        report.spatial.loc[report.spatial["domain"] == "J", "nodes"] = 401  # -1 / 400
        self.assertIn(
            "Moran's I would be about 0 on average.", flat(_summary.compose(report))
        )

    def test_the_channels_of_the_changed_pixels(self):
        out = flat(self.printed(make(Combination), synthetic_frame(30, 8, 906)))
        self.assertRegex(out, r"of the 64 pixels \([\d.]+%\), in at least one channel\.")
        out = flat(self.printed(make(TINTO), synthetic_frame(30, 8, 906)))
        self.assertNotIn("in at least one channel", out)


# ----------------------------------------------------------------- silence and arguments


class SilenceTests(SummaryBase):
    def test_transform_prints_nothing(self):
        frame = synthetic_frame(30, 4, 771)
        model = make(TINTO)
        captured(lambda: model.fit(frame))
        folder = str(self.folder())
        self.assertEqual(captured(lambda: model.transform(frame, folder))[0], "")
        self.assertEqual(captured(lambda: model.transform_to_arrays(frame))[0], "")

    def test_the_variable(self):
        frame = synthetic_frame(30, 4, 772)
        os.environ["TINTOLIB_REPORT"] = "0"
        self.assertEqual(self.printed(make(TINTO), frame, report=True), "")
        out = captured(lambda: make(TINTO).fit_transform(frame, str(self.folder())))[0]
        self.assertEqual(out, "")
        os.environ["TINTOLIB_REPORT"] = "1"
        self.assertIn(TITLE, self.printed(make(TINTO), frame))
        self.assertEqual(self.printed(make(TINTO), frame, report=False), "")

    def test_silence_does_not_import_the_module(self):
        tree = Path(TINTOlib.__file__).resolve().parents[1]
        code = """
import os
import numpy as np
import pandas as pd
from TINTOlib.tinto import TINTO
frame = pd.DataFrame(np.random.default_rng(1).uniform(size=(20, 4)), columns=list("abcd"))
settings = dict(problem="unsupervised", image_size=(6, 6))
TINTO(**settings).fit(frame, report=False)
TINTO(**settings).fit_transform(frame, "out", report=False)
os.environ["TINTOLIB_REPORT"] = "0"
TINTO(**settings).fit(frame)
print("TINTOlib.morphology" in sys.modules)
"""
        out = finish(popen_in_tree(tree, code, [], self.root))
        self.assertEqual(out.strip(), "False")

    def test_the_audits_print_nothing(self):
        class Plain(TINTO):
            def fit(self, data):
                return super().fit(data)

        frame = synthetic_frame(20, 4, 773)
        settings = dict(problem="unsupervised", image_size=(6, 6))
        for make_one in (TINTO, Plain):
            with self.subTest(make_one.__name__):
                out = captured(lambda: order_audit(
                    lambda: make_one(**settings), frame, n_permutations=1, max_rows=8
                ))[0]
                self.assertEqual(out, "")
                out = captured(lambda: seed_audit(
                    lambda seed: make_one(random_seed=seed, **settings), frame, seeds=(1, 2),
                    max_rows=8,
                ))[0]
                self.assertEqual(out, "")
        self.assertIn(TITLE, captured(lambda: Plain(**settings).fit(frame))[0])

    def test_a_class_without_dual_export(self):
        model = NoDualExport()
        self.assertEqual(self.printed(model, synthetic_frame(12, 3, 774)), "")
        self.assertTrue(model._fitted)


class ArgumentTests(SummaryBase):
    def test_only_bool(self):
        for cls in (TINTO, IGTD, DistanceMatrix, Combination, BarGraph, SuperTML):
            require_arial(self, cls)
            frame = synthetic_frame(20, 8, 781)
            model = make(cls)
            captured(lambda: model.fit(frame, report=False))
            before = content(model.transform_to_arrays(frame))
            for value in (1, "yes", None):
                with self.subTest(cls=cls.__name__, value=value):
                    folder = self.folder()
                    with self.assertRaisesRegex(TypeError, "report must be True or False"):
                        model.fit(frame, report=value)
                    with self.assertRaisesRegex(TypeError, "report must be True or False"):
                        model.fit_transform(frame, str(folder), report=value)
                    self.assertFalse(folder.exists())
                    self.assertTrue(model._fitted)
                    self.assertEqual(content(model.transform_to_arrays(frame)), before)


# ----------------------------------------------------------------- what cannot be done


class FailureTests(SummaryBase):
    def short(self, why, last="To see the error or try again:"):
        return flat(
            f"{UNAVAILABLE} ({why}). The encoder is fitted and works as usual. {last}" + SHORT_END
        )

    def fitted(self, frame, **patched):
        model = make(TINTO)
        out = self.printed(model, frame)
        self.assertTrue(model._fitted)
        self.assertEqual(len(model.transform_to_arrays(frame)), len(frame))
        return model, out

    def test_an_error_in_the_analysis_or_in_the_text(self):
        frame = synthetic_frame(30, 4, 791)
        for target in ((_report, "_analyze"), (_summary, "compose")):
            with self.subTest(target[1]):
                with patch.object(*target, side_effect=RuntimeError("boom\nand more")):
                    _, out = self.fitted(frame)
                self.assertEqual(flat(out), self.short("RuntimeError: boom"))
                self.check_shape(out)

    def test_a_long_message_is_cut(self):
        frame = synthetic_frame(30, 4, 792)
        with patch.object(_report, "_analyze", side_effect=ValueError("x" * 500)):
            _, out = self.fitted(frame)
        # 120 characters of motive: "ValueError: " and then the start of the message.
        self.assertEqual(out.count("x"), 120 - len("ValueError: "))
        self.check_shape(out)

    def test_the_short_code_runs(self):
        frame = synthetic_frame(30, 4, 793)
        with patch.object(_report, "_analyze", side_effect=RuntimeError("boom")):
            model, out = self.fitted(frame)
        code = "\n".join(line[2:] for line in out.strip("\n").splitlines()[-2:])
        found = {"encoder": model, "X_train": frame}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(code, found)
        self.assertEqual(len(found["report"].features), 4)

    def test_print_fails(self):
        frame = synthetic_frame(30, 4, 794)
        with patch.object(_summary, "print", create=True, side_effect=OSError("closed")):
            _, out = self.fitted(frame)
        self.assertEqual(out, "")

    def test_keyboard_interrupt_goes_through(self):
        model = make(TINTO)
        with patch.object(_report, "_analyze", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                captured(lambda: model.fit(synthetic_frame(30, 4, 795)))

    def test_more_than_the_limit_of_memory(self):
        frame = synthetic_frame(30, 4, 796)
        with patch.object(_report, "_BRIEF_BYTES", 1), \
                patch.object(_report, "_analyze") as analysis:
            _, out = self.fitted(frame)
        analysis.assert_not_called()
        self.assertEqual(
            flat(out),
            self.short("the training data take more than 1 GiB", "To analyze them:"),
        )

    def test_one_row(self):
        cells = [[(0, 0)], [(0, 1)], [(1, 0)]]
        model = Drawn(cells, (2, 2))
        out = self.printed(model, synthetic_frame(1, 3, 797))
        self.assertEqual(flat(out), self.short("it needs at least two rows"))


class PublicFunctionTests(SummaryBase):
    def test_analyze_morphology_keeps_its_figures_data(self):
        frame = synthetic_frame(30, 4, 798)
        model = make(TINTO)
        captured(lambda: model.fit(frame, report=False))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = analyze_morphology(model, frame)
        self.assertIsNotNone(report.average)
        self.assertIsNotNone(report.variogram)
        self.assertIsNotNone(report.similarity)


if __name__ == "__main__":
    unittest.main()
