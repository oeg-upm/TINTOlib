"""PNG-CLIP-API-02: one keyword-only ``png_clip`` for the five mapping encoders (PNG02-C01..C12).

Contract under test:
- ``png_clip=None`` (default) keeps the historical PNG and NPY output.
- ``png_clip='auto'`` clips the PNG copy to the nominal bounds of the method.
- ``png_clip=(lo, hi)`` clips the PNG copy to fixed bounds given by the caller.
- The NPY raster is never clipped; active clipping is rejected with ``format='npy'``.
- Saved states with the earlier two PNG fields load without refitting.

All data is artificial and defined in this file. The pixel oracles use matplotlib's own
``imsave``, ``Normalize`` and colormap lookup, not the functions under test.

The suite never skips a case. ``PNG02_STRICT_CAMPAIGN=1`` additionally requires
``PNG02_EVIDENCE_OUT`` (an existing directory) and writes one JSON file per completed case;
without it nothing is written outside temporary directories. The variable selects a mode;
it is not an authorization.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import json
import os
import pickle
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from PIL import Image
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import TINTOlib.igtd as igtd_module
import TINTOlib.utils.constants as constants
from TINTOlib.abstractImageMethod import AbstractImageMethod
from TINTOlib.barGraph import BarGraph
from TINTOlib.bie import BIE
from TINTOlib.clusters import Clusters
from TINTOlib.combination import Combination
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.distanceMatrix import DistanceMatrix
from TINTOlib.featureWrap import FeatureWrap
from TINTOlib.fotomics import Fotomics
from TINTOlib.igtd import IGTD
from TINTOlib.mappingMethod import MappingMethod
from TINTOlib.paramImageMethod import ParamImageMethod
from TINTOlib.refined import REFINED
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO
from TINTOlib.utils.LogScaler import LogScaler

CMAP = "viridis"
FEATURES = ("f0", "f1", "f2", "f3")
# Every column spans exactly 0..10, so MinMax maps a value v to v / 10 (or to its range).
TRAIN_ROWS = (
    (0, 2, 9, 4),
    (2, 0, 7, 6),
    (4, 8, 0, 1),
    (6, 6, 3, 0),
    (8, 10, 5, 10),
    (10, 4, 10, 8),
)
# Observations, in order: inside the TRAIN range, far above it, far below it.
PROBE_ROWS = ((3, 5, 4, 6), (210, 210, 210, 210), (-200, -200, -200, -200))
REFINED_PROBE_ROWS = ((0.2, 0.4, 0.6, 0.8), (-3.0, 0.5, 1.5, 4.0), (0.1, 0.2, 0.3, 0.4))
REFINED_COORDS = ((0, 0), (0, 1), (1, 0), (1, 1))

CONCRETE = (TINTO, IGTD, REFINED, DeepInsight, Fotomics)
REQUIRED_ARGUMENTS = {
    TINTO: {},
    IGTD: {},
    REFINED: {},
    DeepInsight: {"image_dim": 4},
    Fotomics: {"image_dim": 4},
}
POSITIONAL = {
    MappingMethod: ["self", "problem", "verbose", "transformer", "format", "zoom", "cmap"],
    ParamImageMethod: [
        "self", "dim", "problem", "transformer", "verbose", "assignment_method",
        "relocate", "algorithm_opt", "group_method", "zoom", "format", "cmap", "random_seed",
    ],
    TINTO: [
        "self", "problem", "transformer", "verbose", "pixels", "algorithm", "blur",
        "submatrix", "amplification", "distance", "steps", "option", "times",
        "train_m", "zoom", "format", "cmap", "random_seed",
    ],
    IGTD: [
        "self", "problem", "transformer", "verbose", "scale", "fea_dist_method",
        "image_dist_method", "error", "max_step", "val_step", "switch_t",
        "min_gain", "zoom", "format", "cmap", "random_seed",
    ],
    REFINED: [
        "self", "problem", "transformer", "verbose", "hcIterations",
        "n_processors", "zoom", "format", "cmap", "random_seed",
    ],
    DeepInsight: [
        "self", "image_dim", "problem", "transformer", "verbose", "algorithm_rd",
        "assignment_method", "relocate", "algorithm_opt", "group_method",
        "zoom", "format", "cmap", "random_seed",
    ],
    Fotomics: [
        "self", "image_dim", "problem", "transformer", "verbose", "outliers",
        "min_percentile", "max_percentile", "outliers_treatment", "assignment_method",
        "relocate", "algorithm_opt", "group_method", "zoom", "format", "cmap", "random_seed",
    ],
}

# Writer-level matrices. A and B share every value except the last one.
MATRIX_A = ((0.0, 0.25, 0.5), (0.75, 1.0, 2.0))
MATRIX_B = ((0.0, 0.25, 0.5), (0.75, 1.0, 9.0))
MATRIX_C = ((0.0, 0.25, 0.5), (0.5, 0.25, 0.0))
# Expected colormap entry of each pixel, computed by hand from index = int(u * 256), capped at 255.
LUT_LEGACY = {
    "A": (0, 32, 64, 96, 128, 255),
    "B": (0, 7, 14, 21, 28, 255),
    "C": (0, 128, 255, 255, 128, 0),
}
LUT_UNIT = {
    "A": (0, 64, 128, 192, 255, 255),
    "B": (0, 64, 128, 192, 255, 255),
    "C": (0, 64, 128, 128, 64, 0),
}
LUT_ZERO_TWO = {
    "A": (0, 32, 64, 96, 128, 255),
    "B": (0, 32, 64, 96, 128, 255),
    "C": (0, 32, 64, 64, 32, 0),
}
LUT_ZERO_255 = {
    "A": (0, 0, 0, 0, 1, 2),
    "B": (0, 0, 0, 0, 1, 9),
    "C": (0, 0, 0, 0, 0, 0),
}

COUNTER_KEYS = (
    "fit_ok", "fit_error", "fit_transform_ok", "fit_transform_error", "transform_ok",
    "transform_error", "save_ok", "save_error", "load_ok", "load_error",
)
# Calls to the public operations only; counters that are absent here must stay at zero.
EXPECTED_COUNTS = {
    "PNG02-C01": {},
    "PNG02-C02": {},
    "PNG02-C03": {},
    "PNG02-C04": {"fit_transform_error": 24, "transform_error": 24},
    "PNG02-C05": {},
    "PNG02-C06": {"fit_ok": 1, "transform_ok": 8, "save_ok": 1, "load_ok": 2},
    "PNG02-C07": {"fit_ok": 1, "transform_ok": 8, "save_ok": 1, "load_ok": 2},
    "PNG02-C08": {"transform_ok": 8, "save_ok": 1, "load_ok": 2},
    "PNG02-C09": {"fit_ok": 1, "transform_ok": 8, "save_ok": 1, "load_ok": 2},
    "PNG02-C10": {"fit_ok": 1, "transform_ok": 8, "save_ok": 1, "load_ok": 2},
    "PNG02-C11": {"save_ok": 5, "load_ok": 26, "load_error": 16},
    "PNG02-C12": {"fit_ok": 1, "transform_ok": 3, "save_ok": 2, "load_ok": 4, "load_error": 2},
}

STRICT_CAMPAIGN = os.environ.get("PNG02_STRICT_CAMPAIGN") == "1"


class _SubclassedMinMax(MinMaxScaler):
    pass


class _SubclassedLog(LogScaler):
    pass


@contextlib.contextmanager
def _located(**where):
    """Name the failing row and stop the case at its first failure.

    ``subTest`` is not used: it lets a method continue to its evidence record after a failure.
    """
    try:
        yield
    except Exception as exc:
        raise AssertionError("failed at %r: %r" % (where, exc)) from exc


def _frame(rows):
    return pd.DataFrame(np.array(rows, dtype=np.float64), columns=list(FEATURES))


def _new(cls, **arguments):
    merged = {"problem": "unsupervised"}
    merged.update(REQUIRED_ARGUMENTS[cls])
    merged.update(arguments)
    if cls in (TINTO, DeepInsight, Fotomics):
        merged.setdefault("relocate", None)
    return cls(**merged)


def _zoomed(matrix, zoom):
    return np.repeat(np.repeat(matrix, zoom, axis=0), zoom, axis=1)


def _decode(path):
    with Image.open(path) as image:
        assert image.mode == "RGBA", image.mode
        return np.array(image)


def _clipped_oracle(matrix, bounds):
    low, high = bounds
    clipped = np.clip(np.asarray(matrix, dtype=np.float64), low, high)
    return matplotlib.colormaps[CMAP](Normalize(vmin=low, vmax=high)(clipped), bytes=True)


def _lut_pixels(indices, shape):
    colors = matplotlib.colormaps[CMAP](np.array(indices, dtype=np.int64), bytes=True)
    return np.asarray(colors).reshape(shape + (4,))


class _Rendered:
    def __init__(self, rasters, png_paths, npy_paths):
        self.rasters = rasters
        self.png = [_decode(path) for path in png_paths]
        self.npy_bytes = [path.read_bytes() for path in npy_paths]
        self.npy = [np.load(path, allow_pickle=False) for path in npy_paths]


class PNGClipAPI02Test(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.evidence_dir = None
        if STRICT_CAMPAIGN:
            target = os.environ.get("PNG02_EVIDENCE_OUT")
            if not target or not os.path.isdir(target):
                raise RuntimeError("PNG02_STRICT_CAMPAIGN=1 requires an existing PNG02_EVIDENCE_OUT directory")
            cls.evidence_dir = Path(target)

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name).resolve()
        self.counts = dict.fromkeys(COUNTER_KEYS, 0)
        for owner, attribute, key in (
            (AbstractImageMethod, "fit", "fit"),
            (AbstractImageMethod, "fit_transform", "fit_transform"),
            (AbstractImageMethod, "transform", "transform"),
            (AbstractImageMethod, "saveHyperparameters", "save"),
            (MappingMethod, "loadHyperparameters", "load"),
        ):
            patcher = patch.object(owner, attribute, self._counted(getattr(owner, attribute), key))
            patcher.start()
            self.addCleanup(patcher.stop)

    def _counted(self, original, key):
        counts = self.counts

        def wrapper(instance, *args, **kwargs):
            try:
                result = original(instance, *args, **kwargs)
            except Exception:
                counts[key + "_error"] += 1
                raise
            counts[key + "_ok"] += 1
            return result

        return wrapper

    def _close_case(self, label):
        expected = dict.fromkeys(COUNTER_KEYS, 0)
        expected.update(EXPECTED_COUNTS[label])
        self.assertEqual(self.counts, expected, label)
        if self.evidence_dir is not None:
            record = {
                "schema": "PNG_CLIP_API_02_EVIDENCE_V1",
                "case_label": label,
                "counters": dict(self.counts),
                "result": "BODY_COMPLETED",  # PASS is decided by the runner result, not here
            }
            with open(self.evidence_dir / (label + ".json"), "x", encoding="utf-8") as handle:
                json.dump(record, handle, sort_keys=True, indent=1)

    # ------------------------------------------------------------------ helpers

    def _render(self, model, probe, tag):
        """Transform ``probe`` and return the rasters handed to the writer plus the files."""
        folder = self.root / tag
        rasters = []
        name = "_img_to_files" if model.format == "both" else "_img_to_file"
        original = getattr(model, name)

        def capture(image_matrix, *paths):
            rasters.append(np.array(image_matrix, dtype=np.float64, copy=True))
            return original(image_matrix, *paths)

        with patch.object(model, name, capture):
            model.transform(probe, str(folder))
        sub = constants.images_subfolder_name
        stems = [str(index).zfill(6) for index in range(len(probe))]
        if model.format == "both":
            png_paths = [folder / "png" / sub / (stem + ".png") for stem in stems]
            npy_paths = [folder / "npy" / sub / (stem + ".npy") for stem in stems]
        else:
            png_paths = [folder / sub / (stem + ".png") for stem in stems]
            npy_paths = []
        self.assertEqual(len(rasters), len(probe), tag)
        return _Rendered(rasters, png_paths, npy_paths)

    def _assert_same_files(self, first, second, tag):
        self.assertEqual(first.npy_bytes, second.npy_bytes, tag)
        for left, right in zip(first.png, second.png):
            np.testing.assert_array_equal(left, right, err_msg=tag)

    def _method_matrix(self, tag, fitted, make, probe, selectors):
        """png/both x three selectors, exact oracles, then canonical and earlier-schema reloads.

        ``selectors`` holds ``(png_clip, effective_bounds)`` pairs; the first one is inactive
        and the second one is reused for the saved states.
        """
        zoom = fitted.zoom
        outputs = {}
        for fmt in ("png", "both"):
            for index, (selector, bounds) in enumerate(selectors):
                model = copy.deepcopy(fitted)
                model.format = fmt
                model.png_clip = selector
                outputs[fmt, index] = self._render(model, probe, "%s_%s_%d" % (tag, fmt, index))
                self.assertEqual(model.png_clip, selector)
                self.assertEqual(model._resolve_png_bounds(), bounds)

        reference = outputs["both", 0]
        for key, rendered in outputs.items():
            for left, right in zip(rendered.rasters, reference.rasters):
                np.testing.assert_array_equal(left, right, err_msg=str(key))
        zoomed = [_zoomed(raster, zoom) for raster in reference.rasters]

        for index, (selector, bounds) in enumerate(selectors):
            both = outputs["both", index]
            single = outputs["png", index]
            self.assertEqual(both.npy_bytes, reference.npy_bytes, (tag, selector))
            differs = False
            for sample, z in enumerate(zoomed):
                self.assertEqual(both.npy[sample].dtype, np.float64)
                np.testing.assert_array_equal(both.npy[sample], z)
                legacy_path = self.root / ("%s_oracle_%d.png" % (tag, sample))
                plt.imsave(legacy_path, z, cmap=CMAP, format="png")
                legacy = _decode(legacy_path)
                expected = legacy if bounds is None else _clipped_oracle(z, bounds)
                np.testing.assert_array_equal(both.png[sample], expected, err_msg=str((tag, selector, sample)))
                np.testing.assert_array_equal(single.png[sample], expected, err_msg=str((tag, selector, sample)))
                differs = differs or not np.array_equal(expected, legacy)
            self.assertEqual(differs, bounds is not None, (tag, selector))

        active = selectors[1][0]
        saved = copy.deepcopy(fitted)
        saved.format = "both"
        saved.png_clip = active
        state_path = self.root / (tag + "_state.pkl")
        saved.saveHyperparameters(str(state_path))
        with open(state_path, "rb") as handle:
            state = pickle.load(handle)
        self.assertEqual(state["png_clip"], active)
        self.assertNotIn("png_range", state)

        earlier = dict(state)
        earlier["png_clip"] = True
        earlier["png_range"] = None if active == "auto" else list(active)
        earlier_path = self.root / (tag + "_earlier.pkl")
        with open(earlier_path, "wb") as handle:
            pickle.dump(earlier, handle)

        for name, path in (("canonical", state_path), ("earlier", earlier_path)):
            receiver = make(format="png", png_clip=(0.125, 0.5))
            receiver.png_range = (9.0, 10.0)
            receiver.loadHyperparameters(str(path))
            self.assertEqual(receiver.png_clip, active, name)
            self.assertNotIn("png_range", receiver.__dict__, name)
            with patch.object(type(receiver), "_fitAlg", side_effect=AssertionError("refit")):
                rendered = self._render(receiver, probe, "%s_%s" % (tag, name))
            self._assert_same_files(rendered, outputs["both", 1], name)
        return reference.rasters

    # ------------------------------------------------------------------ cases

    def test_png02_c01_signatures_and_propagation(self):
        for cls, names in POSITIONAL.items():
            parameters = inspect.signature(cls.__init__).parameters
            positional = [p.name for p in parameters.values() if p.kind == p.POSITIONAL_OR_KEYWORD]
            keyword_only = [p.name for p in parameters.values() if p.kind == p.KEYWORD_ONLY]
            self.assertEqual(positional, names, cls.__name__)
            if cls is TINTO:
                expected_keyword_only = ["png_clip", "relocate", "relocate_metric", "image_size",
                                         "png_channels", "target"]
            elif cls is ParamImageMethod:
                expected_keyword_only = ["png_clip", "relocate_metric", "png_channels", "target"]
            elif cls in (DeepInsight, Fotomics):
                expected_keyword_only = ["png_clip", "relocate_metric", "image_size",
                                         "png_channels", "target"]
            elif cls is MappingMethod:
                expected_keyword_only = ["png_clip", "png_channels", "target"]
            else:
                expected_keyword_only = ["png_clip", "image_size", "png_channels", "target"]
            self.assertEqual(keyword_only, expected_keyword_only, cls.__name__)
            if cls is IGTD:
                self.assertIs(parameters["png_clip"].default, igtd_module._DEFAULT_PNG_CLIP, cls.__name__)
                self.assertIs(type(parameters["png_clip"].default), object, cls.__name__)
            else:
                self.assertIsNone(parameters["png_clip"].default, cls.__name__)
            self.assertNotIn("png_range", parameters, cls.__name__)
            self.assertFalse([p for p in parameters.values() if p.kind == p.VAR_KEYWORD], cls.__name__)
        for cls in CONCRETE:
            model = _new(cls)
            if cls is IGTD:
                self.assertEqual(model.png_clip, "auto", cls.__name__)
                self.assertIsNot(model.png_clip, igtd_module._DEFAULT_PNG_CLIP, cls.__name__)
                self.assertIsNone(_new(cls, format="npy").png_clip, cls.__name__)
                self.assertIsNone(_new(cls, png_clip=None).png_clip, cls.__name__)
            else:
                self.assertIsNone(model.png_clip, cls.__name__)
            self.assertNotIn("png_range", model.__dict__, cls.__name__)
            self.assertEqual(_new(cls, png_clip="auto").png_clip, "auto", cls.__name__)
            bounds = _new(cls, png_clip=(0, 1)).png_clip
            self.assertEqual(bounds, (0.0, 1.0), cls.__name__)
            self.assertEqual([type(value) for value in bounds], [float, float], cls.__name__)
            with self.assertRaises(TypeError):
                _new(cls, png_range=(0, 1))
        for cls in (Clusters, BIE, FeatureWrap, SuperTML, DistanceMatrix, BarGraph, Combination):
            self.assertNotIn("png_clip", inspect.signature(cls.__init__).parameters, cls.__name__)
        for cls in (BarGraph, Combination):
            self.assertIs(inspect.signature(cls.__init__).parameters["clip_bars"].default, False, cls.__name__)
        self._close_case("PNG02-C01")

    def test_png02_c02_value_table(self):
        type_errors = (
            True, False, np.bool_(True), 0, 1, 1.5, [0, 1], np.array([0.0, 1.0]), {0: 1},
            b"auto", np.str_("auto"), (True, 1), (0, False), ("0", "1"), (None, 1), (np.bool_(False), 1),
        )
        value_errors = (
            "Auto", "", "0,1", (0,), (0, 1, 2), (1, 1), (2, 1), (float("nan"), 1),
            (0, float("inf")), (float("-inf"), 1), (-1e308, 1e308), (10 ** 400, 1),
        )
        for error, values in ((TypeError, type_errors), (ValueError, value_errors)):
            for position, value in enumerate(values):
                with _located(error=error.__name__, position=position):
                    with self.assertRaisesRegex(error, "png_clip"):
                        _new(TINTO, png_clip=value)
        self.assertEqual(_new(TINTO, png_clip=(0, 1)).png_clip, (0.0, 1.0))
        accepted = _new(TINTO, png_clip=(np.float32(0), np.int64(2))).png_clip
        self.assertEqual(accepted, (0.0, 2.0))
        self.assertEqual([type(value) for value in accepted], [float, float])
        for cls in CONCRETE:
            with self.assertRaisesRegex(TypeError, "png_clip"):
                _new(cls, png_clip=True)
        self._close_case("PNG02-C02")

    def test_png02_c03_format_selector_transformer_table(self):
        for cls in CONCRETE:
            for fmt in ("png", "both", "npy"):
                for selector, canonical in ((None, None), ("auto", "auto"), ((0, 1), (0.0, 1.0))):
                    with _located(cls=cls.__name__, fmt=fmt, selector=selector):
                        if fmt == "npy" and selector is not None:
                            with self.assertRaisesRegex(ValueError, "png_clip"):
                                _new(cls, format=fmt, png_clip=selector)
                        else:
                            self.assertEqual(_new(cls, format=fmt, png_clip=selector).png_clip, canonical)

            nominal = (
                (MinMaxScaler(feature_range=(-2, 3)), (-2.0, 3.0)),
                (LogScaler(), (0.0, 1.0)),
                (StandardScaler(), None),
                (None, None),
                (_SubclassedMinMax(), None),
                (_SubclassedLog(), None),
            )
            for transformer, bounds in nominal:
                with _located(cls=cls.__name__, transformer=type(transformer).__name__):
                    if cls is IGTD:
                        model = _new(cls, transformer=transformer, png_clip="auto")
                        self.assertEqual(model._resolve_png_bounds(), (0.0, 255.0))
                    elif bounds is None:
                        with self.assertRaisesRegex(ValueError, "png_clip"):
                            _new(cls, transformer=transformer, png_clip="auto")
                    else:
                        model = _new(cls, transformer=transformer, png_clip="auto")
                        self.assertEqual(model._resolve_png_bounds(), bounds)
                        self.assertEqual(model.png_clip, "auto")
            explicit = _new(cls, transformer=StandardScaler(), png_clip=(-1, 4))
            self.assertEqual(explicit._resolve_png_bounds(), (-1.0, 4.0))
            if cls is IGTD:
                self.assertEqual(_new(cls)._resolve_png_bounds(), (0.0, 255.0))
                self.assertEqual(_new(cls, format="both")._resolve_png_bounds(), (0.0, 255.0))
                self.assertIsNone(_new(cls, format="npy")._resolve_png_bounds())
                self.assertIsNone(_new(cls, png_clip=None)._resolve_png_bounds())
            else:
                self.assertIsNone(_new(cls)._resolve_png_bounds())
        self._close_case("PNG02-C03")

    def test_png02_c04_changed_attributes_fail_before_effects(self):
        frame = _frame(TRAIN_ROWS)
        mutations = (
            ("list", {"png_clip": [0, 1]}, TypeError),
            ("bool", {"png_clip": True}, TypeError),
            ("reversed", {"png_clip": (1.0, 0.0)}, ValueError),
            ("npy_auto", {"format": "npy", "png_clip": "auto"}, ValueError),
            ("scaler_auto", {"transformer": StandardScaler(), "png_clip": "auto"}, ValueError),
        )
        for cls in CONCRETE:
            for name, changes, error in mutations:
                with _located(cls=cls.__name__, mutation=name):
                    model = _new(cls, format="both")
                    for attribute, value in changes.items():
                        setattr(model, attribute, value)
                    first = self.root / ("%s_%s_fit" % (cls.__name__, name))
                    second = self.root / ("%s_%s_transform" % (cls.__name__, name))
                    if cls is IGTD and name == "scaler_auto":
                        model._prepare_export_destination(str(first))
                        self.assertEqual(model.png_clip, "auto")
                        self.assertFalse(first.exists())
                        continue
                    with patch.object(cls, "_fitAlg", side_effect=AssertionError("_fitAlg reached")):
                        with self.assertRaisesRegex(error, "png_clip"):
                            model.fit_transform(frame, str(first))
                    self.assertFalse(first.exists())
                    model._fitted = True  # reach the export check of transform without any fit
                    with self.assertRaisesRegex(error, "png_clip"):
                        model.transform(frame, str(second))
                    self.assertFalse(second.exists())

            model = _new(cls, format="both")
            model.png_clip = (0, 1)
            target = self.root / (cls.__name__ + "_canonical")
            model._prepare_export_destination(str(target))
            self.assertEqual(model.png_clip, (0.0, 1.0))
            self.assertEqual([type(value) for value in model.png_clip], [float, float])
            self.assertFalse(target.exists())

            model.png_clip = True
            png_file = self.root / (cls.__name__ + "_direct.png")
            with self.assertRaisesRegex(TypeError, "png_clip"):
                model._img_to_file(np.zeros((2, 2)), str(png_file))
            self.assertFalse(png_file.exists())
            self.assertFalse(png_file.with_suffix(".npy").exists())
        self._close_case("PNG02-C04")

    def test_png02_c05_writer_exact_colormap_entries(self):
        matrices = {"A": np.array(MATRIX_A), "B": np.array(MATRIX_B), "C": np.array(MATRIX_C)}
        for cls in CONCRETE:
            auto_table = LUT_ZERO_255 if cls is IGTD else LUT_ZERO_TWO
            for position, (selector, table) in enumerate(
                ((None, LUT_LEGACY), ("auto", auto_table), ((0, 1), LUT_UNIT))
            ):
                for fmt, names in (("png", ("A", "B", "C")), ("both", ("A",))):
                    model = _new(
                        cls, transformer=MinMaxScaler(feature_range=(0, 2)), format=fmt,
                        cmap=CMAP, png_clip=selector,
                    )
                    for name in names:
                        with _located(cls=cls.__name__, selector=selector, fmt=fmt, matrix=name):
                            matrix = matrices[name].copy()
                            stem = "%s_%d_%s_%s" % (cls.__name__, position, fmt, name)
                            png_file = self.root / (stem + ".png")
                            if fmt == "png":
                                model._img_to_file(matrix, str(png_file))
                            else:
                                npy_file = self.root / (stem + ".npy")
                                model._img_to_files(matrix, str(png_file), str(npy_file))
                                stored = np.load(npy_file, allow_pickle=False)
                                self.assertEqual(stored.dtype, np.float64)
                                np.testing.assert_array_equal(stored, matrices[name])
                            np.testing.assert_array_equal(
                                _decode(png_file), _lut_pixels(table[name], matrix.shape)
                            )
                            np.testing.assert_array_equal(matrix, matrices[name])
        self._close_case("PNG02-C05")

    def test_png02_c06_tinto_blur_support(self):
        def make(**overrides):
            arguments = {
                "pixels": 12, "blur": True, "distance": 1, "steps": 2, "option": "mean",
                "zoom": 2, "format": "both", "cmap": CMAP, "random_seed": 1,
            }
            arguments.update(overrides)
            return _new(TINTO, **arguments)

        fitted = make()
        fitted.fit(_frame(TRAIN_ROWS))
        inside, high, low = self._method_matrix(
            "c06", fitted, make, _frame(PROBE_ROWS),
            ((None, None), ("auto", (0.0, 1.0)), ((-1.0, 2.0), (-1.0, 2.0))),
        )
        self.assertGreaterEqual(inside.min(), 0.0)
        self.assertLess(inside.max(), 1.0)
        self.assertTrue((high[high != 0] > 1.0).all())
        self.assertTrue((low[low != 0] < 0.0).all())
        # Blur support is larger than the four anchor pixels (captured rasters are before zoom).
        self.assertGreater(np.count_nonzero(high), len(FEATURES))
        self._close_case("PNG02-C06")

    def test_png02_c07_igtd(self):
        def make(**overrides):
            arguments = {
                "scale": [2, 2], "max_step": 10, "val_step": 5, "zoom": 2,
                "format": "both", "cmap": CMAP, "random_seed": 1,
            }
            arguments.update(overrides)
            return _new(IGTD, **arguments)

        fitted = make()
        fitted.fit(_frame(TRAIN_ROWS))
        inside, high, low = self._method_matrix(
            "c07", fitted, make, _frame(PROBE_ROWS),
            ((None, None), ("auto", (0.0, 255.0)), ((64.0, 192.0), (64.0, 192.0))),
        )
        # Inductive TRAIN scaling (Phase I): inside stays within (0, 255), while probe
        # extremes outside TRAIN bounds produce unclipped NPY values < 0 and > 255.
        self.assertGreater(float(inside.min()), 0.0)
        self.assertLess(float(inside.max()), 255.0)
        self.assertLess(float(high.min()), 0.0)
        self.assertGreater(float(low.max()), 255.0)
        self._close_case("PNG02-C07")

    def test_png02_c08_refined_transform_only_state(self):
        def make(**overrides):
            arguments = {
                "transformer": None, "zoom": 2, "n_processors": 2, "format": "both",
                "cmap": CMAP, "random_seed": 1,
            }
            arguments.update(overrides)
            return _new(REFINED, **arguments)

        # Hand-written learned state: feature j sits at REFINED_COORDS[j]. No MDS, no MPI.
        fitted = make()
        coords = np.array(REFINED_COORDS)
        fitted.gene_names_MDS = list(range(len(FEATURES)))
        fitted.coords_MDS = coords
        fitted.map_in_int_MDS = np.zeros((2, 2), dtype=int)
        fitted._build_features_mapping(_frame(REFINED_PROBE_ROWS).columns, coords)
        fitted._fitted = True
        with self.assertRaisesRegex(ValueError, "png_clip"):
            make(png_clip="auto")
        rasters = self._method_matrix(
            "c08", fitted, make, _frame(REFINED_PROBE_ROWS),
            ((None, None), ((0.0, 1.0), (0.0, 1.0)), ((-2.0, 3.0), (-2.0, 3.0))),
        )
        for raster, row in zip(rasters, REFINED_PROBE_ROWS):
            np.testing.assert_array_equal(raster, np.array(row).reshape(2, 2))
        self._close_case("PNG02-C08")

    def test_png02_c09_deepinsight(self):
        def make(**overrides):
            arguments = {
                "image_dim": 3, "transformer": MinMaxScaler(feature_range=(-1, 1)), "zoom": 2,
                "format": "both", "cmap": CMAP, "random_seed": 1,
            }
            arguments.update(overrides)
            return _new(DeepInsight, **arguments)

        fitted = make()
        fitted.fit(_frame(TRAIN_ROWS))
        _, high, low = self._method_matrix(
            "c09", fitted, make, _frame(PROBE_ROWS),
            ((None, None), ("auto", (-1.0, 1.0)), ((0.0, 0.5), (0.0, 0.5))),
        )
        self.assertGreater(high.max(), 1.0)
        self.assertLess(low.min(), -1.0)
        self._close_case("PNG02-C09")

    def test_png02_c10_fotomics_log_scaler(self):
        def make(**overrides):
            arguments = {"image_dim": 4, "zoom": 2, "format": "both", "cmap": CMAP, "random_seed": 1}
            arguments.update(overrides)
            return _new(Fotomics, **arguments)

        fitted = make()
        fitted.fit(_frame(TRAIN_ROWS))
        inside, _, _ = self._method_matrix(
            "c10", fitted, make, _frame(PROBE_ROWS),
            ((None, None), ("auto", (0.0, 1.0)), ((0.2, 0.9), (0.2, 0.9))),
        )
        # No value leaves (0, 1), yet the fixed scale changes the colors of this observation.
        self.assertGreater(inside.max(), 0.0)
        self.assertLess(inside.max(), 0.99)
        self._close_case("PNG02-C10")

    def test_png02_c11_saved_state_matrix(self):
        def write_state(base_state, fields, name, drop=()):
            state = {k: v for k, v in base_state.items() if k not in ("png_clip", "png_range") + tuple(drop)}
            state.update(fields)
            path = self.root / (name + ".pkl")
            with open(path, "wb") as handle:
                pickle.dump(state, handle)
            return str(path)

        def saved_state(model, name):
            path = self.root / (name + ".pkl")
            model.saveHyperparameters(str(path))
            with open(path, "rb") as handle:
                return pickle.load(handle)

        def receiver_of(cls):
            model = _new(cls, format="both", png_clip=(0.25, 0.75))
            model.png_range = (9.0, 10.0)
            model.marker = "receiver"
            return model

        def assert_accepts(model, path, expected):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.loadHyperparameters(path)
            self.assertEqual([w for w in caught if issubclass(w.category, FutureWarning)], [])
            self.assertEqual(type(model.png_clip), type(expected))
            self.assertEqual(model.png_clip, expected)
            self.assertNotIn("png_range", model.__dict__)

        def assert_rejects(model, path, error):
            before = dict(model.__dict__)
            with self.assertRaises(error):
                model.loadHyperparameters(path)
            self.assertEqual(set(model.__dict__), set(before))
            for key, value in before.items():
                self.assertIs(model.__dict__[key], value, key)

        donor = saved_state(_new(TINTO), "donor_tinto")
        self.assertIsNone(donor["png_clip"])
        self.assertNotIn("png_range", donor)

        accepted = (
            ({}, None),
            ({"png_range": None}, None),
            ({"png_clip": False}, None),
            ({"png_clip": False, "png_range": None}, None),
            ({"png_clip": True}, "auto"),
            ({"png_clip": True, "png_range": None}, "auto"),
            ({"png_clip": True, "png_range": (0, 2)}, (0.0, 2.0)),
            ({"png_clip": True, "png_range": [0, 3]}, (0.0, 3.0)),
            ({"png_clip": None}, None),
            ({"png_clip": "auto"}, "auto"),
            ({"png_clip": (0, 1)}, (0.0, 1.0)),
        )
        rejected = (
            ({"png_clip": False, "png_range": (0, 1)}, ValueError),
            ({"png_range": (0, 1)}, ValueError),
            ({"png_clip": np.True_}, TypeError),
            ({"png_clip": np.False_, "png_range": None}, TypeError),
            ({"png_clip": "yes"}, ValueError),
            ({"png_clip": 1}, TypeError),
            ({"png_clip": [0, 1]}, TypeError),
            ({"png_clip": True, "png_range": "0,1"}, ValueError),
            ({"png_clip": True, "png_range": (1, 0)}, ValueError),
            ({"png_clip": True, "png_range": (True, 1)}, TypeError),
            ({"png_clip": None, "png_range": None}, ValueError),
            ({"png_clip": "auto", "png_range": None}, ValueError),
            ({"png_clip": (0, 1), "png_range": (0, 1)}, ValueError),
            ({"png_clip": True, "format": "npy"}, ValueError),
            ({"png_clip": "auto", "transformer": StandardScaler()}, ValueError),
        )
        for position, (fields, expected) in enumerate(accepted):
            with _located(accepted=position):
                assert_accepts(receiver_of(TINTO), write_state(donor, fields, "ok%02d" % position), expected)
        for position, (fields, error) in enumerate(rejected):
            with _located(rejected=position):
                assert_rejects(receiver_of(TINTO), write_state(donor, fields, "no%02d" % position), error)

        # Key order does not matter: PNG fields written before everything else.
        reordered = {"png_range": [0, 2], "png_clip": True}
        reordered.update({k: v for k, v in donor.items() if k != "png_clip"})
        path = self.root / "reordered.pkl"
        with open(path, "wb") as handle:
            pickle.dump(reordered, handle)
        assert_accepts(receiver_of(TINTO), str(path), (0.0, 2.0))

        model = receiver_of(TINTO)
        assert_accepts(model, write_state(donor, {"png_clip": (0, 1)}, "no_format", drop=("format",)), (0.0, 1.0))
        self.assertEqual(model.format, "png")

        without_transformer = write_state(donor, {"png_clip": True}, "no_transformer", drop=("transformer",))
        model = receiver_of(TINTO)
        own_transformer = model.transformer
        assert_accepts(model, without_transformer, "auto")
        self.assertIs(model.transformer, own_transformer)
        model = receiver_of(TINTO)
        model.transformer = StandardScaler()
        assert_rejects(model, without_transformer, ValueError)

        for cls in (IGTD, REFINED, DeepInsight, Fotomics):
            with _located(cls=cls.__name__):
                name = "donor_" + cls.__name__
                state = saved_state(_new(cls, png_clip=(0, 2)), name)
                self.assertEqual(state["png_clip"], (0.0, 2.0))
                self.assertNotIn("png_range", state)
                assert_accepts(receiver_of(cls), str(self.root / (name + ".pkl")), (0.0, 2.0))
                assert_accepts(
                    receiver_of(cls),
                    write_state(state, {"png_clip": True, "png_range": [0, 2]}, name + "_true"),
                    (0.0, 2.0),
                )
                assert_accepts(
                    receiver_of(cls),
                    write_state(state, {"png_clip": False, "png_range": None}, name + "_false"),
                    None,
                )
        self._close_case("PNG02-C11")

    def test_png02_c12_active_relocate_states(self):
        def make():
            return _new(
                TINTO, pixels=6, blur=False, submatrix=True, relocate="lsa", format="both",
                cmap=CMAP, png_clip=(0, 1), random_seed=1,
            )

        def read(path):
            with open(path, "rb") as handle:
                return pickle.load(handle)

        def write(state, name):
            path = self.root / (name + ".pkl")
            with open(path, "wb") as handle:
                pickle.dump(state, handle)
            return str(path)

        def receiver():
            model = _new(TINTO, png_clip=(0.25, 0.75))
            model.png_range = (9.0, 10.0)
            return model

        def assert_loaded(path):
            model = receiver()
            model.loadHyperparameters(path)
            self.assertEqual(model.png_clip, (0.0, 1.0))
            self.assertEqual(model.relocate, "lsa")
            self.assertNotIn("png_range", model.__dict__)
            return model

        def assert_refused(path):
            model = receiver()
            before = dict(model.__dict__)
            with self.assertRaises(ValueError):
                model.loadHyperparameters(path)
            self.assertEqual(set(model.__dict__), set(before))
            for key, value in before.items():
                self.assertIs(model.__dict__[key], value, key)

        fitted = make()
        unfitted_path = self.root / "unfitted.pkl"
        fitted.saveHyperparameters(str(unfitted_path))
        unfitted = read(unfitted_path)
        self.assertNotIn("png_range", unfitted)
        assert_loaded(str(unfitted_path))
        assert_loaded(write(dict(unfitted, png_clip=True, png_range=[0, 1]), "unfitted_earlier"))
        # The earlier boolean schema keeps its existing rule: png_range must be present.
        assert_refused(write(dict(unfitted, png_clip=True), "unfitted_incomplete"))

        probe = _frame(PROBE_ROWS)
        fitted.fit(_frame(TRAIN_ROWS))
        reference = self._render(fitted, probe, "c12_reference")
        fitted_path = self.root / "fitted.pkl"
        fitted.saveHyperparameters(str(fitted_path))
        state = read(fitted_path)
        self.assertEqual(state["png_clip"], (0.0, 1.0))
        self.assertNotIn("png_range", state)

        canonical = assert_loaded(str(fitted_path))
        earlier = assert_loaded(write(dict(state, png_clip=True, png_range=[0, 1]), "fitted_earlier"))
        for name, model in (("canonical", canonical), ("earlier", earlier)):
            with patch.object(TINTO, "_fitAlg", side_effect=AssertionError("refit")):
                self._assert_same_files(self._render(model, probe, "c12_" + name), reference, name)
        assert_refused(write(dict(state, png_range=None), "fitted_mixed"))
        self._close_case("PNG02-C12")


if __name__ == "__main__":
    unittest.main()
