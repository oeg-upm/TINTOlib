"""``TINTOlib.morphology``: Moran and Geary, numeric representation and export, batch check.

Known results come from small encoders drawn by hand. Synthetic data only; REFINED runs
without MPI.
"""

from __future__ import annotations

import copy
import os
import pickle
import struct
import sys
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from e4_support import (  # noqa: E402
    ALL_TWELVE, make, np, require_arial, synthetic_frame,
)
from test_f2_morphology import (  # noqa: E402
    Drawn, MorphologyBase, Shifted, analyze, fit,
)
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
from TINTOlib.morphology import analyze_morphology  # noqa: E402
from TINTOlib.morphology import _numeric, _probe, _report, _spatial  # noqa: E402
from TINTOlib.refined import REFINED  # noqa: E402
from TINTOlib.supertml import SuperTML  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

TIME = "estimated_time_above_max_seconds"
EXPORT_COLUMNS = ["exported_footprint_size", "coupling_ratio"]


def by_hand(plane, mask):
    """Moran's I and Geary's C of one image, edge by edge."""
    cells = {tuple(int(v) for v in cell) for cell in np.argwhere(mask)}
    pairs = [
        ((r, c), (r + dr, c + dc))
        for r, c in sorted(cells)
        for dr, dc in ((0, 1), (1, 0))
        if (r + dr, c + dc) in cells
    ]
    mean = sum(float(plane[cell]) for cell in cells) / len(cells)
    spread = sum((float(plane[cell]) - mean) ** 2 for cell in cells)
    products = sum((float(plane[a]) - mean) * (float(plane[b]) - mean) for a, b in pairs)
    squares = sum((float(plane[a]) - float(plane[b])) ** 2 for a, b in pairs)
    return (
        len(cells) / len(pairs) * products / spread,
        (len(cells) - 1) / (2 * len(pairs)) * squares / spread,
    )


def mean_by_hand(images, mask):
    found = np.array([by_hand(image, mask) for image in images])
    return found.mean(axis=0)


class Base(MorphologyBase):
    def of(self, report, domain, channel="L"):
        table = report.spatial
        row = table[(table["domain"] == domain) & (table["channel"] == channel)]
        self.assertEqual(len(row), 1, (domain, channel))
        return row.iloc[0]

    def assert_moran(self, row, moran, geary):
        self.assertAlmostEqual(row["moran_mean"], moran, places=10)
        self.assertAlmostEqual(row["geary_mean"], geary, places=10)

    def assert_not_evaluable(self, row, reason):
        self.assertEqual((row["quality"], row["reason"]), ("not_evaluable", reason))
        for column in ("moran_mean", "moran_std", "geary_mean", "geary_std"):
            self.assertTrue(np.isnan(row[column]), column)

    def measure(self, table, name, domain, channel=None):
        row = table[(table["measure"] == name) & (table["domain"] == domain)]
        if channel is not None:
            row = row[row["channel"] == channel]
        self.assertEqual(len(row), 1, (name, domain, channel))
        return row.iloc[0]

    def drawn(self, cells, grid, frame, rule="add", **kwargs):
        model = fit(Drawn(cells, grid, rule), frame)
        return model, analyze(model, frame, **kwargs)


# ----------------------------------------------------------------- A. known values


class KnownValueTests(Base):
    def test_checkerboard(self):
        generator = np.random.default_rng(11)
        frame = pd.DataFrame({
            "white": generator.uniform(0.6, 0.9, 6), "black": generator.uniform(0.1, 0.4, 6),
        })
        cells = [[(r, c) for r in range(4) for c in range(4) if (r + c) % 2 == parity]
                 for parity in (0, 1)]
        _, report = self.drawn(cells, (4, 4), frame)
        for domain in ("G", "J", "S"):
            with self.subTest(domain):
                row = self.of(report, domain)
                self.assert_moran(row, -1.0, 2 * 15 / 16)
                self.assertAlmostEqual(row["moran_std"], 0.0, places=10)
                self.assertAlmostEqual(row["geary_std"], 0.0, places=10)
                self.assertEqual((row["nodes"], row["edges"]), (16, 24))
                self.assertEqual((row["images"], row["undefined_images"]), (6, 0))

    def test_values_worked_out_by_hand_in_two_domains(self):
        # Every image is a multiple of (1, 2, 3, 0): I and C do not depend on the scale.
        frame = pd.DataFrame({
            "a": [0.1, 0.2, 0.3], "b": [0.2, 0.4, 0.6], "c": [0.3, 0.6, 0.9],
        })
        _, report = self.drawn([[(0, 0)], [(0, 1)], [(0, 2)]], (1, 4), frame)
        grid, joined = self.of(report, "G"), self.of(report, "J")
        self.assert_moran(grid, -7 / 15, 1.1)
        self.assert_moran(joined, 0.0, 0.5)
        self.assertEqual((grid["nodes"], grid["edges"]), (4, 3))
        self.assertEqual((joined["nodes"], joined["edges"]), (3, 2))
        table = self.assert_summary_is_qualified(report)
        self.assertAlmostEqual(self.measure(table, "moran_mean", "G", "L")["value"], -7 / 15)


# ----------------------------------------------------------------- B. domains


class DomainTests(Base):
    """Cell (0, 0) is the maximum of two features that swap: it never changes in TRAIN."""

    CELLS = [[(0, 0)], [(0, 0)], [(0, 1)], [(0, 2)], [(0, 3)]]

    @staticmethod
    def frame(repeat=1):
        columns = {
            "a": [0.9, 0.1, 0.9, 0.1], "b": [0.1, 0.9, 0.1, 0.9], "c": [0.2, 0.5, 0.3, 0.8],
            "d": [0.6, 0.1, 0.9, 0.2], "e": [0.4, 0.7, 0.2, 0.3],
        }
        return pd.DataFrame({name: values * repeat for name, values in columns.items()})

    def test_effective_support_in_one_block_in_a_second_pass_and_by_hand(self):
        frame = self.frame()
        model, whole = self.drawn(self.CELLS, (1, 4), frame, rule="max")
        with patch.object(_probe, "_BLOCK_BYTES", 1):
            split = analyze(model, frame)
        images = model.transform_to_arrays(frame)
        joined = np.ones((1, 4), dtype=bool)
        effective = np.array([[False, True, True, True]])
        np.testing.assert_array_equal(self.mask(whole, "J"), joined)
        np.testing.assert_array_equal(self.mask(whole, "S"), effective)
        for name, report in (("one block", whole), ("second pass", split)):
            with self.subTest(name):
                self.assert_moran(self.of(report, "J"), *mean_by_hand(images, joined))
                self.assert_moran(self.of(report, "S"), *mean_by_hand(images, effective))
                self.assertEqual((self.of(report, "S")["nodes"],
                                  self.of(report, "S")["edges"]), (3, 2))
        self.assertNotAlmostEqual(
            self.of(whole, "J")["moran_mean"], self.of(whole, "S")["moran_mean"], places=3
        )
        pd.testing.assert_frame_equal(whole.spatial, split.spatial)

    def test_second_pass_skipped_by_time(self):
        frame = self.frame(6)  # 24 rows against the 20 images of the probe
        model = fit(Drawn(self.CELLS, (1, 4), "max"), frame)
        with patch.object(_probe, "time_model", lambda t1, tm, m: (0.0, 1.0)):
            with patch.object(_probe, "_BLOCK_BYTES", 1):
                report = analyze(model, frame, max_seconds=30)
        self.assertEqual((report.probe["status"], report.rows["status"]), ("complete",) * 2)
        self.assert_not_evaluable(self.of(report, "S"), TIME)
        self.assertEqual((self.of(report, "S")["nodes"], self.of(report, "S")["edges"]), (3, 2))
        self.assertNotEqual(self.of(report, "J")["quality"], "not_evaluable")
        self.assertFalse(np.isnan(self.of(report, "J")["moran_mean"]))
        table = self.assert_summary_is_qualified(report)
        missing = self.measure(table, "moran_mean", "S", "L")
        self.assertEqual((missing["quality"], missing["note"]), ("not_evaluable", TIME))


# ----------------------------------------------------------------- C. not evaluable


class NotEvaluableTests(Base):
    def test_support_without_edges(self):
        frame = synthetic_frame(8, 2, 31)
        _, report = self.drawn([[(0, 0)], [(0, 2)]], (1, 3), frame)
        row = self.of(report, "J")
        self.assert_not_evaluable(row, "no_edges")
        self.assertEqual((row["nodes"], row["edges"]), (2, 0))
        self.assertTrue(pd.isna(row["undefined_images"]))
        self.assertFalse(np.isnan(self.of(report, "G")["moran_mean"]))
        table = self.assert_summary_is_qualified(report)
        self.assertTrue(np.isnan(self.measure(table, "moran_mean", "J", "L")["value"]))

    def test_every_image_constant(self):
        frame = pd.DataFrame({"a": [0.2, 0.5, 0.8], "b": [0.2, 0.5, 0.8]})
        _, report = self.drawn([[(0, 0)], [(0, 1)]], (1, 2), frame)
        for domain in ("G", "J"):
            with self.subTest(domain):
                row = self.of(report, domain)
                self.assert_not_evaluable(row, "all_images_constant")
                self.assertEqual((row["images"], row["undefined_images"]), (3, 3))
        table = self.assert_summary_is_qualified(report)
        counted = self.measure(table, "undefined_images", "G", "L")
        self.assertEqual(counted["value"], 3)
        self.assertNotEqual(counted["quality"], "not_evaluable")

    def test_constant_images_are_counted_and_left_out_of_the_mean(self):
        frame = pd.DataFrame({"a": [0.2, 0.5, 0.8, 0.3], "b": [0.2, 0.5, 0.6, 0.7]})
        _, report = self.drawn([[(0, 0)], [(0, 1)]], (1, 2), frame)
        row = self.of(report, "G")
        self.assertEqual((row["images"], row["undefined_images"]), (4, 2))
        self.assert_moran(row, -1.0, 1.0)


# ----------------------------------------------------------------- D. channels and zoom


class ChannelTests(Base):
    def test_each_channel_on_its_own(self):
        for channels, names in ((2, ("0", "1")), (3, ("R", "G", "B"))):
            with self.subTest(channels=channels):
                frame = synthetic_frame(8, 3 * channels, 41)
                cells = [[(0, k, c)] for c in range(channels) for k in range(3)]
                model, report = self.drawn(cells, (1, 3, channels), frame)
                images = model.transform_to_arrays(frame)
                for c, name in enumerate(names):
                    expected = mean_by_hand(images[..., c], np.ones((1, 3), dtype=bool))
                    for domain in ("G", "J", "S"):
                        self.assert_moran(self.of(report, domain, name), *expected)
                self.assertEqual(len(report.spatial), 3 * channels)

    def test_zoom_does_not_change_the_measures(self):
        frame = synthetic_frame(20, 8, 42)
        for cls in (TINTO, BarGraph, Combination):
            with self.subTest(cls.__name__):
                one = analyze(fit(make(cls, zoom=1), frame), frame)
                two = analyze(fit(make(cls, zoom=2), frame), frame)
                pd.testing.assert_frame_equal(one.spatial, two.spatial)
                pd.testing.assert_frame_equal(one.numeric["values"], two.numeric["values"])


# ----------------------------------------------------------------- E. conversion by parts


class ChunkTests(Base):
    def test_one_image_at_a_time_gives_the_same_result(self):
        images = np.arange(5 * 2 * 2, dtype=np.uint8).reshape(5, 2, 2, 1)
        with patch.object(_spatial, "_FLOAT_BYTES", 1):
            pieces = list(_spatial.float_chunks(images))
        self.assertEqual([len(piece) for piece in pieces], [1] * 5)
        self.assertEqual({piece.dtype for piece in pieces}, {np.dtype(np.float64)})

        frame = synthetic_frame(20, 8, 51)
        model = fit(make(Combination), frame)
        whole = analyze(model, frame)
        with patch.object(_spatial, "_FLOAT_BYTES", 1):
            parts = analyze(model, frame)
        pd.testing.assert_frame_equal(whole.spatial, parts.spatial)
        pd.testing.assert_frame_equal(whole.numeric["values"], parts.numeric["values"])


# ----------------------------------------------------------------- F. export

PER_IMAGE = ("per_image_min_max", None)
# class -> scaling, limits, lut, polarity, with the default configuration
EXPORTS = {
    TINTO: (*PER_IMAGE, "binary", "higher_is_darker"),
    IGTD: ("fixed_limits", (0.0, 255.0), "gray", "higher_is_lighter"),
    REFINED: (*PER_IMAGE, "viridis", None),
    DeepInsight: (*PER_IMAGE, "gray", "higher_is_lighter"),
    Fotomics: (*PER_IMAGE, "gray", "higher_is_lighter"),
    Clusters: ("fixed_limits", (0.0, 255.0), None, "higher_is_lighter"),
    BarGraph: ("fixed_limits", (0.0, 255.0), None, "higher_is_lighter"),
    DistanceMatrix: ("fixed_limits", (0.0, 1.0), None, "higher_is_lighter"),
    Combination: ("fixed_limits", (0.0, 1.0), None, "higher_is_lighter"),
    BIE: ("fixed_limits", (0.0, 255.0), "gray", "higher_is_lighter"),
    SuperTML: ("fixed_limits", (0.0, 255.0), None, "higher_is_lighter"),
    FeatureWrap: ("fixed_limits", (0.0, 255.0), "gray", "higher_is_lighter"),
}


class ExportTests(Base):
    def described(self, model, frame):
        report = analyze(model, frame)
        export = report.numeric["export"]
        self.assertEqual((export["status"], export["reason"]), ("available", None))
        images = model.transform_to_arrays(frame.iloc[:2], representation="exported")
        self.assertEqual(export["dtype"], str(images.dtype))
        self.assertEqual(export["channels"], 1 if images.ndim == 3 else images.shape[3])
        return report, export

    def test_the_twelve_methods(self):
        self.assertEqual(set(EXPORTS), set(ALL_TWELVE))
        frame = synthetic_frame(20, 8, 61)
        for cls, expected in EXPORTS.items():
            with self.subTest(cls.__name__):
                require_arial(self, cls)
                report, export = self.described(fit(make(cls), frame), frame)
                self.assertEqual(
                    (export["scaling"], export["limits"], export["lut"], export["polarity"]),
                    expected,
                )
                native = report.numeric["native"]
                mapping = {TINTO: "direct", IGTD: "inverted", REFINED: "direct",
                           DeepInsight: "direct", Fotomics: "direct"}
                self.assertEqual(native["polarity"], mapping.get(cls))
                self.assertEqual(native["dtype"], report.contract["native_dtype"])
                self.assertEqual(report.numeric["coupling"]["status"], "complete")

    def test_variants(self):
        frame = synthetic_frame(20, 8, 62)
        _, export = self.described(fit(make(DeepInsight, png_clip=(0, 1)), frame), frame)
        self.assertEqual(
            (export["scaling"], export["limits"]), ("fixed_limits", (0.0, 1.0))
        )
        self.assertIs(export["replicated_channels"], True)
        _, export = self.described(fit(make(REFINED), frame), frame)
        self.assertIs(export["replicated_channels"], False)
        _, export = self.described(fit(make(TINTO, png_channels=1), frame), frame)
        self.assertEqual(export["channels"], 1)

    def test_npy_writes_no_png(self):
        frame = synthetic_frame(20, 8, 63)
        report = analyze(fit(make(TINTO, format="npy"), frame), frame)
        export = report.numeric["export"]
        self.assertEqual(
            (export["status"], export["reason"]),
            ("not_applicable", "format_npy_writes_no_png"),
        )
        for key, value in export.items():
            if key not in ("status", "reason"):
                self.assertIsNone(value, key)
        coupling = report.numeric["coupling"]
        self.assertEqual(
            (coupling["status"], coupling["reason"]), ("skipped", "format_npy_writes_no_png")
        )
        self.assertTrue(report.features[EXPORT_COLUMNS].isna().all().all())
        values = report.numeric["values"]
        self.assertEqual(values["reason"].tolist(), ["format_npy_writes_no_png"] * len(values))
        self.assertTrue(values["limit_low"].isna().all())
        self.assertFalse(values["min"].isna().any())
        table = self.assert_summary_is_qualified(report)
        self.assertEqual(
            self.measure(table, "n_features_hidden", "features")["quality"], "not_evaluable"
        )


# ----------------------------------------------------------------- G. values


class ValueTests(Base):
    def against(self, report, images, limits):
        """The proportions of G and J computed from the native array."""
        values = report.numeric["values"]
        for domain in ("G", "J"):
            mask = self.mask(report, domain)
            row = values[values["domain"] == domain].iloc[0]
            inside = images[:, mask].astype(np.float64)
            self.assertEqual((row["min"], row["max"]), (inside.min(), inside.max()), domain)
            self.assertEqual((row["limit_low"], row["limit_high"]), limits)
            for column, expected in (
                ("below_low", inside < limits[0]), ("at_low", inside == limits[0]),
                ("at_high", inside == limits[1]), ("above_high", inside > limits[1]),
            ):
                self.assertAlmostEqual(row[column], expected.mean(), places=12, msg=column)

    def test_igtd_with_rows_outside_the_range_of_fit(self):
        train = synthetic_frame(20, 8, 71)
        model = fit(make(IGTD), train)
        rows = train.copy()
        rows.iloc[0, 0], rows.iloc[1, 1] = 1.5, -0.5
        report = analyze(model, rows)
        images = model.transform_to_arrays(rows)
        self.against(report, images, (0.0, 255.0))
        grid = report.numeric["values"].iloc[0]
        self.assertGreater(grid["below_low"], 0.0)
        self.assertGreater(grid["above_high"], 0.0)
        self.assertEqual(report.numeric["native"]["polarity"], "inverted")

    def test_clusters_rounded_and_float_values(self):
        train = synthetic_frame(20, 8, 72)
        rows = train.copy()
        rows.iloc[0] = 3.0
        for dtype in ("uint8", "float64"):
            with self.subTest(dtype):
                model = fit(make(Clusters, format="both", npy_dtype=dtype), train)
                report = analyze(model, rows)
                self.against(report, model.transform_to_arrays(rows), (0.0, 255.0))
                if dtype == "uint8":
                    values = report.numeric["values"]
                    self.assertTrue((values[["below_low", "above_high"]] == 0).all().all())

    def test_scale_per_image_has_no_limits(self):
        frame = synthetic_frame(20, 8, 73)
        report = analyze(fit(make(TINTO), frame), frame, max_rows=5)
        values = report.numeric["values"]
        self.assertEqual(values["reason"].tolist(), ["limits_per_image"] * len(values))
        for column in ("limit_low", "limit_high", "below_low", "at_low", "at_high",
                       "above_high"):
            self.assertTrue(values[column].isna().all(), column)
        self.assertFalse(values[["min", "max"]].isna().any().any())
        self.assertEqual(values["quality"].tolist()[0], "sample")
        table = self.assert_summary_is_qualified(report)
        for name in ("native_min", "native_max", "moran_mean"):
            self.assertEqual(self.measure(table, name, "G", "L")["quality"], "sample", name)


# ----------------------------------------------------------------- H. coupling


class CouplingTests(Base):
    def deepinsight(self, frame, **kwargs):
        settings = dict(relocate=None)
        settings.update(kwargs)
        return fit(make(DeepInsight, **settings), frame)

    def test_scale_per_image_against_the_exported_images(self):
        frame = synthetic_frame(20, 8, 81)
        model = self.deepinsight(frame)
        report = analyze(model, frame)
        probe = _probe.run_probe(model, frame, method="DeepInsight")
        packed = _numeric.run_export_probe(model, probe)
        outside = 0
        for j in range(8):
            records = [int(i) + 1 for i in np.flatnonzero(probe.features == j)]
            images = model.transform_to_arrays(
                probe.table.iloc[[0, *records]], representation="exported"
            )
            exported = np.zeros(images.shape[1:3], dtype=bool)
            for image in images[1:]:
                different = image != images[0]
                exported |= different.any(axis=-1) if different.ndim == 3 else different
            np.testing.assert_array_equal(packed.footprint(j), exported, str(j))
            native = probe.footprint(j).any(axis=2)
            row = report.features.iloc[j]
            self.assertEqual(row["exported_footprint_size"], int(exported.sum()), j)
            self.assertAlmostEqual(row["coupling_ratio"], exported.sum() / native.sum())
            outside += bool(np.any(exported & ~native))
        coupling = report.numeric["coupling"]
        self.assertEqual(coupling["n_features_outside_footprint"], outside)
        ratios = report.features["coupling_ratio"].to_numpy(dtype=np.float64)
        self.assertAlmostEqual(coupling["median_coupling_ratio"], float(np.median(ratios)))
        self.assertAlmostEqual(coupling["max_coupling_ratio"], float(ratios.max()))
        self.assertEqual(
            (coupling["n_records"], coupling["n_invalid_records"]),
            (report.probe["n_records"], 0),
        )
        table = self.assert_summary_is_qualified(report)
        for name in ("median_coupling_ratio", "n_features_outside_footprint",
                     "n_features_hidden"):
            self.assertEqual(self.measure(table, name, "features")["quality"], "estimated")

    def test_fixed_limits_stay_inside_the_native_footprint(self):
        frame = synthetic_frame(20, 8, 81)
        report = analyze(self.deepinsight(frame, png_clip=(0, 1)), frame)
        self.assertEqual(report.numeric["coupling"]["n_features_outside_footprint"], 0)

    def test_a_change_below_one_gray_level_is_hidden(self):
        # On (-1000, 1000) every value of [0, 1] is the gray level of the background.
        frame = synthetic_frame(20, 8, 82)
        report = analyze(self.deepinsight(frame, png_clip=(-1000, 1000)), frame)
        coupling = report.numeric["coupling"]
        self.assertEqual(coupling["n_features_hidden"], 8)
        self.assertEqual(coupling["median_coupling_ratio"], 0.0)
        self.assertEqual(report.features["exported_footprint_size"].tolist(), [0] * 8)
        self.assertTrue((report.features["footprint_size"] > 0).all())


# ----------------------------------------------------------------- I. batch


class BatchTests(Base):
    def test_the_twelve_methods_with_default_settings(self):
        frame = synthetic_frame(20, 8, 91)
        for cls in ALL_TWELVE:
            with self.subTest(cls.__name__):
                require_arial(self, cls)
                batch = analyze(fit(make(cls), frame), frame).batch
                self.assertEqual((batch["status"], batch["reason"]), ("complete", None))
                self.assertIn(batch["result"], ("identical", "rounding_differences"))
                self.assertIs(batch["contract_dependent"], False)
                self.assertEqual((batch["n_rows"], batch["batch_size"]), (8, 20))

    def test_smaller_batch_with_large_images(self):
        frame = synthetic_frame(20, 8, 94)
        model = fit(make(TINTO), frame)
        nbytes = model.transform_to_arrays(frame.iloc[:1]).nbytes
        with patch.object(_probe, "_BLOCK_BYTES", 12 * nbytes):  # twelve images fit in a block
            batch = analyze(model, frame).batch
        self.assertEqual((batch["n_rows"], batch["batch_size"]), (8, 12))
        self.assertIn(batch["result"], ("identical", "rounding_differences"))

    def test_blur_that_depends_on_the_batch(self):
        frame = synthetic_frame(20, 8, 92)
        model = fit(make(TINTO, blur=True, submatrix=False, train_m=True, distance=0.3, steps=2,
                         relocate=None, image_size=(7, 7)), frame)
        report = analyze(model, frame)
        self.assertEqual(report.batch["result"], "different")
        self.assertIs(report.batch["contract_dependent"], True)
        self.assertGreater(report.batch["max_abs_difference"], 0.0)

    def test_transformer_that_depends_on_the_batch(self):
        frame = synthetic_frame(20, 3, 93)
        model = fit(Drawn([[(0, 0)], [(0, 1)], [(1, 0)]], (2, 2), transformer=Shifted()), frame)
        report = analyze(model, frame)
        self.assertEqual(report.batch["result"], "different")
        self.assertIs(report.batch["contract_dependent"], False)
        table = self.assert_summary_is_qualified(report)
        row = self.measure(table, "batch_identical_rows", "rows")
        self.assertEqual((row["value"], row["quality"], row["note"]), (0, "sample", "different"))

    def test_rows_that_cannot_be_drawn(self):
        frame = pd.DataFrame({
            "a": [0.0, 0.1, 0.9, 0.05, 0.6], "b": [0.2, 0.9, 1.0, 0.95, 0.6],
        })
        model = fit(make(DistanceMatrix, transformer=None), frame.iloc[:4])
        batch = analyze(model, frame).batch
        self.assertEqual(
            (batch["result"], batch["n_rows"], batch["batch_size"]), ("identical", 4, 4)
        )
        few = pd.DataFrame({"a": [0.6, 0.5, 0.1], "b": [0.6, 0.5, 0.9]})
        report = analyze(model, few)
        self.assertEqual(
            (report.batch["status"], report.batch["reason"]),
            ("skipped", "not_enough_valid_rows"),
        )
        self.assertIsNone(report.batch["result"])
        table = self.assert_summary_is_qualified(report)
        self.assertEqual(
            self.measure(table, "batch_identical_rows", "rows")["quality"], "not_evaluable"
        )


# ----------------------------------------------------------------- J. time


class TimeTests(Base):
    def test_time_model(self):
        for name, arguments, expected in (
            ("mostly per call", (5.01, 5.17, 17), (4.6206875, 0.0323125)),
            ("per image", (0.5, 8.5, 17), (0.0, 0.5)),
            ("mixed", (3.0, 11.0, 17), (2.5, 0.5)),
            ("noise: tm below t1", (4.0, 3.0, 6), (2.64, 0.06)),
            ("one image", (2.0, 3.0, 1), (0.0, 3.0)),
            ("no single call", (None, 3.0, 6), (0.0, 0.5)),
        ):
            with self.subTest(name):
                found = _probe.time_model(*arguments)
                self.assertAlmostEqual(found[0], expected[0])
                self.assertAlmostEqual(found[1], expected[1])
        self.assertAlmostEqual(_probe.estimate((2.0, 0.5), 3, 10), 11.0)
        # A call that costs the same with one image or seventeen: no jump around t1 = tm.
        estimates = [
            _probe.estimate(_probe.time_model(t1, 5.0, 17), 1, 401)
            for t1 in (4.99, 5.0, 5.01)
        ]
        for found in estimates:
            self.assertAlmostEqual(found, estimates[1])
        self.assertLess(estimates[1], 4 * 5.0)  # the earlier rule gave 5 / 17 * 401

    def limited(self, stage, model, frame):
        """The report when only ``stage`` of ``_report`` has no time, and its warnings."""
        real = getattr(_report, stage)

        def without_time(*args, **kwargs):
            kwargs["max_seconds"] = 1e-9
            return real(*args, **kwargs)

        with patch.object(_report, stage, without_time):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                report = analyze_morphology(model, frame, max_seconds=1000)
        return report, [w for w in caught if "analyze_morphology" in str(w.message)]

    def test_export_skipped(self):
        frame = synthetic_frame(20, 8, 101)
        report, ours = self.limited("run_export_probe", fit(make(TINTO), frame), frame)
        self.assertEqual([(w.category, w.filename) for w in ours], [(UserWarning, __file__)])
        self.assertIn("exported images", str(ours[0].message))
        coupling = report.numeric["coupling"]
        self.assertEqual((coupling["status"], coupling["reason"]), ("skipped", TIME))
        self.assertTrue(report.features[EXPORT_COLUMNS].isna().all().all())
        self.assertEqual((report.rows["status"], report.batch["status"]), ("complete",) * 2)
        self.assert_summary_is_qualified(report)

    def test_batch_skipped_without_a_warning(self):
        frame = synthetic_frame(20, 8, 102)
        report, ours = self.limited("run_batch", fit(make(TINTO), frame), frame)
        self.assertEqual(ours, [])
        self.assertEqual((report.batch["status"], report.batch["reason"]), ("skipped", TIME))
        self.assertIsNone(report.batch["result"])
        self.assertGreater(report.batch["estimated_seconds"], 1e-9)
        table = self.assert_summary_is_qualified(report)
        row = self.measure(table, "batch_max_abs_difference", "rows")
        self.assertEqual((row["quality"], row["note"]), ("not_evaluable", TIME))

    def test_every_stage_skipped(self):
        frame = synthetic_frame(20, 8, 103)
        report = analyze(fit(make(TINTO), frame), frame, max_seconds=1e-9)
        self.assertEqual(report.numeric["coupling"]["reason"], "probe_skipped")
        self.assertEqual(report.batch["reason"], TIME)
        self.assertTrue(report.numeric["values"]["min"].isna().all())
        self.assertTrue(report.spatial["moran_mean"].isna().all())
        self.assert_summary_is_qualified(report)


# ----------------------------------------------------------------- K. nothing changes


class SideEffectTests(Base):
    def test_nothing_changes_nothing_is_written_and_no_rows_are_kept(self):
        frame = synthetic_frame(20, 8, 111)
        before = frame.copy()
        previous = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)
        sizes = []
        original = AbstractImageMethod.transform_to_arrays

        def spy(encoder, X, **kwargs):
            sizes.append(kwargs.get("representation", "native"))
            return original(encoder, X, **kwargs)

        for cls in (TINTO, DeepInsight, Clusters, BarGraph):
            with self.subTest(cls.__name__):
                model = fit(make(cls), frame)
                state = pickle.dumps(model.__dict__)
                del sizes[:]
                with patch.object(AbstractImageMethod, "transform_to_arrays", spy):
                    report = analyze(model, frame)
                self.assertIn("exported", sizes)
                self.assertEqual(pickle.dumps(model.__dict__), state)
                pd.testing.assert_frame_equal(frame, before)
                self.assertEqual(sorted(self.root.rglob("*")), [])
                # Only the smallest and largest native values are kept.
                others = copy.copy(report)
                others.numeric = dict(report.numeric)
                others.numeric["values"] = report.numeric["values"].drop(columns=["min", "max"])
                stored = pickle.dumps(others)
                kept = [v for v in frame.to_numpy().ravel() if struct.pack("<d", v) in stored]
                self.assertEqual(kept, [])


if __name__ == "__main__":
    unittest.main()
