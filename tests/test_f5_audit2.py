"""``TINTOlib.morphology``: the corrections that followed the second audit.

Synthetic data only. Every expected value is worked out here. A test marked as a control also
passes with the previous release candidate; the others do not.
"""

from __future__ import annotations

import sys
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402

from e4_support import make, np, require_arial, synthetic_frame  # noqa: E402
from test_f2_morphology import Drawn, Shifted, analyze, fit  # noqa: E402
from test_f5_audit import Base, blocks_of, notes, spatial_grid  # noqa: E402
from TINTOlib.abstractImageMethod import AbstractImageMethod  # noqa: E402
from TINTOlib.barGraph import BarGraph  # noqa: E402
from TINTOlib.bie import BIE  # noqa: E402
from TINTOlib.clusters import Clusters  # noqa: E402
from TINTOlib.combination import Combination  # noqa: E402
from TINTOlib.distanceMatrix import DistanceMatrix  # noqa: E402
from TINTOlib.featureWrap import FeatureWrap  # noqa: E402
from TINTOlib.morphology import (  # noqa: E402
    _batch, _document, _document_text, _figures, _numeric, _pixels, _practices,
    _practices_text, _probe, _report, _spatial, analyze_morphology, order_audit,
    semivariogram,
)
from TINTOlib.supertml import SuperTML  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

THREE_CELLS = [[(0, 0)], [(0, 1)], [(1, 0)]]


# ----------------------------------------------------------------- 3.1 non-finite values


class SemivariogramTests(Base):
    mask = np.array([[True, True, False]])

    def test_non_finite_values_inside_the_mask(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(bad):
                images = np.array([[[0.0, 1.0, 0.5]], [[0.0, bad, 0.5]], [[bad, 1.0, 0.5]]])
                with self.assertRaisesRegex(ValueError, "2 of 3"):
                    semivariogram(images, self.mask)

    def test_outside_the_mask_they_do_not_matter(self):  # control
        # One pair with a difference of 1: gamma = 1 / 2, and the sill is the same.
        for outside in (0.5, np.nan, np.inf, -np.inf):
            with self.subTest(outside):
                first = semivariogram(np.array([[[0.0, 1.0, outside]]]), self.mask).iloc[0]
                self.assertEqual((first["gamma"], first["gamma_normalized"]), (0.5, 1.0))

    def test_a_nearly_constant_image_still_adds_nothing(self):  # control
        images = np.array([[[1e16, 1e16 + 8]], [[0.0, 1.0]]])
        first = semivariogram(images, np.ones((1, 2), dtype=bool)).iloc[0]
        self.assertEqual((first["gamma"], first["gamma_normalized"]), (0.25, 1.0))


# ----------------------------------------------------------------- 3.2 pixel by pixel


class ComparisonTests(Base):
    def test_each_pixel_against_its_own_value(self):
        same = _batch.equal_up_to_rounding
        large = np.array([[1e9, 1.0]])
        self.assertFalse(same(large, np.array([[1e9, 1.5]])))
        self.assertTrue(same(large, np.array([[1e9, 1.0 + 1e-9]])))
        self.assertTrue(same(np.array([[0.0, 1.0]]), np.array([[1e-17, 1.0]])))

    def test_the_batch_check_sees_the_small_pixel(self):
        frame = synthetic_frame(2, 2, 601)

        def render(encoder, rows):
            found = np.array([[[1e9, 1.0]]] * len(rows))
            if len(rows) > 1:
                found[-1, 0, 1] = 1.5
            return found

        with patch.object(_probe, "_render", render):
            batch = _batch.run_batch(
                None, frame, range(2), contract_dependent=False, rate=(0.0, 0.001)
            )
        self.assertEqual((batch["result"], batch["max_abs_difference"]), ("different", 0.5))

    def test_the_audits_see_it_too(self):
        frame = synthetic_frame(6, 2, 602)
        for value, expected in ((1.5, "different"), (1.0 + 1e-9, "rounding_differences")):
            with self.subTest(expected):
                made = []

                def factory():
                    made.append(make(DistanceMatrix))
                    return made[-1]

                def render(encoder, rows):
                    small = 1.0 if encoder is made[0] else value  # made[0]: the reference
                    return np.array([[[1e9, small]]] * len(rows))

                with patch.object(_probe, "_render", render):
                    table = order_audit(factory, frame, n_permutations=1)
                self.assertEqual(table["result"].tolist(), [expected] * 2)

    def test_the_sentence_of_the_rounding(self):
        self.assertIn(
            "no pixel changes by more than about a millionth of its value",
            _document_text.BATCH_SENTENCES["rounding_differences"],
        )


# ----------------------------------------------------------------- 3.3 memory


class MemoryTests(Base):
    def drawn_in(self, function):
        """The result of ``function`` and the number of rows of each call that draws."""
        sizes, original = [], AbstractImageMethod.transform_to_arrays

        def spy(encoder, X, **kwargs):
            sizes.append(len(X))
            return original(encoder, X, **kwargs)

        with patch.object(AbstractImageMethod, "transform_to_arrays", spy):
            found = function()
        return found, sizes

    def fitted(self, seed, rows=20):
        frame = synthetic_frame(rows, 8, seed)
        model = fit(make(TINTO), frame)
        return model, frame, model.transform_to_arrays(frame.iloc[:1]).nbytes

    def rows_of(self, model, frame):
        return _probe.run_rows(
            model, frame, range(len(frame)), statistics=_numeric.RowStatistics
        )

    def test_the_masks_count_for_the_probe(self):
        model, frame, _ = self.fitted(611)
        records = (2 * 8 + 1) * 8 * 8
        masks = 2 * 8 * 5  # 36 cells in 5 bytes, for the probe and the exported one
        with patch.object(_probe, "_PROBE_BYTES", records):
            report = analyze(model, frame)
        self.assertEqual(report.probe["reason"], "too_many_features_to_probe")
        self.assertIn("with this many features and pixels", report.not_checked()[0]["why"])
        with patch.object(_probe, "_PROBE_BYTES", records + masks):
            self.assertEqual(analyze(model, frame).probe["status"], "complete")

    def test_the_pilot_of_the_rows_fits_in_a_block(self):
        model, frame, nbytes = self.fitted(612, rows=40)
        with patch.object(_probe, "_BLOCK_BYTES", 2 * nbytes):
            found, sizes = self.drawn_in(lambda: self.rows_of(model, frame))
        self.assertEqual((found.status, max(sizes)), ("complete", 2))

    def test_a_batch_that_does_not_fit_is_skipped_before_the_pilot(self):
        frame = synthetic_frame(20, 3, 613)
        model = fit(Drawn(THREE_CELLS, (2, 2), transformer=Shifted()), frame)
        with patch.object(_probe, "_BATCH_BYTES", 8):
            found, sizes = self.drawn_in(lambda: self.rows_of(model, frame))
        self.assertEqual((found.reason, max(sizes)), ("batch_too_large", 1))

    def test_the_batch_check_has_what_fits(self):
        model, frame, nbytes = self.fitted(614)
        with patch.object(_probe, "_BLOCK_BYTES", 3 * nbytes):
            batch = analyze(model, frame).batch
        self.assertEqual((batch["n_rows"], batch["batch_size"]), (3, 3))
        with patch.object(_probe, "_BLOCK_BYTES", nbytes):
            report = analyze(model, frame)
        self.assertEqual(
            (report.batch["status"], report.batch["reason"]),
            ("skipped", "two_images_do_not_fit"),
        )
        self.assertIn(
            "two synthetic images do not fit in the memory set aside for this check",
            [item["why"] for item in report.not_checked()],
        )

    def test_the_semivariogram_of_the_report_has_a_budget(self):
        model, frame, _ = self.fitted(615)
        # The probe takes 1168 bytes; the semivariogram of 8 pixels, 16 * 42 * 8.
        with patch.object(_probe, "_PROBE_BYTES", 2000):
            report = analyze(model, frame)
            public = semivariogram(
                model.transform_to_arrays(frame), report.supports["masks"]["J"]
            )
        self.assertEqual(report.probe["status"], "complete")
        self.assertEqual(report.variogram["reason"], "semivariogram_too_large")
        self.assertIn("the semivariogram", [item["what"] for item in report.not_checked()])
        self.assertEqual(len(public), 6)  # the public function has no limit


# ----------------------------------------------------------------- 3.4 supports


class SupportTests(Base):
    def exact(self, seed):
        frame = synthetic_frame(20, 8, seed)
        model = fit(make(TINTO), frame)
        report = analyze(model, frame)
        self.assertEqual(self.numbers(report, "J")["quality"], "exact")
        return model, frame, report

    def test_a_pixel_that_varies_outside_j(self):
        model, frame, clean = self.exact(621)
        row, column = np.argwhere(~clean.supports["masks"]["J"])[0]
        original = _report.run_rows

        def one_more(*args, **kwargs):
            found = original(*args, **kwargs)
            found.variable[row, column, 0] = True
            return found

        with patch.object(_report, "run_rows", one_more):
            report = analyze(model, frame)
        self.assertEqual(self.numbers(report, "J")["quality"], "lower_bound")
        self.assertEqual(
            report.probe["inconsistencies"],
            [{"kind": "variable_outside_support", "n_cells": 1}],
        )

    def test_a_record_that_could_not_be_drawn(self):
        model, frame, _ = self.exact(622)
        original = _report.run_probe

        def one_less(*args, **kwargs):
            found = original(*args, **kwargs)
            found.valid[0] = False  # the other record of that feature is still there
            return found

        with patch.object(_report, "run_probe", one_less):
            report = analyze(model, frame)
        self.assertEqual(self.numbers(report, "J")["quality"], "lower_bound")

    def test_the_warning_only_when_the_loss_could_be_proven(self):
        frame = synthetic_frame(12, 3, 623)
        model = fit(Drawn(THREE_CELLS, (2, 2)), frame)
        cases = (  # the last two are controls
            ("overwritten", False, 0), ("overwritten", True, 1), ("zero_bar_height", False, 1),
        )
        for loss, separable, expected in cases:
            with self.subTest(loss=loss, separable=separable):

                class Wrong(_report.Contract):
                    def __init__(self, encoder, table):
                        super().__init__(encoder, table)
                        self.losses = {0: loss}
                        self.separable = separable

                with patch.object(_report, "Contract", Wrong), \
                        warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    report = analyze_morphology(model, frame)
                self.assertEqual(sum("as lost" in str(w.message) for w in caught), expected)
                self.assertEqual(
                    [item["kind"] for item in report.probe["inconsistencies"]],
                    ["loss_with_influence"],
                )


# ----------------------------------------------------------------- 3.5 the average figure


class AverageFigureTests(Base):
    def made(self, seed):
        return self.report(make(TINTO), synthetic_frame(20, 8, seed))

    def panels(self, report):
        return _figures.average(report, _figures.agg_figure)

    def test_values_that_could_not_be_computed(self):
        report = self.made(631)
        cell = tuple(np.argwhere(report.supports["masks"]["J"])[0])
        mean = report.average["mean"].copy()
        mean[cell] = np.nan
        report.average["mean"] = mean
        left, right = self.panels(report)
        self.assertEqual(
            [item.get_text() for item in left.get_legend().get_texts()], ["not computed"]
        )
        self.assertIsNone(right.get_legend())
        self.assertTrue(left.images[0].get_array().mask[cell])
        self.assertFalse(left.images[1].get_array().mask[cell])

    def test_a_panel_without_any_value(self):
        report = self.made(632)
        report.average["std"] = np.full(report.average["std"].shape, np.nan)
        _, right = self.panels(report)
        self.assertEqual(len(right.images), 0)
        self.assertEqual([item.get_text() for item in right.texts], ["no value could be computed"])

    def test_pixels_that_vary_outside_j_are_shown(self):
        report = self.made(633)
        masks = dict(report.supports["masks"])
        cell = tuple(np.argwhere(~masks["J"])[0])
        variable = masks["V"].copy()
        variable[cell] = True
        report.supports["masks"] = {**masks, "V": variable}
        left, _ = self.panels(report)
        self.assertFalse(left.images[0].get_array().mask[cell])


# ----------------------------------------------------------------- 3.6 rows behind a number


class RowCountTests(Base):
    def fitted(self, seed, rows=48):
        frame = synthetic_frame(rows, 8, seed)
        return fit(make(TINTO), frame), frame

    def test_the_subtitle_says_how_many_rows_were_drawn(self):
        model, frame = self.fitted(641)
        sample = _document._subtitle(analyze(model, frame, max_rows=20))
        self.assertTrue(sample.endswith("48 TRAIN rows, 20 of them drawn"), sample)
        self.assertTrue(_document._subtitle(analyze(model, frame)).endswith("48 TRAIN rows"))

    def test_rows_that_were_not_drawn(self):
        model, frame = self.fitted(647)
        report = analyze(model, frame, max_seconds=1e-9)
        self.assertEqual(report.rows["status"], "skipped")
        end = "48 TRAIN rows, none of them drawn"
        self.assertTrue(_document._subtitle(report).endswith(end))
        for detail in ("full", "basic"):
            with self.subTest(detail):
                self.assertIn(end, " ".join(report.to_text(detail=detail).split()))

    def test_the_rows_behind_the_spatial_table(self):
        model, frame = self.fitted(642)
        start = "These are averages over the synthetic images of "
        measured = ", measured before zoom and before the PNG."
        for max_rows, end in ((20, "20 of the 48 TRAIN rows"), (None, "48 TRAIN rows")):
            report = analyze(model, frame, max_rows=max_rows)
            for detail in ("full", "basic"):
                with self.subTest(max_rows=max_rows, detail=detail):
                    self.assertEqual(spatial_grid(report, detail=detail)[4][0], start + end + measured)

    def test_images_without_a_value(self):
        model, frame = self.fitted(643, rows=20)
        report = analyze(model, frame)
        row = report.spatial.index[report.spatial["domain"] == "G"][0]
        for number, end in (
            (2, "2 of them have no value in G and are left out."),
            (1, "1 of them has no value in G and is left out."),
        ):
            with self.subTest(number):
                report.spatial.loc[row, "undefined_images"] = number
                self.assertTrue(spatial_grid(report)[4][0].endswith(end))

    def test_the_channel_and_the_estimated_support(self):
        report = self.report(make(Combination), synthetic_frame(20, 8, 644))
        table = report.spatial
        row = table.index[(table["domain"] == "G") & (table["channel"] == "R")][0]
        report.spatial.loc[row, "undefined_images"] = 2
        grid = spatial_grid(report)
        self.assertIn("no value in G of channel R", grid[4][0])
        described = [cells[2] for cells in grid[3] if cells[1].startswith("J")]
        self.assertTrue(described)
        self.assertTrue(all(" (approximate)" in what for what in described))

    def test_values_out_of_range_are_not_called_constant(self):
        frame = synthetic_frame(12, 4, 645) * 1e200
        cells = [[(0, 0)], [(0, 1)], [(1, 0)], [(1, 1)]]
        model = fit(Drawn(cells, (2, 2)), frame)
        # Without the change of scale, the squares leave the range of float64.
        with patch.object(_spatial, "_SAFE_SCALE", (0.0, np.inf)):
            report = analyze(model, frame)
        found = report.spatial[report.spatial["domain"] == "G"].iloc[0]
        self.assertEqual(found["reason"], "values_out_of_range")

    def test_no_minus_zero(self):
        self.assertEqual(_practices.decimals(-0.001), "0.00")
        self.assertEqual(_practices.decimals(-0.01), "-0.01")
        model, frame = self.fitted(646, rows=20)
        report = analyze(model, frame)
        row = report.spatial.index[report.spatial["domain"] == "G"][0]
        report.spatial.loc[row, "moran_mean"] = -0.001
        _, _, head, rows, _ = spatial_grid(report)
        self.assertEqual(rows[0][head.index("Moran's I")], "0.00")


# ----------------------------------------------------------------- 3.7 the code of BP1


class TargetCodeTests(Base):
    def test_the_code_keeps_the_encoder_and_its_settings(self):
        train = synthetic_frame(20, 3, 651)
        train.columns = ["a", "y", "b"]
        train["a"] = 0.5
        features = synthetic_frame(20, 3, 652).iloc[:, [0, 2]]
        features.columns = ["a", "b"]
        scaler = MinMaxScaler()
        model = fit(make(
            FeatureWrap, problem="regression", target=1, bins=3, image_size=(3, 5),
            transformer=scaler,
        ), train)
        code = notes(analyze(model, features))["BP1"]["code"]
        self.assertNotIn("FeatureWrap(", code)

        space = {"train": train.copy(), "X_train": features.copy(), "encoder": model}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(code, space)
        self.assertIs(space["encoder"], model)
        self.assertEqual(
            (model.bins, tuple(model.size), model._fit_target_label), (3, (3, 5), "y")
        )
        self.assertIs(model.transformer, scaler)


# ----------------------------------------------------------------- 3.8 texts


class TextTests(Base):
    def test_the_new_texts(self):
        self.assertIn(
            "can be background, hold something constant or be undetermined",
            _document_text.FIGURES["overview"][2],
        )
        self.assertEqual(
            _document_text.FIGURES["images"][2],
            "Look for differences between rows that you know are different. Small differences "
            "can be hard to see in the colors: the exact values are in the arrays.",
        )
        self.assertEqual(
            _document_text.FIGURES["average"][2],
            "A model learns from what changes. A pixel that is always the same gives no way to "
            "tell one row from another.",
        )
        self.assertIn(
            "in B, the value of each feature repeated along its row",
            _document_text.METHODS["Combination"][1][1],
        )

    def test_the_legend_of_the_diagonal(self):
        report = self.report(make(DistanceMatrix), synthetic_frame(20, 4, 661))
        panel = report.plot_pixels()
        self.assertEqual(
            [item.get_text() for item in panel.get_legend().get_texts()],
            ["a feature with itself", "pair of features"],
        )

    def test_the_diagonal_of_pixel_map(self):  # control
        report = self.report(make(DistanceMatrix), synthetic_frame(20, 4, 662))
        table = report.pixel_map()
        diagonal = table[table["row"] == table["column"]]
        self.assertEqual(diagonal["holds"].tolist(), ["feature"] * 4)
        self.assertEqual(diagonal["n_features"].tolist(), [1] * 4)


# ----------------------------------------------------------------- 3.9 legible figures


def shown_texts(figure):
    """``[(text, box)]`` of every text that the figure shows."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    found = [] if figure._suptitle is None else [figure._suptitle]
    for axes in figure.axes:
        found += list(axes.texts)
        if axes.get_legend() is not None:
            found += axes.get_legend().get_texts()
        if not axes.axison:
            continue
        found += [axes.title, axes.xaxis.label, axes.yaxis.label]
        for ticks, labels, limits in (
            (axes.get_xticks(), axes.get_xticklabels(), axes.get_xlim()),
            (axes.get_yticks(), axes.get_yticklabels(), axes.get_ylim()),
        ):
            low, high = sorted(limits)
            found += [label for tick, label in zip(ticks, labels) if low <= tick <= high]
    return [
        (item.get_text(), item.get_window_extent(renderer))
        for item in found if item.get_text() and item.get_visible()
    ]


class LegibleFigureTests(Base):
    SIZES = (("full", None), ("saved", _document._PIXELS_SIZE))

    def long_names(self, seed):
        frame = synthetic_frame(40, 30, seed)
        frame.columns = [f"a_very_long_measurement_name_{i:02d}" for i in range(30)]
        return frame

    def draw(self, report, size):
        return _pixels.plot_pixels(
            report, report._layout, new_figure=_figures.agg_figure, max_size=size
        )

    def assert_apart(self, figure):
        shown = shown_texts(figure)
        for k, (first, a) in enumerate(shown):
            for second, b in shown[k + 1:]:
                wide = min(a.x1, b.x1) - max(a.x0, b.x0)
                high = min(a.y1, b.y1) - max(a.y0, b.y0)
                self.assertFalse(wide > 1 and high > 1, f"{first!r} over {second!r}")

    def assert_in_their_regions(self, panel, places):
        renderer = panel.figure.canvas.get_renderer()
        for item in panel.texts:
            x, y = item.get_position()
            own = [
                p for p in places
                if p["column"] + (p["width"] - 1) / 2 == x
                and p["row"] + (p["height"] - 1) / 2 == y
            ]
            self.assertEqual(len(own), 1, item.get_text())
            left, top = own[0]["column"] - 0.5, own[0]["row"] - 0.5
            corners = panel.transData.transform(
                [(left, top), (left + own[0]["width"], top + own[0]["height"])]
            )
            (x0, y0), (x1, y1) = np.sort(corners, axis=0)
            box = item.get_window_extent(renderer)
            self.assertTrue(
                box.x0 >= x0 - 1 and box.x1 <= x1 + 1 and box.y0 >= y0 - 1 and box.y1 <= y1 + 1,
                item.get_text(),
            )

    def test_thirty_long_names_on_the_axes_of_the_pairs(self):
        report = self.report(make(DistanceMatrix), self.long_names(671))
        for label, size in self.SIZES:
            with self.subTest(label):
                panel = self.draw(report, size)
                self.assert_apart(panel.figure)
                if size is not None:  # there is no room for the names: numbers and their key
                    ticks = [item.get_text() for item in panel.get_xticklabels()]
                    self.assertTrue(ticks and all(tick.isdigit() for tick in ticks), ticks)
                    keys = [item.get_text() for axes in panel.figure.axes for item in axes.texts]
                    self.assertTrue(any(key.startswith("0  a_") for key in keys), keys)

    def test_thirty_bars(self):
        report = self.report(make(BarGraph), self.long_names(672))
        for label, size in self.SIZES:
            with self.subTest(label):
                panel = self.draw(report, size)
                self.assert_apart(panel.figure)
                self.assert_in_their_regions(panel, report._layout["places"])
                if len(panel.texts) < 30:
                    title = " ".join(panel.get_title().split())
                    self.assertIn("not every region is numbered", title)

    def test_many_features_in_a_pixel(self):
        # 196 features are almost the same one, so they fall together on the canvas.
        generator = np.random.default_rng(673)
        values = generator.uniform(size=(40, 1)) + 1e-3 * generator.uniform(size=(40, 200))
        values[:, :4] = generator.uniform(size=(40, 4))
        frame = pd.DataFrame(values, columns=[f"h{i:03d}" for i in range(200)])
        report = self.report(make(TINTO, image_size=(16, 16), relocate=None), frame)
        for label, size in self.SIZES:
            with self.subTest(label):
                panel = self.draw(report, size)
                self.assert_apart(panel.figure)
                self.assert_in_their_regions(panel, report._layout["places"])
                title = " ".join(panel.get_title().split())
                self.assertIn(
                    "some pixels hold too many features to write: use report.pixel_map()", title
                )


# ----------------------------------------------------------------- the audit of the reports

BLURRED = dict(image_size=(9, 9), blur=True, relocate=None, distance=1, steps=2)


class AuditedReportTests(Base):
    def test_blur_is_not_empty_space(self):
        report = self.report(make(TINTO, **BLURRED), synthetic_frame(20, 8, 911))
        note = notes(report)["BP5"]
        self.assertEqual(note["title"], _practices_text.BP5_TITLE_FITS)
        self.assertEqual(
            note["problem"],
            "The image size is 9x9: 81 pixels for the centers of 8 features. Blur also uses "
            "the pixels around them.",
        )
        self.assertEqual(_document._sizes(report)[2][-1], "Pixels without a center")
        sharp = self.report(make(TINTO, image_size=(9, 9)), synthetic_frame(20, 8, 911))
        self.assertEqual(notes(sharp)["BP5"]["title"], _practices_text.BP5_TITLE_EMPTY)
        self.assertEqual(_document._sizes(sharp)[2][-1], "Pixels to spare")

    def test_bp5_with_blur_does_not_speak_of_empty_space(self):
        report = self.report(make(TINTO, **BLURRED), synthetic_frame(20, 8, 916))
        note = notes(report)["BP5"]
        self.assertEqual(note["why_it_matters"], _practices_text.BP5_WHY_BLUR)
        self.assertEqual(note["why_it_helps"], _practices_text.BP5_HELPS_BLUR)
        for column, value in note.items():
            if isinstance(value, str):
                with self.subTest(column):
                    self.assertNotIn("empty", value.lower())
                    self.assertNotIn("to spare", value.lower())
        sharp = self.report(make(TINTO, image_size=(9, 9)), synthetic_frame(20, 8, 916))
        note = notes(sharp)["BP5"]
        self.assertEqual(
            note["why_it_matters"],
            f"{_practices_text.BP5_WHY} {_practices_text.BP5_WHY_FREE}",
        )
        self.assertEqual(note["why_it_helps"], _practices_text.BP5_HELPS)

    def test_the_first_figure_with_blur(self):
        for settings, title, center in (
            (BLURRED, "Where each feature has its center", True),
            (dict(image_size=(9, 9)), "What each pixel holds", False),
        ):
            with self.subTest(title):
                report = self.report(make(TINTO, **settings), synthetic_frame(20, 4, 912))
                figure = blocks_of(report, "figure", figures=True)[0]
                self.assertEqual(figure[2], title + ".")
                panel = report.plot_pixels()
                self.assertTrue(panel.figure._suptitle.get_text().startswith(title))
                # the legend is in the axes of the key, not in the panel
                legend = next(
                    axes.get_legend() for axes in panel.figure.axes if axes.get_legend()
                )
                shown = [item.get_text() for item in legend.get_texts()]
                # the two entries of the pixels of features; the last one is the empty pixels
                self.assertEqual([item.startswith("center of ") for item in shown[:1]], [center])
                self.assertTrue(any(item.endswith("one feature") for item in shown), shown)
        self.assertEqual(
            _document_text.FIGURES["pixels_blur"][1],
            "Each colored pixel is the center of a feature, or of several. Blur also changes "
            "the pixels around it.",
        )

    def test_the_scale_of_each_row_is_in_the_report(self):
        ends = {DistanceMatrix: "", Combination: ", in channels R and B"}
        for cls, channels in ends.items():
            with self.subTest(cls.__name__):
                report = self.report(make(cls), synthetic_frame(20, 8, 913))
                tiles = [tile[:2] for tile in blocks_of(report, "tiles")[0][1]]
                self.assertIn(
                    ("by row", "scale of the values, before the PNG" + channels), tiles
                )
                self.assertNotIn("scale of the PNG", [tile[1] for tile in tiles])
                text = " ".join(report.to_text().split())
                self.assertIn(
                    "Before that, the method scales the values of each row on their own"
                    + channels + ".", text,
                )
                self.assertIn("are scaled from 0 to 1 with the smallest and the largest", text)
                self.assertIn(
                    "the scale of each row depends on all its features",
                    notes(report)["BP9"]["how_it_happens"],
                )

    def test_two_rows_that_give_the_same_image(self):
        first = np.array([0.1, 0.4, 0.2, 0.7])
        rows = pd.DataFrame(
            np.vstack([first, 0.5 * first + 0.25]), columns=["f0", "f1", "f2", "f3"]
        )
        for cls, channels in ((DistanceMatrix, None), (Combination, (0, 2))):
            with self.subTest(cls.__name__):
                model = fit(make(cls, transformer=None, format="npy"), rows)
                images = model.transform_to_arrays(rows)
                if channels is not None:
                    images = images[..., list(channels)]
                np.testing.assert_allclose(images[1], images[0], rtol=0, atol=1e-6)

    def test_the_names_of_the_spatial_table(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 914))
        _, _, head, _, after = spatial_grid(report)
        self.assertIn("Neighbor pairs", head)
        self.assertNotIn("Neighbors", head)
        self.assertTrue(after[0].endswith(", measured before zoom and before the PNG."))
        self.assertEqual(_practices.at_random(101), "-0.01")
        self.assertEqual(_practices.at_random(401), "about 0")
        report.spatial.loc[report.spatial["domain"] == "G", "nodes"] = 401
        _, _, head, rows, _ = spatial_grid(report)
        self.assertEqual(rows[0][head.index("If random")], "about 0")

    def test_the_tile_of_the_changed_pixels(self):
        def label(report):
            tiles = blocks_of(report, "tiles")[0][1]
            return next(tile[1] for tile in tiles if "changed by the features" in tile[1])

        plain = "of the synthetic image is changed by the features"
        report = self.report(make(TINTO), synthetic_frame(20, 8, 915))
        self.assertEqual(label(report), plain)
        summary = report.supports["summary"]
        summary.loc[summary["domain"] == "J", "quality"] = "lower_bound"
        self.assertEqual(label(report), plain + " (at least)")
        report = self.report(make(Combination), synthetic_frame(20, 8, 915))
        self.assertEqual(label(report), plain + ", in at least one channel")

    def test_what_a_pixel_means(self):
        def means(method):
            return next(
                text for head, text, _ in _document_text.METHODS[method]
                if head == _document_text.MEANS
            )

        for method in ("DeepInsight", "Fotomics"):
            self.assertEqual(
                means(method),
                "One feature, or the average of those that share it, weighted by relevance "
                "with the option `group_method='rev'`.",
            )
        self.assertEqual(
            means("BarGraph"),
            "Part of the bar of one feature, which is longer when the value is larger.",
        )
        self.assertEqual(means("BIE"), "One bit of the number, which is stored with 32 or 64 bits.")
        self.assertEqual(
            means("FeatureWrap"),
            "Eight bits, which can belong to more than one feature. Each feature is cut into "
            "intervals, learned in `fit`, and its bits say in which one the value falls.",
        )

    def test_the_limits_of_relocation(self):
        base = _practices_text.BP1_LIMITS_RELOCATION
        self.assertEqual(
            base,
            "Relocation gave better results in most of our comparisons on development data, "
            "but not in every dataset or architecture. Compare both options with validation "
            "data.",
        )
        self.assertEqual(_practices._relocation_limits("TINTO"), base)
        self.assertEqual(
            _practices._relocation_limits("Fotomics"),
            base + " Fotomics was not compared with its default settings.",
        )

    def test_the_replaced_sentences_are_gone(self):
        def strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for item in value.values():
                    yield from strings(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    yield from strings(item)

        texts = [
            text for module in (_practices_text, _document_text)
            for name, value in vars(module).items() if not name.startswith("__")
            for text in strings(value)
        ]
        for old in (
            "A model cannot learn from a feature", "no later layer can tell them apart",
            "The collision rate must be 0", "No feature may be lost",
            "one very large feature changes the", "always means the same value",
            "gave similar accuracy", "It affects the extreme cases", "by construction",
            "If no feature has a neighbor", "No cluster should have",
            "one number for each pixel", "similar features are close.",
            "could have been placed anywhere", "whose length is the value",
            "as the computer stores it", "takes about 30 seconds at most",
            "two or three pages", "Neighboring pixels are alike when", "97 of " + "132",
        ):
            with self.subTest(old):
                self.assertEqual([text for text in texts if old in text], [])


# ----------------------------------------------------------------- the notes of CLUSTERS


class ClusterNoteTests(Base):
    MIXED = dict(algorithm="mixMethod")
    CASES = (  # settings, one pixel, several, every pixel is a latent factor
        (dict(), "cluster", "clusters", False),
        (dict(algorithm="factor"), "latent factor", "latent factors", True),
        (dict(MIXED, ensamMethod=["kmeans", "factor"]),
         "cluster or factor", "clusters or factors", False),
        (dict(MIXED, ensamMethod=["kmeans", "gaussianMix"]), "cluster", "clusters", False),
        (dict(MIXED, ensamMethod=["factor"]), "latent factor", "latent factors", True),
    )

    def separated(self, report):
        """The notes of a report whose changed pixels do not touch each other."""
        summary = report.supports["summary"]
        summary.loc[summary["domain"] == "J", "edges"] = 0
        return notes(report)

    def test_the_pixels_are_not_features(self):
        frame = synthetic_frame(60, 8, 921)
        for settings, thing, things, factors in self.CASES:
            with self.subTest(**settings):
                found = self.separated(self.report(make(Clusters, **settings), frame))
                note = found["BP11"]
                self.assertEqual(note["title"], f"Flips and rotations move the {things}")
                self.assertEqual(
                    note["problem"],
                    f"In these synthetic images the position says which {thing} a pixel is.",
                )
                self.assertTrue(note["how_it_happens"].endswith(
                    f"Here, the flip puts the value of one {thing} in the place of another."
                ))
                self.assertTrue(
                    note["why_it_matters"].endswith(f"In a crop, some {things} disappear.")
                )
                note = found["BP6"]
                self.assertTrue(note["why_it_helps"].startswith(
                    f"A saved encoder always puts the same {thing} in the same pixel. The audits"
                ))
                self.assertEqual(
                    note["how_it_happens"],
                    _practices_text.BP6_HOW_FACTORS if factors
                    else _practices_text.BP6_HOW["Clusters"],
                )
                self.assertNotIn("BP4", found)

    def test_kde_keeps_the_texts_of_the_features(self):
        model = Clusters(problem="unsupervised", algorithm="kde", metric="euclidean")
        found = self.separated(self.report(model, synthetic_frame(60, 8, 922)))
        note = found["BP11"]
        self.assertEqual(note["title"], _practices_text.BP11_TITLE)
        self.assertEqual(note["problem"], _practices_text.BP11_PROBLEM)
        self.assertEqual(note["how_it_happens"], _practices_text.BP11_HOW)
        self.assertEqual(note["why_it_matters"], _practices_text.BP11_WHY)
        self.assertEqual(found["BP6"]["why_it_helps"], _practices_text.BP6_HELPS)
        self.assertIn("BP4", found)


class CorrelatedTests(Base):
    def what_to_do(self, model):
        frame = synthetic_frame(20, 8, 923, target=True)
        report = analyze(fit(model, frame), frame.drop(columns="label"))
        return notes(report)["BP6"]["what_to_do"]

    def test_bie_has_no_seed(self):
        self.assertEqual(
            self.what_to_do(make(BIE, problem="classification")),
            "Fix the column order, and save the fitted encoder.",
        )

    def test_supertml_keeps_the_seed(self):
        require_arial(self, SuperTML)
        model = make(SuperTML, problem="classification", feature_importance=True)
        self.assertEqual(self.what_to_do(model), _practices_text.BP6_TRY_TARGET)


class OverviewLegendTests(Base):
    def test_the_legend_is_under_the_numbers_of_the_axis(self):
        frame = synthetic_frame(20, 3, 924)
        for grid in ((13, 32), (20, 20), (32, 4)):
            with self.subTest(grid):
                report = analyze(fit(Drawn(THREE_CELLS, grid), frame), frame)
                panel = report.plot()["domains"]
                figure = panel.figure
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()
                legend = panel.get_legend().get_window_extent(renderer)
                numbers = [
                    label.get_window_extent(renderer)
                    for label in panel.get_xticklabels() if label.get_text()
                ]
                self.assertTrue(numbers)
                self.assertFalse(any(legend.overlaps(box) for box in numbers))
                self.assertLess(legend.y1, min(box.y0 for box in numbers))
                self.assertGreaterEqual(legend.y0, 0.0)  # inside the figure


# ----------------------------------------------------------------- an overview of one color

SHOWS = "On the left, what each pixel is. On the right, how many features change it."
BOTH = (
    "both maps have a single color. In this check, every pixel is changed by {} and varies "
    "between these rows, so none is empty or constant."
)
LEFT = (
    "the map on the left has a single color. In this check, every pixel is changed by some "
    "feature and varies between these rows, so none is empty or constant."
)
NORMAL = "This is normal in CLUSTERS, because each pixel depends on all the features at once."


class OneColorOverviewTests(Base):
    def clusters(self, **settings):
        return self.report(make(Clusters, **settings), synthetic_frame(40, 8, 934))

    def mixed(self):
        return self.clusters(algorithm="mixMethod", ensamMethod=["kmeans", "gaussianMix"])

    def added(self, report):
        """What the caption of the figure adds to its two sentences; the figure is there."""
        captions = [
            block[3] for block in _document.build(report, figures=True)
            if block[0] == "figure" and block[1][0][0] == "overview"
        ]
        self.assertEqual(len(captions), 1)
        self.assertTrue(captions[0].startswith(SHOWS))
        return captions[0][len(SHOWS):]

    def count_everywhere(self, report, number):
        report.supports["multiplicity"] = np.full_like(report.supports["multiplicity"], number)

    def count_one_less_somewhere(self, report):
        changed = report.supports["multiplicity"].copy()
        changed[0, 0] -= 1
        report.supports["multiplicity"] = changed

    def constant_everywhere(self, report):
        masks = dict(report.supports["masks"])
        masks["V"] = np.zeros_like(masks["V"])
        report.supports["masks"] = masks

    def test_every_feature_changes_every_cluster(self):  # cases 1 and 2
        report = self.clusters()  # 4 clusters in (2, 2): every pixel holds one
        sentence = f" Here {BOTH.format('8 features')} {NORMAL}"
        self.assertEqual(self.added(report), sentence)
        folder = self.folder("one-color")
        folder.mkdir()
        written = report.save(folder / "r.html").read_text(encoding="utf-8")
        self.assertIn(f"{SHOWS}{sentence} <b>Why it matters.</b>", written)
        written = report.save(folder / "r.md").read_text(encoding="utf-8")
        self.assertIn(f"at once. **Why it matters.**", written)
        self.assertTrue((folder / "r_files" / "overview.png").is_file())
        self.assertTrue(report.save(folder / "r.pdf").is_file())

        for detail in ("full", "basic"):
            self.assertNotIn("single color", report.to_text(detail=detail))
        written = report.save(folder / "b.html", detail="basic").read_text(encoding="utf-8")
        self.assertNotIn("single color", written)
        panels = report.plot()
        for name in ("domains", "multiplicity"):
            self.assertEqual(len(panels[name].images), 1, name)

    def test_not_every_feature_changes_every_cluster(self):  # case 1
        report = self.clusters()
        self.count_everywhere(report, 7)  # written by hand: 7 of the 8 features
        self.assertEqual(self.added(report), f" Here {BOTH.format('7 features')}")

    def test_kde_has_one_feature_in_each_pixel(self):  # case 1
        model = Clusters(problem="unsupervised", algorithm="kde", image_size=(2, 4))
        report = self.report(model, synthetic_frame(40, 8, 935))
        self.assertEqual(self.added(report), f" Here {BOTH.format('1 feature')}")

    def test_an_uneven_count(self):  # case 3
        report = self.clusters()
        self.count_one_less_somewhere(report)  # by hand: every pixel is still of one class
        self.assertEqual(self.added(report), f" Here {LEFT}")

    def test_nothing_is_added_otherwise(self):  # case 4
        self.assertEqual(self.added(self.clusters(n_clusters=3)), "")  # one pixel is free
        report = self.clusters()
        self.constant_everywhere(report)  # by hand: one class that is not S
        self.assertEqual(self.added(report), "")

    def test_several_channels_name_the_one_drawn(self):
        where = " In channel R,"
        self.assertEqual(
            self.added(self.mixed()), f"{where} {BOTH.format('8 features')} {NORMAL}"
        )
        report = self.mixed()
        self.count_everywhere(report, 7)
        self.assertEqual(self.added(report), f"{where} {BOTH.format('7 features')}")
        report = self.mixed()
        self.count_one_less_somewhere(report)
        self.assertEqual(self.added(report), f"{where} {LEFT}")
        report = self.mixed()
        self.constant_everywhere(report)
        self.assertEqual(self.added(report), "")


class AverageLegendTests(Base):
    def test_not_computed_is_under_the_numbers_of_the_axis(self):
        frame = synthetic_frame(20, 3, 936)
        for grid in ((13, 32), (20, 20), (32, 4)):
            with self.subTest(grid):
                report = analyze(fit(Drawn(THREE_CELLS, grid), frame), frame)
                for name in ("mean", "std"):
                    changed = report.average[name].copy()
                    changed[0, 0] = np.nan  # written by hand: a value that was not computed
                    report.average[name] = changed
                panels = report.plot_average()
                figure = panels[0].figure
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()
                for panel in panels:
                    legend = panel.get_legend().get_window_extent(renderer)
                    numbers = [
                        label.get_window_extent(renderer)
                        for label in panel.get_xticklabels() if label.get_text()
                    ]
                    self.assertTrue(numbers)
                    self.assertFalse(any(legend.overlaps(box) for box in numbers))
                    self.assertLess(legend.y1, min(box.y0 for box in numbers))
                    self.assertGreaterEqual(legend.y0, 0.0)  # inside the figure


# ----------------------------------------------------------------- images that are not square


class NonSquareTests(Base):
    WIDE = ((2, 4), (1, 8), (8, 1))
    CLUSTERS = (  # settings, image sizes
        (dict(n_clusters=8), WIDE),
        (dict(algorithm="kmedoids", n_clusters=8), WIDE),
        (dict(algorithm="gaussianMix", n_clusters=8), WIDE),
        (dict(algorithm="aggloKNN", n_clusters=8, random_seed=None), WIDE),
        (dict(algorithm="factor", n_clusters=6), ((2, 3),)),
        (dict(algorithm="mixMethod", ensamMethod=["kmeans", "gaussianMix"], n_clusters=8),
         ((2, 4),)),
        (dict(algorithm="mixMethod", ensamMethod=["kmeans", "factor"], n_clusters=8),
         ((2, 4),)),
        (dict(n_clusters=7), ((2, 4),)),  # one pixel is free
    )

    def draw(self, report, shape):
        """Every report and every figure that applies, written and drawn."""
        self.assertEqual(tuple(report.contract["canvas"]), shape)
        folder = self.folder("shape")
        folder.mkdir()
        for detail in ("full", "basic"):
            for suffix in (".html", ".md", ".pdf"):
                target = folder / f"{detail}{suffix}"
                self.assertTrue(report.save(target, detail=detail).is_file())
        report.plot()
        report.plot_pixels()
        for reason, figure in (
            (_figures.average_reason, report.plot_average),
            (_figures.similarity_reason, report.plot_similarity),
            (_figures.semivariogram_reason, report.plot_semivariogram),
            (_figures.clusters_reason, report.plot_clusters),
        ):
            if reason(report) is None:
                figure()
        for number in plt.get_fignums():
            plt.figure(number).canvas.draw()
        plt.close("all")

    def test_clusters(self):
        frame = synthetic_frame(60, 10, 931)
        for settings, shapes in self.CLUSTERS:
            for shape in shapes:
                with self.subTest(shape=shape, **settings):
                    model = make(Clusters, image_size=shape, **settings)
                    self.draw(self.report(model, frame), shape)

    def test_clusters_kde(self):
        model = Clusters(problem="unsupervised", algorithm="kde", image_size=(2, 4))
        self.draw(self.report(model, synthetic_frame(60, 8, 932)), (2, 4))

    def test_the_shape_only_folds_the_pixels(self):
        frame = synthetic_frame(60, 10, 931)
        found = []
        for height, width in self.WIDE:
            model = fit(make(Clusters, n_clusters=8, image_size=(height, width)), frame)
            images = model.transform_to_arrays(frame)
            table = analyze(model, frame).pixel_map()
            position = table["row"].to_numpy() * width + table["column"].to_numpy()
            table = table.iloc[np.argsort(position)]
            found.append((
                images.reshape(len(frame), -1),
                table[["entity_id", "n_samples"]].values.tolist(),
            ))
        for flat, pixels in found[1:]:
            np.testing.assert_array_equal(flat, found[0][0])
            self.assertEqual(pixels, found[0][1])

    def test_supertml(self):
        require_arial(self, SuperTML)
        model = make(SuperTML, image_size=(64, 96))  # equal fonts (EF)
        self.draw(self.report(model, synthetic_frame(20, 8, 933)), (64, 96))

    def test_featurewrap(self):
        model = make(FeatureWrap, image_size=(4, 16))  # bins=4
        self.draw(self.report(model, synthetic_frame(20, 8, 933)), (4, 16))


if __name__ == "__main__":
    unittest.main()
