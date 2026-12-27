"""``TINTOlib.morphology``: what a fitted encoder does with each feature and each cell.

Known results come from small encoders drawn by hand. For the twelve methods the checks are
the contract that the report declares and the consistency of its domains and states.
Synthetic data only; REFINED runs without MPI.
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

import TINTOlib.utils.constants as constants  # noqa: E402
from e4_support import (  # noqa: E402
    Base, make, np, refined_without_mpi, require_arial, synthetic_frame,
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
from TINTOlib.morphology import MorphologyReport, analyze_morphology  # noqa: E402
from TINTOlib.morphology import _probe, _report  # noqa: E402
from TINTOlib.refined import REFINED  # noqa: E402
from TINTOlib.supertml import SuperTML  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

STATES = {
    "constant_in_train", "represented", "confirmed_lost", "not_evaluable",
    "no_observed_influence",
}


# ----------------------------------------------------------------- encoders drawn by hand


class Drawn(AbstractImageMethod):
    """Feature ``j`` writes its value in the cells ``cells[j]`` of a ``grid``."""

    def __init__(self, cells, grid, rule="add", transformer=None):
        super().__init__("unsupervised", False, transformer, "npy")
        self.cells, self.grid, self.rule = cells, grid, rule

    def _supports_npy_export(self):
        return True

    def _supports_dual_export(self):
        return True

    def _fitAlg(self, x, y):
        pass

    def _transformAlg(self, x, y):
        for number, values in enumerate(x.to_numpy(dtype=np.float64)):
            image = np.zeros(self.grid)
            count = np.zeros(self.grid)
            for value, cells in zip(values, self.cells):
                for cell in cells:
                    if self.rule == "max":
                        image[cell] = max(image[cell], value)
                    else:
                        image[cell] += value
                    count[cell] += 1
            if self.rule == "mean":
                image /= np.maximum(count, 1)
            self._save_image(image, None, number)

    def _img_to_file(self, image_matrix, file):
        np.save(file, image_matrix, allow_pickle=False)

    def _img_to_files(self, image_matrix, png_file, npy_file):
        np.save(npy_file, image_matrix, allow_pickle=False)


class NoDualExport(AbstractImageMethod):
    def __init__(self):
        super().__init__("unsupervised", False)

    def _fitAlg(self, x, y):
        pass

    def _transformAlg(self, x, y):
        pass

    def _img_to_file(self, image_matrix, file):
        pass


class Annul:
    """A transformer that sets the third column to zero."""

    def fit_transform(self, x):
        return self.transform(x)

    def transform(self, x):
        values = np.array(x, dtype=np.float64)
        values[:, 2] = 0.0
        return values


class Shifted:
    """A transformer whose result depends on the rows passed together."""

    def fit_transform(self, x):
        return self.transform(x)

    def transform(self, x):
        values = np.array(x, dtype=np.float64)
        return values + values.mean(axis=0)


# ----------------------------------------------------------------- shared helpers


def fit(model, frame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame)
    return model


def analyze(model, frame, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return analyze_morphology(model, frame, **kwargs)


def features_of(frame):
    return frame.drop(columns="label") if "label" in frame else frame


def states(report):
    return report.features["state"].tolist()


class MorphologyBase(Base):
    def setUp(self):
        super().setUp()
        patcher = refined_without_mpi()
        patcher.start()
        self.addCleanup(patcher.stop)

    def mask(self, report, domain):
        found = report.supports["masks"][domain]
        self.assertIsNotNone(found, domain)
        self.assertIs(found.dtype, np.dtype(bool))
        self.assertFalse(found.flags.writeable)
        return found

    def cells(self, report, domain):
        return sorted(tuple(int(v) for v in cell) for cell in np.argwhere(self.mask(report, domain)))

    def numbers(self, report, domain, channel="L"):
        table = report.supports["summary"]
        row = table[(table["domain"] == domain) & (table["channel"] == channel)]
        self.assertEqual(len(row), 1, (domain, channel))
        return row.iloc[0]

    def assert_partition(self, report):
        everything = self.mask(report, "G")
        joined = self.mask(report, "J")
        rest = self.mask(report, "undetermined")
        background = report.supports["masks"]["B"]
        parts = [joined, rest] + ([] if background is None else [background])
        total = sum(part.astype(int) for part in parts)
        np.testing.assert_array_equal(total, everything.astype(int))
        both = self.mask(report, "S")
        self.assertTrue(np.all(both <= joined))
        self.assertTrue(np.all(both <= self.mask(report, "V")))

    def assert_same_result(self, first, second):
        pd.testing.assert_frame_equal(first.features, second.features)
        self.assertEqual(first.assignment, second.assignment)
        pd.testing.assert_frame_equal(first.supports["summary"], second.supports["summary"])
        for domain, expected in first.supports["masks"].items():
            found = second.supports["masks"][domain]
            if expected is None:
                self.assertIsNone(found, domain)
            else:
                np.testing.assert_array_equal(found, expected, domain)
        np.testing.assert_array_equal(
            first.supports["multiplicity"], second.supports["multiplicity"]
        )

    def assert_summary_is_qualified(self, report):
        table = report.summary()
        self.assertEqual(
            list(table.columns), ["measure", "value", "domain", "channel", "quality", "note"]
        )
        self.assertFalse(table["domain"].isna().any())
        self.assertFalse(table["quality"].isna().any())
        missing = table[table["quality"] == "not_evaluable"]
        self.assertTrue(missing["value"].isna().all(), missing)
        self.assertFalse(table[table["quality"] != "not_evaluable"]["value"].isna().any())
        return table


# ----------------------------------------------------------------- A. known results


class KnownResultTests(MorphologyBase):
    def drawn(self, cells, grid, frame, rule="add", **kwargs):
        return analyze(fit(Drawn(cells, grid, rule), frame), frame, **kwargs)

    def test_one_feature_per_cell(self):
        frame = synthetic_frame(12, 4, 11)
        report = self.drawn([[(0, 0)], [(0, 1)], [(0, 2)], [(1, 0)]], (2, 3), frame)
        self.assertIsInstance(report, MorphologyReport)
        used = [(0, 0), (0, 1), (0, 2), (1, 0)]
        self.assertEqual(self.cells(report, "J"), used)
        self.assertEqual(self.cells(report, "V"), used)
        self.assertEqual(self.cells(report, "S"), used)
        self.assertEqual(self.cells(report, "undetermined"), [(1, 1), (1, 2)])
        self.assertIsNone(report.supports["masks"]["B"])
        self.assertEqual(states(report), ["represented"] * 4)
        self.assertEqual(report.features["footprint_size"].tolist(), [1, 1, 1, 1])
        np.testing.assert_array_equal(report.supports["multiplicity"], [[1, 1, 1], [1, 0, 0]])
        joined = self.numbers(report, "J")
        self.assertEqual(
            (joined["cells"], joined["edges"], joined["components"], joined["largest_component"]),
            (4, 3, 1, 4),
        )
        grid = self.numbers(report, "G")
        self.assertEqual((grid["cells"], grid["edges"], grid["components"]), (6, 7, 1))
        self.assertEqual(report.assignment["n_shared_cells"], 0)
        self.assertEqual(report.assignment["max_footprint_multiplicity"], 1)
        self.assertEqual(report.assignment["status"], "not_evaluable")
        self.assertEqual(report.assignment["reason"], "no_one_pixel_per_feature")
        self.assertIsNone(report.assignment["n_units"])
        self.assertTrue(report.features["row"].isna().all())
        self.assertEqual(report.contract["method"], "Drawn")
        self.assertEqual(report.contract["position_kind"], "none")
        self.assertEqual(report.contract["footprint_quality"], "estimated")
        self.assertEqual(report.contract["canvas"], (2, 3))
        self.assertEqual(report.contract["zoom"], 1)

    def test_a_mean_shares_a_cell(self):
        frame = synthetic_frame(12, 3, 12)
        report = self.drawn([[(0, 0)], [(0, 0)], [(0, 1)]], (1, 3), frame, rule="mean")
        self.assertEqual(states(report), ["represented"] * 3)
        np.testing.assert_array_equal(report.supports["multiplicity"], [[2, 1, 0]])
        self.assertEqual(report.assignment["n_shared_cells"], 1)
        self.assertEqual(report.assignment["max_footprint_multiplicity"], 2)
        self.assertEqual(report.features["max_footprint_multiplicity"].tolist(), [2, 2, 1])

    def test_a_maximum_hides_a_feature(self):
        generator = np.random.default_rng(13)
        frame = pd.DataFrame({
            "high": generator.uniform(0.6, 0.9, 12), "low": generator.uniform(0.1, 0.4, 12),
        })
        report = self.drawn([[(0, 0)], [(0, 0)]], (1, 2), frame, rule="max")
        self.assertEqual(states(report), ["represented", "no_observed_influence"])
        self.assertEqual(report.features["reason"].tolist()[1], "unknown")
        self.assertEqual(report.features["footprint_size"].tolist(), [1, 0])
        self.assertTrue(pd.isna(report.features["max_footprint_multiplicity"].iloc[1]))
        self.assertEqual(self.cells(report, "J"), [(0, 0)])

    def test_two_channels(self):
        frame = synthetic_frame(12, 3, 14)
        cells = [[(0, 0, 0)], [(0, 0, 1)], [(1, 1, 0), (1, 1, 1)]]
        report = self.drawn(cells, (2, 2, 2), frame)
        self.assertEqual(report.contract["measured_channels"], 2)
        self.assertEqual(self.mask(report, "J").shape, (2, 2, 2))
        self.assertEqual(self.cells(report, "J"), [(0, 0, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1)])
        self.assertEqual(report.features["footprint_size"].tolist(), [1, 1, 1])
        self.assertEqual(report.assignment["n_shared_cells"], 0)
        for channel in ("0", "1"):
            joined = self.numbers(report, "J", channel)
            self.assertEqual(
                (joined["cells"], joined["edges"], joined["components"]), (2, 0, 2)
            )

    def test_connectivity_of_several_components(self):
        frame = synthetic_frame(12, 3, 15)
        cells = [
            [(0, 0), (0, 1), (1, 0), (1, 1)],
            [(3, 3), (3, 4)],
            [(2, 2), (0, 4)],  # (2, 2) only touches diagonally
        ]
        report = self.drawn(cells, (4, 5), frame)
        self.assertEqual(report.features["footprint_size"].tolist(), [4, 2, 2])
        joined = self.numbers(report, "J")
        self.assertEqual(
            (joined["cells"], joined["edges"], joined["components"], joined["largest_component"]),
            (8, 5, 4, 4),
        )
        self.assertEqual(joined["share"], 0.4)
        grid = self.numbers(report, "G")
        self.assertEqual(
            (grid["cells"], grid["edges"], grid["components"], grid["largest_component"]),
            (20, 31, 1, 20),
        )
        self.assert_summary_is_qualified(report)

    def test_a_contract_contradicted_by_the_probe(self):
        frame = synthetic_frame(12, 3, 16)
        model = fit(Drawn([[(0, 0)], [(0, 1)], [(1, 0)]], (2, 2)), frame)

        class Wrong(_report.Contract):
            def __init__(self, encoder, table):
                super().__init__(encoder, table)
                self.losses = {0: "overwritten"}
                self._background = lambda h, w, c: np.ones((h, w, c), dtype=bool)

        with patch.object(_report, "Contract", Wrong):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                report = analyze_morphology(model, frame)
        self.assertEqual(states(report)[0], "represented")
        kinds = [item["kind"] for item in report.probe["inconsistencies"]]
        self.assertEqual(kinds, ["loss_with_influence", "background_in_support"])
        self.assertEqual(len(report.probe["inconsistencies"][1]["cells"]), 3)
        self.assertEqual(self.cells(report, "B"), [(1, 1)])
        self.assertEqual(
            [(w.category, w.filename) for w in caught if "analyze_morphology" in str(w.message)],
            [(UserWarning, __file__)],
        )
        self.assert_partition(report)


# ----------------------------------------------------------------- B. the twelve methods


def canvas(height, width):
    return {"image_size": (height, width)}


DEFINED = None  # the background is a mask
NO_BACKGROUND = "no_confirmed_background_for_method"
# name, class, arguments, variant, position_kind, footprint_quality, reason B is None, channels
VARIANTS = [
    ("tinto", TINTO, {}, "no_blur_relocated", "pixel", "exact", DEFINED, 1),
    ("tinto_no_relocation", TINTO, dict(canvas(40, 40), relocate=None),
     "no_blur", "pixel", "exact", DEFINED, 1),
    ("tinto_blur_mean", TINTO,
     dict(canvas(9, 9), blur=True, relocate=None, distance=1, steps=2),
     "blur_submatrix_mean", "pixel", "estimated", DEFINED, 1),
    ("tinto_blur_maximum", TINTO,
     dict(canvas(9, 9), blur=True, relocate=None, distance=1, steps=2, option="maximum"),
     "blur_submatrix_maximum", "pixel", "lower_bound", DEFINED, 1),
    ("tinto_blur_full", TINTO,
     dict(canvas(7, 7), blur=True, submatrix=False, distance=0.3, steps=2, relocate=None),
     "blur_full", "pixel", "estimated", "blur_without_confirmed_background", 1),
    ("igtd", IGTD, {}, None, "pixel", "exact", DEFINED, 1),
    ("refined", REFINED, {}, None, "pixel", "exact", DEFINED, 1),
    ("deepinsight", DeepInsight, {}, "avg", "pixel", "exact", DEFINED, 1),
    ("fotomics", Fotomics, {}, "avg", "pixel", "exact", DEFINED, 1),
    ("clusters_kmeans", Clusters, {}, "kmeans", "none", "lower_bound", DEFINED, 1),
    ("clusters_kde", Clusters, None, "kde", "pixel", "lower_bound", DEFINED, 1),
    ("clusters_mix", Clusters,  # the third channel stays empty
     dict(algorithm="mixMethod", ensamMethod=["kmeans", "gaussianMix"]),
     "mixMethod", "none", "lower_bound", DEFINED, 3),
    ("bargraph", BarGraph, {}, None, "region", "value_dependent", "clip_bars_false", 1),
    ("bargraph_clip", BarGraph, dict(clip_bars=True),
     None, "region", "value_dependent", DEFINED, 1),
    ("distance_matrix", DistanceMatrix, {}, None, "none", "estimated", NO_BACKGROUND, 1),
    ("combination", Combination, {}, None, "region", "estimated", NO_BACKGROUND, 3),
    ("bie_correlated", BIE, dict(problem="classification"), "correlated", "region", "value_dependent", NO_BACKGROUND, 1),
    ("bie_original_order", BIE, dict(correlated=False),
     "original_order", "region", "value_dependent", NO_BACKGROUND, 1),
    ("supertml_ef", SuperTML, {}, "EF", "region", "value_dependent", NO_BACKGROUND, 1),
    ("supertml_vf", SuperTML, dict(problem="classification", feature_importance=True),
     "VF", "none", "lower_bound", NO_BACKGROUND, 1),
    ("featurewrap", FeatureWrap, {}, None, "none", "value_dependent", DEFINED, 1),
]


def build(cls, kwargs):
    if kwargs is None:  # kde takes no number of clusters
        return Clusters(problem="unsupervised", algorithm="kde", metric="euclidean")
    return make(cls, **kwargs)


class TwelveMethodTests(MorphologyBase):
    def test_contract_domains_and_states(self):
        self.assertEqual(len({entry[1] for entry in VARIANTS}), 12)
        for name, cls, kwargs, variant, kind, quality, reason, channels in VARIANTS:
            with self.subTest(name):
                require_arial(self, cls)
                supervised = name in ("supertml_vf", "bie_correlated")
                frame = synthetic_frame(20, 8, 21, target=supervised)
                model = fit(build(cls, kwargs), frame)
                report = analyze(model, features_of(frame))
                self.check(report, cls, variant, kind, quality, reason, channels)

    def check(self, report, cls, variant, kind, quality, reason, channels):
        contract = report.contract
        self.assertEqual(
            (contract["method"], contract["variant"], contract["position_kind"],
             contract["footprint_quality"], contract["measured_channels"]),
            (cls.__name__, variant, kind, quality, channels),
        )
        self.assertEqual(contract["unavailable"], [])
        self.assertEqual(contract["n_features"], 8)
        self.assertFalse(contract["batch_dependent"])
        self.assertEqual(report.probe["status"], "complete")
        self.assertEqual(report.probe["inconsistencies"], [])
        self.assertEqual(report.probe["n_invalid_records"], 0)
        self.assertEqual((report.rows["status"], report.rows["n_drawn"]), ("complete", 20))

        found = set(states(report))
        self.assertTrue(found <= STATES, found)
        self.assertFalse(found & {"constant_in_train", "confirmed_lost", "not_evaluable"}, found)
        if quality == "exact":
            self.assertEqual(found, {"represented"})

        self.assert_partition(report)
        background = report.supports["masks"]["B"]
        summary = report.supports["summary"]
        of_b = summary[summary["domain"] == "B"]
        if reason is DEFINED:
            self.assertIsNotNone(background)
            self.assertTrue((of_b["quality"] == "exact").all())
        else:
            self.assertIsNone(background)
            self.assertTrue(of_b["cells"].isna().all())
            self.assertEqual(of_b["reason"].tolist(), [reason] * len(of_b))

        of_j = summary[summary["domain"] == "J"]
        expected = quality
        if quality == "exact" and "no_observed_influence" in found:
            expected = "lower_bound"
        self.assertEqual(of_j["quality"].tolist(), [expected] * channels)
        if channels == 3:
            self.assertEqual(of_j["channel"].tolist(), ["R", "G", "B"])

        placed = kind == "pixel"
        self.assertEqual(bool(report.features["row"].notna().all()), placed)
        self.assertEqual(report.assignment["status"], "evaluated" if placed else "not_evaluable")
        if cls is FeatureWrap:  # 8 features of 4 bins are 4 bytes of an 8x8 grid
            self.assertEqual(int(background.sum()), 60)
        if cls is BarGraph and reason is DEFINED:  # first and last rows
            self.assertEqual(int(background.sum()), 16)
        self.assert_summary_is_qualified(report)
        self.assertIn(repr(contract["method"]), repr(report))
        self.assertNotIn("f0", repr(report))


# ----------------------------------------------------------------- C. collisions


class CollisionTests(MorphologyBase):
    def test_tinto_overwrites_all_but_the_last_of_each_pixel(self):
        frame = synthetic_frame(20, 10, 31)
        model = fit(make(TINTO, relocate=None, **canvas(3, 3)), frame)
        table = model.fitted_state_["coordinates"]
        cells = list(zip(table["row"].tolist(), table["column"].tolist()))
        last = {cell: index for index, cell in enumerate(cells)}
        lost = {index: last[cell] for index, cell in enumerate(cells) if last[cell] != index}
        self.assertTrue(lost)

        report = analyze(model, frame)
        features = report.features
        found = features[features["state"] == "confirmed_lost"]
        self.assertEqual(found["feature_index"].tolist(), sorted(lost))
        self.assertEqual(found["reason"].tolist(), ["overwritten"] * len(lost))
        self.assertEqual(found["evidence"].tolist(), ["contract"] * len(lost))
        self.assertEqual(found["overwritten_by"].tolist(), [lost[i] for i in sorted(lost)])
        self.assertEqual(int((features["state"] == "represented").sum()), len(last))
        self.assertEqual(report.assignment["n_units"], len(last))
        self.assertEqual(report.assignment["collision_rate"], (10 - len(last)) / 10)
        self.assertEqual(report.probe["inconsistencies"], [])

    def test_one_pixel_per_feature(self):
        frame = synthetic_frame(20, 8, 32)
        for cls in (TINTO, IGTD, REFINED):
            with self.subTest(cls.__name__):
                report = analyze(fit(make(cls), frame), frame)
                self.assertEqual(states(report), ["represented"] * 8)
                self.assertEqual(report.assignment["collision_rate"], 0.0)
                self.assertEqual(report.assignment["max_coordinate_multiplicity"], 1)
                self.assertEqual(report.features["footprint_size"].tolist(), [1] * 8)

    def test_deepinsight_averages_a_shared_pixel(self):
        frame = synthetic_frame(20, 12, 33)
        model = fit(make(DeepInsight, relocate=None, **canvas(3, 3)), frame)
        report = analyze(model, frame)
        self.assertNotIn("confirmed_lost", states(report))
        self.assertGreater(report.assignment["collision_rate"], 0.0)
        self.assertGreater(report.assignment["max_coordinate_multiplicity"], 1)
        self.assertGreater(report.assignment["max_footprint_multiplicity"], 1)


# ----------------------------------------------------------------- D. proven losses


class LossTests(MorphologyBase):
    def test_bargraph_without_height(self):
        frame = synthetic_frame(20, 2, 41)
        report = analyze(fit(make(BarGraph), frame), frame)
        self.assertEqual(states(report), ["confirmed_lost"] * 2)
        self.assertEqual(report.features["reason"].tolist(), ["zero_bar_height"] * 2)

    def test_featurewrap_column_constant_at_fit(self):
        train = synthetic_frame(20, 4, 42)
        train["f1"] = 0.5
        model = fit(make(FeatureWrap), train)
        report = analyze(model, synthetic_frame(20, 4, 43))
        self.assertEqual(states(report)[1], "confirmed_lost")
        self.assertEqual(report.features["reason"].tolist()[1], "single_interval_at_fit")
        self.assertEqual(states(report)[0], "represented")


# ----------------------------------------------------------------- E. states


class StateTests(MorphologyBase):
    def test_constant_feature(self):
        frame = synthetic_frame(20, 8, 51)
        frame["f2"] = 0.5
        report = analyze(fit(make(TINTO), frame), frame)
        row = report.features.iloc[2]
        self.assertEqual(
            (row["state"], row["reason"], row["evidence"]),
            ("constant_in_train", "max_equals_min", "data"),
        )
        self.assertTrue(pd.isna(row["footprint_size"]))
        self.assertEqual(report.probe["n_records"], 14)

    def test_constant_and_overwritten_feature(self):
        frame = synthetic_frame(20, 8, 52)
        frame["f1"] = frame["f5"] = 0.5  # identical columns share a pixel
        report = analyze(fit(make(TINTO, relocate=None, **canvas(3, 3)), frame), frame)
        row = report.features.iloc[1]
        self.assertEqual(row["state"], "constant_in_train")
        self.assertEqual(row["reason"], "max_equals_min_and_overwritten")
        self.assertGreaterEqual(row["overwritten_by"], 5)

    def test_mostly_zero_feature_is_represented(self):
        frame = synthetic_frame(30, 8, 53)
        frame["f3"] = 0.0
        frame.loc[7, "f3"] = 0.8
        report = analyze(fit(make(TINTO), frame), frame)
        self.assertEqual(states(report)[3], "represented")

    def test_transformer_that_annuls_a_column(self):
        frame = synthetic_frame(20, 8, 54)
        report = analyze(fit(make(BarGraph, transformer=Annul()), frame), frame)
        row = report.features.iloc[2]
        self.assertEqual(
            (row["state"], row["reason"], row["evidence"]),
            ("no_observed_influence", "transformer_output_unchanged", "probe"),
        )
        self.assertEqual(report.contract["transformer"], "Annul")


# ----------------------------------------------------------------- F. images not drawable


class UndrawableTests(MorphologyBase):
    def test_median_that_cannot_be_drawn(self):
        values = [0.1, 0.3, 0.5, 0.7, 0.9]
        frame = pd.DataFrame({f"f{j}": np.roll(values, j) for j in range(4)})
        report = analyze(fit(make(DistanceMatrix, transformer=None), frame), frame)
        self.assertEqual(report.probe["base"], "nearest_train_row")
        self.assertIn(report.probe["base_row"], (3, 4))
        self.assertEqual(report.probe["status"], "complete")

    def test_invalid_records_and_rows_are_counted(self):
        frame = pd.DataFrame({
            "a": [0.0, 0.1, 0.9, 0.05, 0.6], "b": [0.2, 0.9, 1.0, 0.95, 0.6],
        })
        fitted = fit(make(DistanceMatrix, transformer=None), frame.iloc[:4])
        report = analyze(fitted, frame)
        self.assertEqual(report.probe["base"], "median")
        self.assertEqual(
            (report.probe["n_records"], report.probe["n_invalid_records"]), (4, 1)
        )
        self.assertEqual((report.rows["n_drawn"], report.rows["n_invalid"]), (5, 1))
        summary = report.supports["summary"]
        self.assertEqual(summary[summary["domain"] == "V"]["quality"].tolist(), ["sample"])


# ----------------------------------------------------------------- G. time


class TimeTests(MorphologyBase):
    def test_both_stages_skipped(self):
        frame = synthetic_frame(20, 2, 61)
        model = fit(make(BarGraph), frame)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            report = analyze_morphology(model, frame, max_seconds=1e-9)
        ours = [w for w in caught if "analyze_morphology" in str(w.message)]
        self.assertEqual([w.category for w in ours], [UserWarning, UserWarning])
        self.assertEqual([w.filename for w in ours], [__file__, __file__])
        self.assertIn("probe", str(ours[0].message))
        self.assertIn("TRAIN rows", str(ours[1].message))
        self.assertIn("max_rows", str(ours[1].message))
        for stage in (report.probe, report.rows):
            self.assertEqual(
                (stage["status"], stage["reason"]),
                ("skipped", "estimated_time_above_max_seconds"),
            )
            self.assertGreater(stage["estimated_seconds"], 1e-9)
        self.assertEqual(states(report), ["confirmed_lost"] * 2)
        for domain in ("J", "V", "S", "undetermined"):
            self.assertIsNone(report.supports["masks"][domain], domain)
        self.assertIsNone(report.supports["multiplicity"])
        self.assertIsNone(report.probe["n_invalid_records"])
        self.assertIsNone(report.rows["n_invalid"])
        self.assertTrue(report.features["footprint_size"].isna().all())
        table = self.assert_summary_is_qualified(report)
        represented = table[table["measure"] == "features_represented"].iloc[0]
        self.assertTrue(np.isnan(represented["value"]))

    def test_without_a_probe_features_are_not_evaluable(self):
        frame = synthetic_frame(20, 8, 62)
        report = analyze(fit(make(TINTO), frame), frame, max_seconds=1e-9)
        self.assertEqual(states(report), ["not_evaluable"] * 8)
        self.assertEqual(report.features["reason"].tolist(), ["probe_skipped"] * 8)
        self.assertTrue(report.features["evidence"].isna().all())
        self.assertEqual(self.mask(report, "B").shape, self.mask(report, "G").shape)

    def test_no_limit(self):
        frame = synthetic_frame(20, 8, 63)
        report = analyze(fit(make(TINTO), frame), frame, max_seconds=None)
        self.assertEqual((report.probe["status"], report.rows["status"]), ("complete", "complete"))


# ----------------------------------------------------------------- H. blocks


class BlockTests(MorphologyBase):
    def recorded(self, model, frame):
        """The report and the number of rows of each drawing."""
        sizes = []
        original = AbstractImageMethod.transform_to_arrays

        def spy(encoder, X, **kwargs):
            sizes.append(len(X))
            return original(encoder, X, **kwargs)

        with patch.object(AbstractImageMethod, "transform_to_arrays", spy):
            report = analyze(model, frame)
        return report, sizes

    def test_small_blocks_give_the_same_result(self):
        frame = synthetic_frame(20, 8, 71)
        for cls in (TINTO, BarGraph, Combination):
            with self.subTest(cls.__name__):
                model = fit(make(cls), frame)
                whole = analyze(model, frame)
                with patch.object(_probe, "_BLOCK_BYTES", 1):
                    split = analyze(model, frame)
                self.assertEqual(whole.probe["n_blocks"], 1)
                self.assertEqual(split.probe["n_blocks"], split.probe["n_records"])
                self.assert_same_result(whole, split)

    def test_batch_dependent_blur_is_drawn_in_one_batch(self):
        frame = synthetic_frame(20, 8, 72)
        model = fit(make(TINTO, blur=True, submatrix=False, train_m=True, distance=0.3, steps=2,
                         relocate=None, **canvas(7, 7)), frame)
        with patch.object(_probe, "_BLOCK_BYTES", 1):
            report, sizes = self.recorded(model, frame)
        self.assertTrue(report.contract["batch_dependent"])
        self.assertEqual(report.probe["n_blocks"], 1)
        self.assertIn(1 + report.probe["n_records"], sizes)
        self.assertEqual(sizes.count(20), 1)  # the rows in one call; the batch check has 16

    def test_batch_dependent_transformer_is_drawn_in_one_batch(self):
        frame = synthetic_frame(20, 3, 73)
        model = fit(Drawn([[(0, 0)], [(0, 1)], [(1, 0)]], (2, 2), transformer=Shifted()), frame)
        with patch.object(_probe, "_BLOCK_BYTES", 1):
            report, sizes = self.recorded(model, frame)
        self.assertIs(report.probe["transformer_batch_independent"], False)
        self.assertEqual(report.probe["n_blocks"], 1)
        self.assertEqual(sizes.count(20), 1)  # the rows in one call; the batch check has 16


# ----------------------------------------------------------------- I. zoom and format


class RepresentationTests(MorphologyBase):
    def test_zoom_does_not_change_the_result(self):
        frame = synthetic_frame(20, 8, 81)
        for cls in (TINTO, BarGraph, Combination, FeatureWrap, BIE):
            with self.subTest(cls.__name__):
                one = analyze(fit(make(cls, zoom=1), frame), frame)
                two = analyze(fit(make(cls, zoom=2), frame), frame)
                self.assertEqual((one.contract["zoom"], two.contract["zoom"]), (1, 2))
                self.assertEqual(one.contract["canvas"], two.contract["canvas"])
                self.assert_same_result(one, two)

    def test_format_does_not_change_the_result(self):
        frame = synthetic_frame(20, 8, 82)
        for cls in (TINTO, BarGraph, Clusters):
            with self.subTest(cls.__name__):
                reference = analyze(fit(make(cls, format="png"), frame), frame)
                for fmt in ("npy", "both"):
                    report = analyze(fit(make(cls, format=fmt), frame), frame)
                    self.assertEqual(report.contract["format"], fmt)
                    expected = reference
                    if fmt == "npy":  # no PNG, so nothing about the export
                        columns = ["exported_footprint_size", "coupling_ratio"]
                        self.assertTrue(report.features[columns].isna().all().all())
                        expected, report = copy.copy(reference), copy.copy(report)
                        expected.features = expected.features.drop(columns=columns)
                        report.features = report.features.drop(columns=columns)
                    self.assert_same_result(expected, report)

    def test_clusters_float_images(self):
        frame = synthetic_frame(20, 8, 83)
        reference = analyze(fit(make(Clusters, format="npy"), frame), frame)
        report = analyze(fit(make(Clusters, format="npy", npy_dtype="float64"), frame), frame)
        self.assertEqual(report.contract["native_dtype"], "float64")
        self.assertEqual(reference.contract["native_dtype"], "uint8")
        self.assert_same_result(reference, report)


# ----------------------------------------------------------------- J. rows


class RowTests(MorphologyBase):
    def test_sample_of_rows(self):
        frame = synthetic_frame(20, 8, 91)
        model = fit(make(DistanceMatrix), frame)
        first = analyze(model, frame, max_rows=5, random_state=3)
        second = analyze(model, frame, max_rows=5, random_state=3)
        self.assert_same_result(first, second)
        self.assertEqual(
            (first.rows["n_available"], first.rows["n_drawn"], first.rows["random_state"]),
            (20, 5, 3),
        )
        chosen = np.sort(np.random.default_rng(3).choice(20, size=5, replace=False))
        images = model.transform_to_arrays(frame.iloc[chosen])
        np.testing.assert_array_equal(
            self.mask(first, "V"), images.max(axis=0) != images.min(axis=0)
        )
        summary = first.supports["summary"]
        self.assertEqual(summary[summary["domain"] == "V"]["quality"].tolist(), ["sample"])

    def test_all_rows(self):
        frame = synthetic_frame(20, 8, 92)
        report = analyze(fit(make(DistanceMatrix), frame), frame, max_rows=None)
        self.assertEqual(report.rows["n_drawn"], 20)
        summary = report.supports["summary"]
        self.assertEqual(summary[summary["domain"] == "V"]["quality"].tolist(), ["exact"])

    def test_quality_of_the_effective_support(self):
        frame = synthetic_frame(20, 8, 93)
        model = fit(make(TINTO), frame)
        for max_rows, expected in ((5, ["exact", "sample", "sample"]), (None, ["exact"] * 3)):
            with self.subTest(max_rows=max_rows):
                summary = analyze(model, frame, max_rows=max_rows).supports["summary"]
                found = summary.set_index("domain")["quality"]
                self.assertEqual([found[domain] for domain in ("J", "V", "S")], expected)


# ----------------------------------------------------------------- K. nothing changes


class SideEffectTests(MorphologyBase):
    def test_nothing_changes_nothing_is_written_and_no_rows_are_kept(self):
        frame = synthetic_frame(20, 8, 101)
        before = frame.copy()
        previous = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)
        for cls in (TINTO, DeepInsight, Clusters, BarGraph):
            with self.subTest(cls.__name__):
                model = fit(make(cls), frame)
                state = pickle.dumps(model.__dict__)
                report = analyze(model, frame)
                self.assertEqual(pickle.dumps(model.__dict__), state)
                pd.testing.assert_frame_equal(frame, before)
                self.assertEqual(sorted(self.root.rglob("*")), [])
                # The report keeps the smallest and largest native values, and nothing else.
                others = copy.copy(report)
                others.numeric = dict(report.numeric)
                others.numeric["values"] = report.numeric["values"].drop(columns=["min", "max"])
                stored = pickle.dumps(others)
                kept = [v for v in frame.to_numpy().ravel() if struct.pack("<d", v) in stored]
                self.assertEqual(kept, [])


# ----------------------------------------------------------------- L. relocation and loading


class RelocationAndLoadingTests(MorphologyBase):
    def test_reasons_of_relocation(self):
        frame = synthetic_frame(20, 8, 111)
        cases = [
            (make(TINTO), "omitted", "lsa", "applied"),
            (make(TINTO, relocate=None), None, None, "not_requested"),
            (make(TINTO, **canvas(2, 2)), "omitted", None, "more_features_than_pixels"),
            (make(TINTO, submatrix=False), "omitted", None,
             "configuration_or_data_not_admitted"),
            (make(DeepInsight, relocate="lsa"), "lsa", "lsa", "applied"),
        ]
        for model, requested, applied, reason in cases:
            with self.subTest(reason=reason, method=type(model).__name__):
                report = analyze(fit(model, frame), frame)
                self.assertEqual(
                    report.contract["relocation"],
                    {"requested": requested, "applied": applied, "reason": reason},
                )
        self.assertIsNone(analyze(fit(make(BarGraph), frame), frame).contract["relocation"])

    def saved(self, model):
        path = self.folder("state")
        model.saveHyperparameters(str(path))
        return path

    def test_saved_and_loaded_models(self):
        frame = synthetic_frame(20, 8, 112)
        for cls in (TINTO, BarGraph, FeatureWrap):
            with self.subTest(cls.__name__):
                model = fit(make(cls), frame)
                loaded = make(cls)
                loaded.loadHyperparameters(str(self.saved(model)))
                first, second = analyze(model, frame), analyze(loaded, frame)
                self.assert_same_result(first, second)
                self.assertEqual(second.contract["unavailable"], [])

    def test_missing_metadata_is_declared(self):
        frame = synthetic_frame(20, 8, 113)
        path = self.saved(fit(make(BarGraph, clip_bars=True), frame))
        with open(path, "rb") as handle:
            state = pickle.load(handle)
        del state["_coord_feature_names"], state["_fit_feature_labels"]
        with open(path, "wb") as handle:
            pickle.dump(state, handle)
        loaded = make(BarGraph)
        loaded.loadHyperparameters(str(path))
        report = analyze(loaded, frame)
        self.assertIn("layout", report.contract["unavailable"])
        self.assertIn("feature_names", report.contract["unavailable"])
        self.assertIsNone(report.contract["feature_names"])
        self.assertIsNone(report.supports["masks"]["B"])
        summary = report.supports["summary"]
        self.assertEqual(
            summary[summary["domain"] == "B"]["reason"].tolist(), ["layout_unavailable"]
        )
        self.assertEqual(report.probe["status"], "complete")


# ----------------------------------------------------------------- M. errors


class ErrorTests(MorphologyBase):
    def rejected(self, error, pattern, *args, **kwargs):
        with self.assertRaisesRegex(error, pattern) as caught:
            analyze(*args, **kwargs)
        self.assertIs(type(caught.exception), error)

    def test_encoder_is_checked_first(self):
        frame = synthetic_frame(10, 8, 121)
        self.rejected(TypeError, "encoder", object(), None, max_rows="bad")
        self.rejected(
            RuntimeError, constants.untrained_model_message[:30], make(TINTO), None,
            max_rows="bad",
        )
        model = fit(NoDualExport(), frame)
        self.rejected(NotImplementedError, "NoDualExport", model, None, max_rows="bad")

    def test_arguments_then_table(self):
        frame = synthetic_frame(10, 8, 122)
        model = fit(make(BarGraph), frame)
        for kwargs, error, pattern in (
            (dict(max_rows=1), ValueError, "max_rows"),
            (dict(max_rows=True), TypeError, "max_rows"),
            (dict(max_rows=2.5), TypeError, "max_rows"),
            (dict(random_state=-1), ValueError, "random_state"),
            (dict(random_state=None), TypeError, "random_state"),
            (dict(max_seconds=0), ValueError, "max_seconds"),
            (dict(max_seconds=float("inf")), ValueError, "max_seconds"),
            (dict(max_seconds=True), TypeError, "max_seconds"),
            (dict(max_seconds="1"), TypeError, "max_seconds"),
        ):
            with self.subTest(**kwargs):
                self.rejected(error, pattern, model, None, **kwargs)
        self.rejected(TypeError, "DataFrame", model, frame.to_numpy())
        self.rejected(ValueError, "two rows", model, frame.iloc[:1])

    def test_columns_then_values(self):
        frame = synthetic_frame(10, 8, 123)
        model = fit(make(BarGraph), frame)
        missing = frame.copy()
        missing.iloc[9, 3] = np.nan  # a row that max_rows=2 may not draw
        extra = missing.assign(other=1.0)
        self.rejected(ValueError, "other", model, extra)
        self.rejected(TypeError, "missing values", model, missing, max_rows=2)
        text = frame.assign(f0="a")
        self.rejected(TypeError, "non-numeric", model, text)
        infinite = frame.copy()
        infinite.iloc[9, 2] = np.inf
        self.rejected(ValueError, "infinite", model, infinite, max_rows=2)

    def test_target_not_removed(self):
        frame = synthetic_frame(10, 8, 124, target=True)
        model = fit(make(TINTO, problem="classification"), frame)
        self.rejected(ValueError, "target", model, frame)

    def test_columns_in_another_order_for_correlated_bie(self):
        table = synthetic_frame(20, 8, 125, target=True)  # the order is learned from the target
        model = fit(make(BIE, problem="classification", transformer=None), table)
        frame = features_of(table)
        other = frame[list(reversed(frame.columns))]
        first, second = analyze(model, frame), analyze(model, other)
        self.assertEqual(first.contract["variant"], "correlated")
        self.assert_same_result(first, second)
        self.assertEqual(second.features["feature"].tolist(), list(frame.columns))


if __name__ == "__main__":
    unittest.main()
