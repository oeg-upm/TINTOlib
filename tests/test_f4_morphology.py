"""``TINTOlib.morphology``: plot, pixels, text, to_dict, audits, semivariogram and notes.

Synthetic data only; REFINED runs without MPI and Matplotlib with Agg.
"""

from __future__ import annotations

import ast
import html
import itertools
import json
import os
import pickle
import re
import sys
import unittest
import warnings
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.preprocessing import normalize  # noqa: E402

from e1_support import arial_available  # noqa: E402
from e4_support import (  # noqa: E402
    ALL_TWELVE, make, np, require_arial, synthetic_frame,
)
from test_f2_morphology import (  # noqa: E402
    Drawn, MorphologyBase, Shifted, analyze, features_of, fit,
)
import TINTOlib.morphology as morphology  # noqa: E402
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
from TINTOlib.morphology import (  # noqa: E402
    MorphologyReport, analyze_morphology, order_audit, seed_audit, semivariogram,
)
from TINTOlib.morphology import (  # noqa: E402
    _batch, _document, _document_text, _plot, _practices, _practices_text, _probe, _reasons,
)
from TINTOlib.refined import REFINED  # noqa: E402
from TINTOlib.supertml import SuperTML  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402

TIME = "estimated_time_above_max_seconds"
AUDIT_COLUMNS = [
    "run", "index", "result", "n_rows", "n_invalid_rows", "n_identical", "mean_abs_difference",
    "max_abs_difference", "features_moved", "reason",
]
GUIDANCE_COLUMNS = [
    "id", "section", "title", "problem", "how_it_happens", "why_it_matters", "what_to_do",
    "why_it_helps", "code", "how_to_check", "check_code", "published", "references", "evidence",
    "limits",
]
PIXEL_COLUMNS = [
    "channel", "row", "column", "height", "width", "holds", "features", "feature_index",
    "n_features", "entity_id", "n_samples", "label", "visible",
]
RELOCATION_LIMITS = (
    "Relocation gave better results in most of our comparisons on development data, but not in "
    "every dataset or architecture. Compare both options with validation data."
)


class ByName(Drawn):
    """The cells follow the names of the columns, not their order."""

    def _transformAlg(self, x, y):
        super()._transformAlg(x[sorted(x.columns)], y)


class Noisy(Drawn):
    """Every new object draws something else."""

    numbers = itertools.count(1)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offset = next(Noisy.numbers)

    def _transformAlg(self, x, y):
        super()._transformAlg(x + self.offset, y)


def kde():
    return Clusters(problem="unsupervised", algorithm="kde", metric="euclidean")


class Base(MorphologyBase):
    def tearDown(self):
        plt.close("all")
        super().tearDown()

    def report(self, model, frame, **kwargs):
        return analyze(fit(model, frame), features_of(frame), **kwargs)


# ----------------------------------------------------------------- A. time


class BatchRateTests(Base):
    def test_a_known_rate_measures_nothing(self):
        frame = synthetic_frame(20, 8, 11)
        model = fit(make(TINTO), frame)
        sizes = []
        original = AbstractImageMethod.transform_to_arrays

        def spy(encoder, X, **kwargs):
            sizes.append(len(X))
            return original(encoder, X, **kwargs)

        results = []
        with patch.object(AbstractImageMethod, "transform_to_arrays", spy):
            for rate in ((0.0, 0.001), None):
                del sizes[:]
                results.append(_batch.run_batch(
                    model, frame, range(20), contract_dependent=False, rate=rate,
                ))
                expected = [1] * 8 + [16]
                if rate is None:  # warm-up, one call and the pilot
                    expected = [1, 1, 16] + expected
                self.assertEqual(sizes, expected, rate)
        for found in results:
            self.assertGreater(found.pop("estimated_seconds"), 0.0)
        self.assertEqual(results[0], results[1])


# ----------------------------------------------------------------- B. plot


class PlotTests(Base):
    def legend(self, panel):
        return [text.get_text() for text in panel.get_legend().get_texts()]

    def test_panels_classes_and_counts(self):
        frame = synthetic_frame(20, 8, 21)
        report = self.report(make(TINTO), frame)
        with patch.object(plt, "show") as show:
            axes = report.plot()
        show.assert_not_called()
        self.assertEqual(sorted(axes), ["domains", "multiplicity", "states"])

        masks = report.supports["masks"]
        both = masks["J"] & masks["V"]
        classes = [both, masks["J"] & ~both, masks["B"], masks["undetermined"]]
        codes = np.asarray(axes["domains"].images[0].get_array())
        for code, mask in enumerate(classes):
            np.testing.assert_array_equal(codes == code, mask, str(code))
        present = [mask for mask in classes if mask.any()]  # empty classes are not listed
        self.assertEqual(len(self.legend(axes["domains"])), len(present))
        for text, mask in zip(self.legend(axes["domains"]), present):
            written = float(re.search(r"\(([\d.]+)%\)", text).group(1))
            self.assertAlmostEqual(written, 100 * mask.sum() / mask.size, delta=0.51)
        for name in ("domains", "multiplicity"):
            ticks = [*axes[name].get_xticks(), *axes[name].get_yticks()]
            self.assertEqual(ticks, [int(tick) for tick in ticks], name)

        np.testing.assert_array_equal(
            np.asarray(axes["multiplicity"].images[0].get_array()),
            report.supports["multiplicity"],
        )
        widths = [int(bar.get_width()) for bar in axes["states"].patches]
        counts = report.features["state"].value_counts()
        labels = [tick.get_text() for tick in axes["states"].get_yticklabels()]
        self.assertEqual(len(labels), 5)
        self.assertEqual(
            widths, [int(counts.get(label.replace(" ", "_"), 0)) for label in labels]
        )
        self.assertEqual(
            axes["domains"].figure.figure._suptitle.get_text(), "TINTO (no blur, relocated)"
        )

    def test_channels(self):
        frame = synthetic_frame(20, 8, 22)
        report = self.report(make(Combination), frame)
        for channel, index, name in ((None, 0, "R"), ("G", 1, "G"), (2, 2, "B")):
            with self.subTest(channel=channel):
                axes = report.plot(channel=channel)
                np.testing.assert_array_equal(
                    np.asarray(axes["multiplicity"].images[0].get_array()),
                    report.supports["multiplicity"][:, :, index],
                )
                self.assertIn(
                    f"channel {name}", axes["domains"].figure.figure._suptitle.get_text()
                )
        for channel in ("X", 3, -1, True):
            with self.subTest(channel=channel):
                with self.assertRaisesRegex(ValueError, "'R', 'G', 'B'"):
                    report.plot(channel=channel)

    def test_images(self):
        frame = synthetic_frame(20, 8, 23)
        for zoom in (1, 2):
            with self.subTest(zoom=zoom):
                model = fit(make(TINTO, zoom=zoom), frame)
                report = analyze(model, frame)
                images = model.transform_to_arrays(frame.iloc[5:9])
                axes = report.plot(images=images)
                self.assertEqual(len(axes["images"]), 4)
                root = axes["domains"].figure.figure
                self.assertIs(axes["images"][0].figure.figure, root)
                self.assertIsNot(axes["images"][0].figure, axes["domains"].figure)
                self.assertTrue(root._suptitle.get_text().startswith("TINTO"))
                for k, panel in enumerate(axes["images"]):
                    drawn = panel.images[0]
                    np.testing.assert_array_equal(np.asarray(drawn.get_array()), images[k])
                    self.assertEqual(drawn.get_clim(), (images.min(), images.max()))
                    self.assertEqual(panel.get_title(), f"synthetic image {k}")
                with self.assertRaisesRegex(ValueError, "image size times zoom"):
                    report.plot(images=images[:, :-1])
        with self.assertRaisesRegex(ValueError, "X_train.iloc"):
            report.plot(images=model.transform_to_arrays(frame.iloc[:9]))
        with self.assertRaisesRegex(ValueError, "transform_to_arrays"):
            report.plot(images=images[0])

    def test_images_of_three_channels(self):
        frame = synthetic_frame(20, 8, 24)
        model = fit(make(Combination), frame)
        images = model.transform_to_arrays(frame.iloc[:2])
        axes = analyze(model, frame).plot(channel="B", images=images)
        np.testing.assert_array_equal(
            np.asarray(axes["images"][1].images[0].get_array()), images[1][..., 2]
        )

    def test_probe_skipped(self):
        frame = synthetic_frame(20, 8, 25)
        report = self.report(make(TINTO), frame, max_seconds=1e-9)
        axes = report.plot()
        for name in ("domains", "multiplicity"):
            text = " ".join(" ".join(item.get_text() for item in axes[name].texts).split())
            self.assertIn("not evaluable", text, name)
            self.assertIn("is above max_seconds", text, name)
            self.assertNotIn(TIME, text, name)
            self.assertEqual(len(axes[name].images), 0, name)
        self.assertEqual(len(axes["states"].patches), 5)

    def test_nothing_changes(self):
        frame = synthetic_frame(20, 8, 26)
        report = self.report(make(TINTO), frame)
        parameters, stored = dict(matplotlib.rcParams), pickle.dumps(report)
        report.plot()
        self.assertEqual(dict(matplotlib.rcParams), parameters)
        self.assertEqual(pickle.dumps(report), stored)


# ----------------------------------------------------------------- C. to_dict


class ToDictTests(Base):
    KEYS = {
        "schema_version", "contract", "features", "assignment", "supports", "probe", "rows",
        "spatial", "numeric", "batch", "summary", "good_practices", "pixels", "average",
        "similarity", "variogram",
    }

    def round_trip(self, report, **kwargs):
        found = report.to_dict(**kwargs)
        loaded = json.loads(json.dumps(found, allow_nan=False))
        self.assertEqual(loaded, found)
        self.assertEqual(set(loaded), self.KEYS)
        self.assertEqual(loaded["schema_version"], 1)
        self.assertEqual(len(loaded["features"]), len(report.features))
        self.assertEqual(
            [item["state"] for item in loaded["features"]], report.features["state"].tolist()
        )
        for key, table in (
            ("spatial", report.spatial), ("summary", report.summary()),
            ("good_practices", report.good_practices()),
        ):
            self.assertEqual(len(loaded[key]), len(table), key)
        self.assertEqual(len(loaded["numeric"]["values"]), len(report.numeric["values"]))
        return loaded

    def test_the_twelve_methods(self):
        frame = synthetic_frame(20, 8, 31)
        for cls in ALL_TWELVE:
            with self.subTest(cls.__name__):
                require_arial(self, cls)
                self.round_trip(self.report(make(cls), frame), include_masks=True)

    def test_probe_skipped_and_masks(self):
        frame = synthetic_frame(20, 8, 32)
        skipped = self.round_trip(
            self.report(make(TINTO), frame, max_seconds=1e-9), include_masks=True
        )
        self.assertIsNone(skipped["supports"]["masks"]["J"])
        self.assertIsNone(skipped["supports"]["multiplicity"])
        report = self.report(make(DistanceMatrix), frame)
        found = self.round_trip(report, include_masks=True)
        masks = found["supports"]["masks"]
        self.assertEqual(masks["J"], report.supports["masks"]["J"].astype(int).tolist())
        self.assertIsNone(masks["B"])
        self.assertNotIn("masks", report.to_dict()["supports"])

    def test_labels(self):
        frame = synthetic_frame(20, 8, 33)
        frame.columns = list(range(8))
        found = self.round_trip(self.report(make(BarGraph), frame))
        self.assertEqual([item["feature"] for item in found["features"]], list(range(8)))
        self.assertEqual(found["contract"]["feature_names"], list(range(8)))

        frame = synthetic_frame(20, 3, 34)
        frame.columns = [pd.Timestamp(2020, 1, day) for day in (1, 2, 3)]
        model = fit(Drawn([[(0, 0)], [(0, 1)], [(1, 0)]], (2, 2)), frame)
        found = self.round_trip(analyze(model, frame))
        self.assertEqual(
            [item["feature"] for item in found["features"]], [str(c) for c in frame.columns]
        )

    def test_no_rows_and_independent(self):
        frame = synthetic_frame(20, 8, 35)
        report = self.report(make(TINTO), frame)
        found = report.to_dict()
        # The smallest and largest native values are part of the report.
        for record in found["numeric"]["values"]:
            del record["min"], record["max"]
        found["summary"] = [
            item for item in found["summary"] if not item["measure"].startswith("native_")
        ]
        text = json.dumps(found, allow_nan=False)
        self.assertEqual([v for v in frame.to_numpy().ravel() if repr(float(v)) in text], [])

        before = pickle.dumps(report)
        found = report.to_dict(include_masks=True)
        found["contract"]["parameters"].clear()
        found["features"][0]["state"] = "changed"
        found["supports"]["masks"]["J"][0][0] = 5
        found["probe"]["inconsistencies"].append("changed")
        self.assertEqual(pickle.dumps(report), before)


# ----------------------------------------------------------------- D. order audit


class OrderAuditTests(Base):
    CELLS = [[(0, 0)], [(0, 1)], [(0, 2)], [(1, 0)], [(1, 1)], [(1, 2)]]

    def test_an_encoder_that_follows_the_order(self):
        frame = synthetic_frame(10, 6, 41)
        table = order_audit(lambda: Drawn(self.CELLS, (2, 3)), frame)
        self.assertEqual(list(table.columns), AUDIT_COLUMNS)
        self.assertEqual(table["run"].tolist(), ["repeat"] + ["permutation"] * 3)
        self.assertEqual(table["result"].iloc[0], "identical")
        self.assertTrue(table["features_moved"].isna().all())

        values = frame.to_numpy()
        generator = np.random.default_rng(0)
        moved = 0
        for k in range(3):
            order = generator.permutation(6)
            difference = np.abs(values[:, order] - values)
            row = table.iloc[k + 1]
            changed = bool(difference.any())
            moved += changed
            self.assertEqual(row["result"], "different" if changed else "identical")
            self.assertEqual((row["n_rows"], row["n_invalid_rows"]), (10, 0))
            self.assertAlmostEqual(row["mean_abs_difference"], difference.mean())
            self.assertAlmostEqual(row["max_abs_difference"], difference.max())
        self.assertGreater(moved, 0)

    def test_an_encoder_that_does_not(self):
        frame = synthetic_frame(10, 6, 42)
        table = order_audit(lambda: ByName(self.CELLS, (2, 3)), frame)
        self.assertEqual(table["result"].tolist(), ["identical"] * 4)
        self.assertEqual(table["n_identical"].tolist(), [10] * 4)

    def test_an_encoder_that_is_not_deterministic(self):
        frame = synthetic_frame(10, 6, 43)
        table = order_audit(lambda: Noisy(self.CELLS, (2, 3)), frame, n_permutations=1)
        self.assertEqual(table["result"].iloc[0], "different")

    def test_columns_of_a_real_method(self):
        frame = synthetic_frame(20, 8, 44)
        table = order_audit(lambda: make(Fotomics), frame, max_rows=10)
        self.assertEqual(list(table.columns), AUDIT_COLUMNS)
        self.assertEqual(len(table), 4)
        self.assertEqual((table["n_rows"] + table["n_invalid_rows"]).tolist(), [10] * 4)
        self.assertTrue(table["features_moved"].dropna().between(0, 8).all())

    def test_moved_features_against_the_coordinates(self):
        frame = synthetic_frame(20, 8, 45)

        def factory():
            return make(DeepInsight, relocate=None)

        def pixels(columns):
            table = fit(factory(), frame[columns]).fitted_state_["coordinates"]
            return dict(zip(columns, zip(table["row"].tolist(), table["column"].tolist())))

        table = order_audit(factory, frame, n_permutations=2, random_state=5)
        names = list(frame.columns)
        reference = pixels(names)
        generator = np.random.default_rng(5)
        for k in range(2):
            other = pixels([names[i] for i in generator.permutation(8)])
            expected = sum(reference[name] != other[name] for name in names)
            self.assertEqual(table["features_moved"].iloc[k + 1], expected, k)

    def test_the_repeat_is_identical_in_the_twelve_methods(self):
        frame = synthetic_frame(20, 8, 46)
        for cls in ALL_TWELVE:
            with self.subTest(cls.__name__), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                require_arial(self, cls)
                extra = {"correlated": False} if cls is BIE else {}
                table = order_audit(lambda: make(cls, **extra), frame, n_permutations=1)
                self.assertEqual(table["result"].iloc[0], "identical", table["reason"].iloc[0])

    def test_layouts_learned_from_the_target_are_not_fitted(self):
        frame = synthetic_frame(20, 8, 47)
        for name, cls, factory in (
            ("BIE", BIE, lambda *_: make(BIE)),
            ("SuperTML-VF", SuperTML, lambda *_: make(SuperTML, feature_importance=True)),
        ):
            for audit in (order_audit, seed_audit):
                with self.subTest(name, audit=audit.__name__):
                    with patch.object(cls, "fit", side_effect=AssertionError("fitted")):
                        table = audit(factory, frame)
                    self.assertEqual(len(table), 1)
                    self.assertIsNone(table["result"].iloc[0])
                    self.assertEqual(table["reason"].iloc[0], "fit_needs_target")

    def test_errors(self):
        frame = synthetic_frame(20, 8, 48)
        same = make(TINTO)
        for name, factory, error, pattern in (
            ("problem", lambda: make(TINTO, problem="classification"), ValueError,
             "unsupervised"),
            ("same object", lambda: same, ValueError, "different object"),
            ("fitted", lambda: fit(make(TINTO), frame), ValueError, "unfitted"),
            ("not an encoder", lambda: object(), TypeError, "TINTOlib encoder"),
            ("not callable", make(TINTO), TypeError, "function"),
        ):
            with self.subTest(name), self.assertRaisesRegex(error, pattern):
                order_audit(factory, frame)
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            order_audit(lambda: make(TINTO), frame.to_numpy())
        with self.assertRaisesRegex(TypeError, "missing values"):
            order_audit(lambda: make(TINTO), frame.mask(frame > 0.5))
        with self.assertRaisesRegex(ValueError, "n_permutations"):
            order_audit(lambda: make(TINTO), frame, n_permutations=0)


# ----------------------------------------------------------------- E. seed audit


class SeedAuditTests(Base):
    def test_clusters_and_tinto(self):
        frame = synthetic_frame(20, 8, 51)
        for cls in (Clusters, TINTO):
            with self.subTest(cls.__name__), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                table = seed_audit(lambda seed: make(cls, random_seed=seed), frame)
                self.assertEqual(list(table.columns), AUDIT_COLUMNS)
                self.assertEqual(table["run"].tolist(), ["repeat", "seed", "seed"])
                self.assertEqual(table["index"].tolist(), [0, 2, 3])
                self.assertEqual(table["result"].iloc[0], "identical")
                self.assertTrue(table["result"].notna().all())

    def test_without_a_seed_or_ignoring_it(self):
        frame = synthetic_frame(20, 8, 52)
        table = seed_audit(lambda seed: make(BarGraph), frame)
        self.assertEqual(table["reason"].tolist(), ["encoder_has_no_random_seed"])
        self.assertIsNone(table["result"].iloc[0])
        with self.assertRaisesRegex(ValueError, "does not use its argument"):
            seed_audit(lambda seed: make(TINTO), frame)
        with self.assertRaisesRegex(ValueError, "two different"):
            seed_audit(lambda seed: make(TINTO, random_seed=seed), frame, seeds=(1,))


# ----------------------------------------------------------------- F. nothing changes


class SideEffectTests(Base):
    def test_nothing_changes_and_nothing_is_written(self):
        frame = synthetic_frame(20, 8, 61)
        before = frame.copy()
        model = fit(make(TINTO), frame)
        state = pickle.dumps(model.__dict__)
        previous = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)
        report = analyze(model, frame)
        report.plot()
        report.plot_pixels()
        report.pixel_map()
        report.to_text()
        report.to_dict(include_masks=True)
        order_audit(lambda: make(TINTO), frame, n_permutations=1)
        seed_audit(lambda seed: make(TINTO, random_seed=seed), frame, seeds=(1, 2))
        semivariogram(model.transform_to_arrays(frame), report.supports["masks"]["S"])
        pd.testing.assert_frame_equal(frame, before)
        self.assertEqual(pickle.dumps(model.__dict__), state)
        self.assertEqual(sorted(self.root.rglob("*")), [])


# ----------------------------------------------------------------- G. semivariogram


class SemivariogramTests(Base):
    IMAGE = np.array([[1.0, 2.0, 4.0], [3.0, 5.0, 9.0]])

    def test_values_worked_out_by_hand(self):
        images = np.stack([self.IMAGE, 2 * self.IMAGE])
        table = semivariogram(images, np.ones((2, 3), dtype=bool), max_lag=4)
        self.assertEqual(
            list(table.columns), ["lag", "pairs", "gamma", "gamma_normalized"]
        )
        self.assertEqual(table["lag"].tolist(), [1, 2, 3, 4])
        self.assertEqual(table["pairs"].tolist(), [7, 6, 2, 0])
        # One image gives 63/14, 112/12 and 65/4; the other, four times as much.
        expected = [2.5 * 63 / 14, 2.5 * 112 / 12, 2.5 * 65 / 4]
        np.testing.assert_allclose(table["gamma"].iloc[:3], expected)
        # The half mean squared difference of all pairs is 8 and 32: 20 on average.
        np.testing.assert_allclose(table["gamma_normalized"].iloc[:3], np.array(expected) / 20)
        self.assertTrue(table.iloc[3][["gamma", "gamma_normalized"]].isna().all())

    def test_sparse_mask_constant_images_and_one_pixel(self):
        mask = np.zeros((2, 3), dtype=bool)
        mask[0, 0] = mask[1, 2] = True
        table = semivariogram(self.IMAGE[None], mask)
        self.assertEqual(table["pairs"].tolist(), [0, 0, 1, 0, 0, 0])
        self.assertEqual(table["gamma"].iloc[2], 32.0)
        self.assertEqual(table["gamma_normalized"].iloc[2], 1.0)

        flat = semivariogram(np.full((3, 2, 3), 0.3), np.ones((2, 3), dtype=bool))
        self.assertEqual(flat["gamma"].iloc[0], 0.0)
        self.assertTrue(flat["gamma_normalized"].isna().all())

        mask[1, 2] = False
        single = semivariogram(self.IMAGE[None], mask)
        self.assertEqual(single["pairs"].tolist(), [0] * 6)
        self.assertTrue(single[["gamma", "gamma_normalized"]].isna().all().all())

    def test_errors(self):
        mask = np.ones((2, 3), dtype=bool)
        for name, arguments, error, pattern in (
            ("channels", (np.zeros((1, 2, 3, 3)), mask), ValueError, "pass one"),
            ("zoom", (np.zeros((1, 4, 6)), mask), ValueError, "zoom"),
            ("dtype", (np.zeros((1, 2, 3)), mask.astype(int)), TypeError, "boolean"),
            ("empty", (np.zeros((0, 2, 3)), mask), ValueError, "empty"),
        ):
            with self.subTest(name), self.assertRaisesRegex(error, pattern):
                semivariogram(*arguments)
        with self.assertRaisesRegex(ValueError, "max_lag"):
            semivariogram(self.IMAGE[None], mask, max_lag=0)


# ----------------------------------------------------------------- H. good practices


class GoodPracticeTests(Base):
    def notes(self, report):
        table = report.good_practices()
        self.assertEqual(list(table.columns), GUIDANCE_COLUMNS)
        found = {row["id"]: row for _, row in table.iterrows()}
        self.assertEqual(len(found), len(table))
        self.assertIn("BP10", found)
        # The relocation limits are the only text about comparisons.
        for identifier, row in found.items():
            for column in (
                "how_it_happens", "why_it_matters", "what_to_do", "why_it_helps", "published",
                "limits",
            ):
                if (identifier, column) != ("BP1", "limits"):
                    self.assertNotIn("comparisons", row[column] or "", identifier)
                    self.assertNotIn("%", row[column] or "", identifier)
            self.assertIn(row["section"], ("problem", "worth_knowing", "always"))
            for column in ("code", "check_code"):
                if row[column] is not None:
                    ast.parse(row[column])
        return found

    def of(self, cls, rows=20, features=8, seed=71, target=False, **kwargs):
        frame = synthetic_frame(rows, features, seed, target=target)
        return self.notes(self.report(make(cls, **kwargs), frame))

    def test_bp1_relocation(self):
        found = self.of(TINTO, features=10, relocate=None, image_size=(3, 3))["BP1"]
        self.assertIn("share their pixel", found["problem"])
        self.assertIn("The synthetic image has 9 pixels and there are 10 features.", found["problem"])
        self.assertIn("at least 10 pixels", found["what_to_do"])
        self.assertIn("`blur=True`", found["what_to_do"])
        self.assertIn("image_size=(4, 4)", found["code"])
        self.assertIn("16 pixels for 10 features; before, (3, 3)", found["code"])
        self.assertIn("do not pass relocate=None", found["code"])
        self.assertNotIn('relocate="lsa"', found["code"])
        self.assertEqual(found["section"], "problem")
        self.assertEqual(found["evidence"], "development experiments")
        self.assertEqual(found["limits"], RELOCATION_LIMITS)
        small = self.of(TINTO, image_size=(2, 2))["BP1"]  # omitted, and too few pixels
        self.assertIn("image_size=(3, 3)", small["code"])
        self.assertNotIn("relocate", small["code"])
        self.assertNotIn("BP1", self.of(TINTO))

    def test_bp1_enough_pixels(self):
        frame = synthetic_frame(20, 8, 81)
        frame["f1"] = frame["f0"]  # two equal columns: the same pixel without relocation
        for cls, settings, present, absent in (
            (TINTO, dict(relocate=None), ('relocate="lsa"',), ("image_size", "submatrix")),
            (TINTO, dict(submatrix=False), ('algorithm="PCA"', "submatrix=True"),
             ("relocate", "image_size")),
            (DeepInsight, dict(relocate=None), ('relocate="lsa"',), ("algorithm_rd",)),
            (DeepInsight, dict(algorithm_rd="KPCA"), ('algorithm_rd="PCA"',), ("relocate=",)),
        ):
            with self.subTest(cls.__name__, **settings):
                found = self.notes(self.report(make(cls, **settings), frame))["BP1"]
                for piece in present:
                    self.assertIn(piece, found["code"])
                for piece in absent:
                    self.assertNotIn(piece, found["code"])

    def test_bp1_bars_and_intervals(self):
        found = self.of(BarGraph, features=2)["BP1"]
        self.assertEqual(found["title"], "Some features do not reach the synthetic image")
        self.assertEqual(
            found["problem"], "2 of 2 features never reach the synthetic image: f0, f1."
        )
        self.assertIn("Leave more space", found["what_to_do"])
        self.assertIn("gap=1,", found["code"])
        self.assertEqual(found["how_to_check"], "After the change, no feature should be lost.")
        self.assertEqual(found["evidence"], "TINTOlib code")
        self.assertEqual(
            found["limits"], "Whether the lost feature matters for the task is a separate question."
        )
        train = synthetic_frame(20, 4, 72)
        train["f1"] = 0.5
        report = analyze(fit(make(FeatureWrap), train), synthetic_frame(20, 4, 73))
        found = self.notes(report)["BP1"]
        self.assertIn("TRAIN data in which it varies", found["what_to_do"])
        self.assertIn('columns = ["f1"]', found["code"])
        self.assertIn("X_train.drop(columns=columns)", found["code"])
        self.assertNotIn("BP1", self.of(FeatureWrap))

    def test_bp2(self):
        found = self.of(TINTO)["BP2"]
        self.assertEqual(found["title"], "The PNG changes the meaning of the gray levels")
        self.assertIn("its own minimum and maximum", found["problem"])
        self.assertIn('png_clip="auto"', found["code"])
        self.assertIn('format="npy"', found["code"])
        train = synthetic_frame(20, 8, 74)
        rows = train.copy()
        rows.iloc[0, 0], rows.iloc[1, 1] = 1.5, -0.5
        report = analyze(fit(make(IGTD), train), rows)
        found = self.notes(report)["BP2"]
        self.assertIn("below the limits of the PNG", found["problem"])
        self.assertIn("wider limits", found["what_to_do"])
        self.assertIn("png_clip=(", found["code"])
        self.assertNotIn("BP2", self.of(BarGraph))
        self.assertNotIn("BP2", self.of(TINTO, format="npy"))

    def test_bp3(self):
        found = self.of(TINTO, blur=True, relocate=None, image_size=(9, 9), distance=1, steps=2)
        self.assertEqual(found["BP3"]["problem"], "Blur is active (submatrix, mean).")
        self.assertIn("for blur in (False, True):", found["BP3"]["code"])
        self.assertNotIn("BP3", self.of(TINTO))

    def test_bp4(self):
        def notes(cells, grid):
            frame = synthetic_frame(20, len(cells), 75)
            return self.notes(analyze(fit(Drawn([[c] for c in cells], grid), frame), frame))

        apart = notes([(0, 0), (0, 2)], (1, 3))["BP4"]  # no edges, although most is covered
        self.assertIn("67% of the synthetic image, in 2 groups", apart["problem"])
        self.assertIn("No two of them are neighbors", apart["problem"])
        self.assertNotIn("BP4", notes([(0, 0), (0, 1)], (1, 3)))
        # Two groups: noted only if they cover less than half of the canvas.
        self.assertNotIn("BP4", notes([(0, 0), (0, 1), (0, 3), (0, 4)], (1, 5)))
        self.assertIn("BP4", notes([(0, 0), (0, 1), (0, 8), (0, 9)], (1, 10)))

    def test_bp5(self):
        found = self.of(TINTO)["BP5"]
        self.assertEqual(found["title"], "Most of the synthetic image is empty")
        self.assertIn("36 pixels for 8 features, which leaves 28 to spare", found["problem"])
        self.assertIn("for size in [(6, 6), (3, 3), (2, 4), (4, 4)]:", found["code"])
        self.assertIn('report.assignment["collision_rate"]', found["code"])
        self.assertIn("relocation may have to move", found["why_it_matters"])
        self.assertIn("`zoom`", found["what_to_do"])
        self.assertNotIn("BP5", self.of(TINTO, image_size=(2, 2)))  # BP1 says it
        # 16 pixels for 10 features: enough for all, and fewer than twice as many.
        other = self.of(DeepInsight, features=10)["BP5"]
        self.assertEqual(other["title"], "Other image sizes are possible")
        clusters = self.of(Clusters, rows=40, n_clusters=9, image_size=(5, 5))["BP5"]
        self.assertIn("n_clusters=9,", clusters["code"])
        self.assertNotIn("collision_rate", clusters["code"])
        self.assertNotIn("zoom", clusters["what_to_do"])

    def test_bp6(self):
        for cls, cause, seeded in (
            (TINTO, "ties and collisions", True),
            (Fotomics, "Fourier transform", True),
            (Clusters, "CLUSTERS can depend on the random seed", True),
            (BarGraph, "can depend on the column order.", False),
        ):
            with self.subTest(cls.__name__):
                found = self.of(cls)["BP6"]
                self.assertIn(cause, found["problem"])
                self.assertEqual("seed_audit" in found["what_to_do"], seeded)
                self.assertEqual("seed_audit(" in found["code"], seeded)
                self.assertIn("order_audit(", found["code"])
                self.assertIn('saveHyperparameters("encoder.pkl")', found["code"])
        correlated = self.of(BIE, target=True, problem="classification")["BP6"]
        self.assertNotIn("_audit", correlated["what_to_do"] + correlated["code"])
        frame = synthetic_frame(20, 3, 76)
        own = self.notes(
            analyze(fit(Drawn([[(0, 0)], [(0, 1)], [(1, 0)]], (2, 2)), frame), frame)
        )
        self.assertNotIn("BP6", own)
        self.assertNotIn("BP8", own)
        self.assertIn("follow from its code", own["BP10"]["limits"])

    def test_bp7(self):
        frame = synthetic_frame(20, 8, 77)
        model = fit(make(TINTO, blur=True, submatrix=False, train_m=True, distance=0.3, steps=2,
                         relocate=None, image_size=(7, 7)), frame)
        report = analyze(model, frame)
        found = self.notes(report)["BP7"]
        self.assertEqual(
            found["problem"],
            "The synthetic image of a row changes with the rows transformed with it.",
        )
        self.assertIn("# do not pass train_m", found["code"])
        self.assertNotIn("train_m=", found["code"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            exec(found["code"], {"train": frame.copy()})
        self.assertEqual([str(w.message) for w in caught if "train_m" in str(w.message)], [])
        self.assertEqual(found["evidence"], "TINTOlib code")
        report.batch["result"] = "identical"  # only the configuration says so
        self.assertIn("even if the check saw no", self.notes(report)["BP7"]["problem"])

        own = fit(Drawn([[(0, 0)], [(0, 1)], [(1, 0)]], (2, 2), transformer=Shifted()),
                  frame.iloc[:, :3])
        found = self.notes(analyze(own, frame.iloc[:, :3]))["BP7"]
        self.assertIsNone(found["code"])
        self.assertIn("what it learned in `fit`", found["what_to_do"])
        self.assertEqual(found["evidence"], "how the method works")
        self.assertNotIn("BP7", self.of(TINTO))

    def test_bp8(self):
        found = self.of(Clusters, rows=200)["BP8"]
        self.assertIn("centroid", found["problem"])
        self.assertIn("of the 200 TRAIN samples", found["problem"])
        self.assertEqual(found["section"], "worth_knowing")
        self.assertIn("report.plot_pixels()", found["code"])
        crowded = self.of(Clusters, n_clusters=9, rows=10)["BP8"]
        self.assertEqual(crowded["section"], "problem")
        self.assertIn("one sample or none", crowded["problem"])
        self.assertIn("n_clusters=4,", crowded["code"])
        self.assertIn('algorithm="kmeans"', crowded["code"])
        frame = synthetic_frame(20, 8, 78)
        self.assertNotIn("BP8", self.notes(self.report(kde(), frame)))
        self.assertNotIn("BP8", self.of(TINTO))

    def test_bp9(self):
        found = self.of(DeepInsight, features=10, relocate=None, image_size=(3, 3))["BP9"]
        self.assertIn("features change the same pixel", found["problem"])
        self.assertIn("report.pixel_map()", found["code"])
        self.assertNotIn("BP9", self.of(TINTO))

    def test_bp10_and_everything_skipped(self):
        frame = synthetic_frame(20, 8, 79)
        report = self.report(make(TINTO), frame)
        full = self.notes(report)["BP10"]
        self.assertEqual(full["section"], "always")
        self.assertEqual(
            full["limits"],
            "This report describes the synthetic images; it does not predict performance.",
        )
        self.assertEqual(report.not_checked(), [])
        self.assertIn("follow from its code", self.of(BarGraph)["BP10"]["limits"])
        left = self.report(make(TINTO), frame, max_seconds=1e-9).not_checked()
        self.assertEqual(
            [item["what"] for item in left],
            ["the probe of the features", "the TRAIN rows", "the batch check"],
        )
        for item in left:
            self.assertIn("is above max_seconds", item["why"])
            self.assertIn("max_seconds=None", item["how"])

    def test_text_without_problems_and_with_everything_skipped(self):
        frame = synthetic_frame(20, 8, 86)
        clean = self.check_text(self.report(make(TINTO, format="npy"), frame))
        self.assertIn("No problem was found in what was checked.", clean)
        self.assertIn("Nothing: every stage was completed.", clean)
        report = self.report(make(TINTO), frame, max_seconds=1e-9)
        for width in (88, 60):
            text = " ".join(self.check_text(report, width=width).split())
            self.assertIn("The features were not probed.", text)
            self.assertIn("is above max_seconds", text)
            self.assertNotIn("Moran's I =", text)
        with self.assertRaisesRegex(ValueError, "width"):
            report.to_text(width=10)

    def test_the_proposed_code_runs(self):
        """The code of BP1, BP2, BP5, BP7, BP8 and BP10, as a user would copy it."""
        plain = synthetic_frame(20, 8, 82)
        constant = synthetic_frame(20, 4, 72)
        constant["f1"] = 0.5
        varying = synthetic_frame(20, 4, 73)  # f1 moves here, so it is not "constant in the rows"
        for name, identifier, model, train in (
            ("small canvas", "BP1", make(TINTO, image_size=(2, 2)), plain),
            ("not requested", "BP1", make(DeepInsight, relocate=None, image_size=(3, 3)),
             synthetic_frame(20, 10, 83)),
            ("bars", "BP1", make(BarGraph), synthetic_frame(20, 2, 84)),
            ("constant", "BP1", make(FeatureWrap), constant),
            ("per image", "BP2", make(TINTO), plain),
            ("empty canvas", "BP5", make(TINTO), plain),
            ("sizes of clusters", "BP5", make(Clusters, n_clusters=9, image_size=(5, 5)),
             synthetic_frame(40, 8, 87)),
            ("color map", "BP12", make(TINTO, cmap="viridis"), plain),
            ("batch", "BP7", make(TINTO, blur=True, submatrix=False, train_m=True, distance=0.3,
                                  steps=2, relocate=None, image_size=(7, 7)), plain),
            ("clusters", "BP8", make(Clusters, n_clusters=9), synthetic_frame(10, 8, 85)),
            ("always", "BP10", make(TINTO), plain),
        ):
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rows = varying if name == "constant" else features_of(train)
                report = analyze(fit(model, train), rows)
                note = self.notes(report)[identifier]
                space = {
                    "encoder": model, "train": train.copy(), "validation": train.iloc[:5].copy(),
                    "X_train": rows.copy(), "report": report,
                    "analyze_morphology": analyze_morphology,
                }
                previous = os.getcwd()
                os.chdir(self.root)
                try:
                    exec(note["code"], space)
                    if note["check_code"] is not None:
                        exec(note["check_code"], space)
                finally:
                    os.chdir(previous)
                if identifier == "BP1" and space["report"].assignment["collision_rate"] is not None:
                    self.assertEqual(space["report"].assignment["collision_rate"], 0.0)
                if identifier == "BP1":
                    self.assertNotIn("confirmed_lost", space["report"].features["state"].tolist())

    def test_the_twelve_methods_and_the_text(self):
        frame = synthetic_frame(20, 8, 80)
        for cls in ALL_TWELVE:
            with self.subTest(cls.__name__):
                require_arial(self, cls)
                report = self.report(make(cls), frame)
                self.notes(report)
                self.check_text(report)

    def check_text(self, report, width=88):
        text = report.to_text(width=width)
        text.encode("ascii")
        for heading in (
            "MORPHOLOGY REPORT", "1. WHAT YOUR SYNTHETIC IMAGES LOOK LIKE",
            "2. PROBLEMS AND HOW TO FIX THEM", "3. WORTH KNOWING", "BEFORE YOU TRAIN",
            "NOT CHECKED", "LEARN MORE", "REFERENCES",
        ):
            self.assertIn(heading, text)
        for code in _reasons.REASONS:
            if "_" in code:
                self.assertNotIn(code, text)
        for code in ("confirmed_lost", "constant_in_train", "lower_bound", "upper_bound"):
            self.assertNotIn(code, text)
        for line in text.splitlines():
            if not line.startswith(" " * 8):  # code is neither wrapped nor cut
                self.assertLessEqual(len(line), width, line)
        # No figure of results besides the authorized sentence, complete.
        joined = " ".join(text.split())
        rest = joined.replace(" ".join(RELOCATION_LIMITS.split()), "")
        self.assertNotIn("97 of " + "132", joined)
        self.assertNotIn("comparisons", rest)
        for note in report.good_practices().itertuples(index=False):
            if note.section == "always":  # printed by its title
                self.assertIn(note.title.upper(), joined)
            else:
                self.assertIn(f"({note.id})", joined)
            if note.id == "BP1" and note.limits == RELOCATION_LIMITS:
                self.assertIn(" ".join(RELOCATION_LIMITS.split()), joined)
        return text


# ----------------------------------------------------------------- I. public names


class PublicNameTests(unittest.TestCase):
    def test_the_five_names(self):
        self.assertEqual(
            sorted(morphology.__all__),
            sorted([
                "MorphologyReport", "analyze_morphology", "order_audit", "seed_audit",
                "semivariogram",
            ]),
        )
        self.assertIs(morphology.analyze_morphology, analyze_morphology)
        self.assertIs(morphology.MorphologyReport, MorphologyReport)
        for name in morphology.__all__:
            self.assertTrue(callable(getattr(morphology, name)), name)


# ----------------------------------------------------------------- J. pixels


def places(table):
    """``{(row, column): feature_index}`` of a pixel table of one channel."""
    return {(item.row, item.column): item.feature_index for item in table.itertuples()}


def by_cell(rows, columns):
    found = {}
    for index, cell in enumerate(zip(rows, columns)):
        found.setdefault((int(cell[0]), int(cell[1])), []).append(index)
    return {cell: tuple(features) for cell, features in found.items()}


class PixelTests(Base):
    def check_regions(self, model, table, channels):
        regions = model.get_feature_regions()
        for channel in channels:
            expected = {}
            of_channel = regions if len(channels) == 1 else regions[
                regions["channel_name"] == channel
            ]
            for item in of_channel.itertuples(index=False):
                height = item.logical_row_end - item.logical_row_start
                width = item.logical_col_end - item.logical_col_start
                if height > 0 and width > 0:
                    key = (item.logical_row_start, item.logical_col_start, height, width)
                    expected.setdefault(key, []).append(item.feature_index)
            found = {
                (item.row, item.column, item.height, item.width): item.feature_index
                for item in table[table["channel"] == channel].itertuples()
            }
            self.assertEqual(found, {k: tuple(sorted(v)) for k, v in expected.items()}, channel)

    def check_pairs(self, table, names):
        d = len(names)
        self.assertEqual(len(table), d * d)
        for item in table.itertuples():
            i, j = item.row, item.column
            if i == j:
                expected = ("feature", (names[i],), names[i])
            else:
                expected = ("pair of features", (names[i], names[j]), f"{names[i]} - {names[j]}")
            self.assertEqual((item.holds, item.features, item.label), expected)

    def test_the_twelve_methods(self):
        frame = synthetic_frame(20, 8, 91)
        names = list(frame.columns)
        for cls in ALL_TWELVE:
            with self.subTest(cls.__name__):
                require_arial(self, cls)
                model = fit(make(cls), frame)
                table = analyze(model, frame).pixel_map()
                self.assertEqual(list(table.columns), PIXEL_COLUMNS)
                if cls in (TINTO, IGTD, REFINED, DeepInsight, Fotomics):
                    coordinates = model.coordinates_
                    self.assertEqual(
                        places(table), by_cell(coordinates["row"], coordinates["column"])
                    )
                    self.assertEqual(set(table["holds"]), {"feature"})
                    self.assertTrue(table["visible"].isna().all())
                elif cls is Clusters:
                    entity = model.get_entity_coordinates()
                    self.assertEqual(
                        sorted(zip(table["row"], table["column"], table["entity_id"])),
                        sorted(zip(entity["row"], entity["column"], entity["entity_id"])),
                    )
                    self.assertEqual(set(table["holds"]), {"cluster"})
                    self.assertEqual(table["n_features"].tolist(), [0] * len(table))
                elif cls in (BarGraph, BIE):
                    self.check_regions(model, table, ["L"])
                elif cls is DistanceMatrix:
                    self.check_pairs(table, names)
                elif cls is Combination:
                    self.check_pairs(table[table["channel"] == "R"], names)
                    self.check_regions(model, table, ["G", "B"])
                elif cls is SuperTML:
                    self.check_regions(model, table, ["L"])
                else:  # FeatureWrap: 4 bits per feature, two features per byte
                    self.assertEqual(
                        places(table), {(0, k): (2 * k, 2 * k + 1) for k in range(4)}
                    )

    def test_zoom_does_not_change_the_table(self):
        frame = synthetic_frame(20, 8, 92)
        for cls in (TINTO, BarGraph, BIE):
            with self.subTest(cls.__name__):
                first = self.report(make(cls, zoom=1), frame).pixel_map()
                second = self.report(make(cls, zoom=2), frame).pixel_map()
                pd.testing.assert_frame_equal(first, second)

    def test_shared_and_overwritten_pixels(self):
        frame = synthetic_frame(20, 8, 93)
        model = fit(make(TINTO, relocate=None, image_size=(2, 2)), frame)
        table = analyze(model, frame).pixel_map()
        coordinates = model.coordinates_
        expected = by_cell(coordinates["row"], coordinates["column"])
        self.assertEqual(places(table), expected)
        shared = 0
        for item in table.itertuples():
            self.assertEqual(item.n_features, len(item.feature_index))
            self.assertEqual(item.label, ", ".join(item.features))
            if item.n_features > 1:
                shared += 1
                self.assertEqual(item.visible, max(item.feature_index))  # the last one written
            else:
                self.assertIs(item.visible, pd.NA)
        self.assertGreater(shared, 0)

    def test_a_feature_in_two_cells(self):
        frame = synthetic_frame(20, 3, 94)
        table = self.report(make(FeatureWrap, bins=5), frame).pixel_map()
        self.assertEqual(places(table), {(0, 0): (0, 1), (0, 1): (1, 2)})

    def test_without_a_known_layout(self):
        frame = synthetic_frame(20, 3, 95)
        own = analyze(fit(Drawn([[(0, 0)], [(0, 1)], [(1, 0)]], (2, 2)), frame), frame)
        cases = [own]
        if cls_available(SuperTML):
            cases.append(self.report(
                make(SuperTML, feature_importance=True, problem="classification"),
                synthetic_frame(20, 3, 96, target=True),
            ))
        for report in cases:
            with self.subTest(report.contract["method"]):
                table = report.pixel_map()
                self.assertEqual(list(table.columns), PIXEL_COLUMNS)
                self.assertEqual(len(table), 0)
                panel = report.plot_pixels()
                text = " ".join(" ".join(item.get_text() for item in panel.texts).split())
                self.assertIn("not evaluable", text)

    def test_channel_argument(self):
        frame = synthetic_frame(20, 8, 97)
        report = self.report(make(Combination), frame)
        every = report.pixel_map()
        for position, name in enumerate(("R", "G", "B")):
            pd.testing.assert_frame_equal(
                report.pixel_map(channel=name), report.pixel_map(channel=position)
            )
            self.assertEqual(
                len(report.pixel_map(channel=name)), int((every["channel"] == name).sum())
            )
        with self.assertRaisesRegex(ValueError, "'R', 'G', 'B'"):
            report.pixel_map(channel="X")

    def test_to_dict_does_not_list_the_pairs(self):
        frame = synthetic_frame(20, 8, 98)
        found = self.report(make(Combination), frame).to_dict()["pixels"]
        self.assertEqual(found[0], {"channel": "R", "holds": "pair of features"})
        self.assertEqual(sum(item["channel"] == "R" for item in found), 1)
        self.assertTrue(all(isinstance(item["features"], list) for item in found[1:]))
        json.dumps(found, allow_nan=False)


def cls_available(cls):
    return cls is not SuperTML or arial_available()


# ----------------------------------------------------------------- K. samples per cluster


class SampleCountTests(Base):
    def counted(self, model, frame, **kwargs):
        fit(model, frame)
        report = analyze(model, frame, **kwargs)
        return report, report.pixel_map()

    def check(self, table, channel, labels):
        of_channel = table[table["channel"] == channel]
        for item in of_channel.itertuples():
            self.assertEqual(item.n_samples, int(np.sum(labels == item.entity_id)))
        self.assertEqual(int(of_channel["n_samples"].sum()), len(labels))

    def test_kmeans_in_its_cells(self):
        frame = synthetic_frame(60, 8, 101)
        model = make(Clusters, n_clusters=9)
        _, table = self.counted(model, frame, max_rows=10)  # all the rows are counted
        counts = np.bincount(model.model.labels_, minlength=9)
        entity = model.get_entity_coordinates()
        expected = {
            (int(r), int(c)): int(counts[e])
            for r, c, e in zip(entity["row"], entity["column"], entity["entity_id"])
        }
        found = {(item.row, item.column): item.n_samples for item in table.itertuples()}
        self.assertEqual(found, expected)
        self.assertEqual(int(table["n_samples"].sum()), 60)

    def test_the_other_algorithms(self):
        frame = synthetic_frame(40, 8, 102)
        for algorithm in ("gaussianMix", "kmedoids", "aggloKNN", "mixMethod"):
            with self.subTest(algorithm):
                extra = {"ensamMethod": ["kmeans", "gaussianMix"]} if algorithm == "mixMethod" else {}
                model = Clusters(
                    problem="unsupervised", algorithm=algorithm, n_clusters=4, **extra
                )
                _, table = self.counted(model, frame, max_rows=10)
                scaled = model.scale.transform(frame.to_numpy())
                if algorithm == "gaussianMix":
                    self.check(table, "L", model.model.predict(scaled))
                elif algorithm == "kmedoids":
                    self.check(
                        table, "L", cdist(scaled, model.model, metric=model.metric).argmin(axis=1)
                    )
                elif algorithm == "aggloKNN":
                    self.check(table, "L", model.model.predict(normalize(scaled, norm="l2")))
                else:
                    for channel, fitted in zip(("R", "G"), model.modelList):
                        self.check(table, channel, fitted.predict(scaled))

    def test_factor_and_kde_assign_no_samples(self):
        frame = synthetic_frame(30, 8, 103)
        for model in (Clusters(problem="unsupervised", algorithm="factor", n_clusters=4), kde()):
            with self.subTest(model.algorithm):
                report, table = self.counted(model, frame)
                self.assertTrue(table["n_samples"].isna().all())
                self.assertNotIn("n_samples", report.contract["unavailable"])


# ----------------------------------------------------------------- L. pixel figure


class PixelFigureTests(Base):
    def texts(self, panel):
        return sorted(item.get_text() for item in panel.texts)

    def whole(self, panel):
        """All the words of the figure of a panel."""
        figure = panel.figure.figure
        found = [figure._suptitle.get_text(), panel.get_title()]
        for axes in figure.axes:
            found += [item.get_text() for item in axes.texts]
            if axes.get_legend() is not None:
                found += [item.get_text() for item in axes.get_legend().get_texts()]
        return " ".join(" ".join(found).split())

    def test_names_in_the_cells(self):
        frame = synthetic_frame(20, 8, 111)
        report = self.report(make(TINTO), frame)
        with patch.object(plt, "show") as show:
            panel = report.plot_pixels()
        show.assert_not_called()
        self.assertEqual(self.texts(panel), sorted(frame.columns))
        words = self.whole(panel)
        self.assertIn("What each pixel holds - TINTO (no blur, relocated)", words)
        self.assertIn("one feature", words)
        self.assertNotIn("several features", words)

    def test_long_names_get_a_key(self):
        frame = synthetic_frame(20, 8, 112)
        frame.columns = [f"a_very_long_measurement_name_{i}" for i in range(8)]
        parameters = dict(matplotlib.rcParams)
        panel = self.report(make(DeepInsight), frame).plot_pixels()
        words = self.whole(panel)
        for number, name in enumerate(frame.columns):
            self.assertIn(f"{number} {name}", words)
        self.assertEqual(sorted(self.texts(panel)), [str(i) for i in range(8)])
        self.assertEqual(dict(matplotlib.rcParams), parameters)

    def test_clusters(self):
        frame = synthetic_frame(40, 8, 113)
        report = self.report(make(Clusters), frame)
        panel = report.plot_pixels()
        expected = sorted(
            f"cluster {item.entity_id}\n{item.n_samples} sample{'' if item.n_samples == 1 else 's'}"
            for item in report.pixel_map().itertuples()
        )
        self.assertEqual(self.texts(panel), expected)
        self.assertIn("n samples", [axes.get_ylabel() for axes in panel.figure.figure.axes]
                      + [axes.get_xlabel() for axes in panel.figure.figure.axes])

    def test_pairs_and_regions(self):
        frame = synthetic_frame(20, 8, 114)
        report = self.report(make(DistanceMatrix), frame)
        panel = report.plot_pixels()
        self.assertEqual(self.texts(panel), [])
        self.assertEqual(
            [tick.get_text() for tick in panel.get_xticklabels()], list(frame.columns)
        )
        self.assertIn("row feature - column feature", panel.figure.figure._suptitle.get_text())
        panel = self.report(make(BarGraph), frame).plot_pixels()
        self.assertEqual(len([p for p in panel.patches if isinstance(p, Rectangle)]), 9)

    def test_more_than_400_places(self):
        frame = synthetic_frame(12, 401, 115)
        report = self.report(make(TINTO, image_size=(21, 21)), frame)
        panel = report.plot_pixels()
        self.assertEqual(self.texts(panel), [])
        self.assertIn("too many to label: use report.pixel_map()", panel.get_title())


# ----------------------------------------------------------------- M. the saved report


LINKS = (
    "https://www.manuelcastillo.eu/blog/", "https://tintolib.readthedocs.io/en/latest/",
    "https://github.com/oeg-upm/TINTOlib", "https://pypi.org/project/TINTOlib/",
)


class Page(HTMLParser):
    """Balance of the tags, and the addresses of images and links."""

    VOID = ("meta", "img", "br", "hr", "link", "input")

    def __init__(self, text):
        super().__init__()
        self.open, self.wrong, self.sources, self.hrefs = [], [], [], []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attributes):
        found = dict(attributes)
        if "src" in found:
            self.sources.append(found["src"])
        if "href" in found:
            self.hrefs.append(found["href"])
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_endtag(self, tag):
        if not self.open or self.open[-1] != tag:
            self.wrong.append(tag)
        else:
            self.open.pop()


def plain_words(value):
    return " ".join(value.replace("`", "").split())


class SaveTests(Base):
    def saved(self, report, stem="report", **kwargs):
        """The three files of a report, checked. ``(html, markdown, pdf)``."""
        target = self.folder("saved")
        target.mkdir()
        paths = [report.save(target / f"{stem}{suffix}", **kwargs)
                 for suffix in (".html", ".md", ".pdf")]
        self.assertEqual([path.suffix for path in paths], [".html", ".md", ".pdf"])
        text = paths[0].read_text(encoding="utf-8")
        page = Page(text)
        self.assertEqual((page.wrong, page.open), ([], []))
        self.assertNotIn("<script", text)
        for source in page.sources:
            self.assertTrue(source.startswith("data:image/png;base64,"), source[:40])
        for address in LINKS:
            self.assertIn(address, page.hrefs)
        written = paths[1].read_text(encoding="utf-8")
        linked = re.findall(r"!\[[^\n]*\]\(([^)\s]+)\)", written)
        for name in linked:
            self.assertTrue((target / name).is_file(), name)
        self.assertEqual(len(page.sources), len(linked))
        self.assertEqual(
            len(re.findall(r"^```", written, flags=re.MULTILINE)) % 2, 0, "open code block"
        )
        for address in LINKS:
            self.assertIn(f"<{address}>", written)
        data = paths[2].read_bytes()
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertGreaterEqual(len(re.findall(rb"/Type /Page\b", data)), 1)
        for address in LINKS:
            self.assertIn(address.encode(), data)
        return text, written, data

    def test_the_three_formats(self):
        frame = synthetic_frame(20, 8, 201)
        wider = synthetic_frame(20, 10, 202)
        for name, model, train, settings in (
            ("tinto", make(TINTO), frame, {}),
            ("collisions", make(DeepInsight, relocate=None, image_size=(3, 3)), wider, {}),
            ("clusters", make(Clusters), frame, {}),
            ("igtd", make(IGTD), frame, {}),
            ("combination", make(Combination), frame, {}),
            ("skipped", make(TINTO), frame, {"max_seconds": 1e-9}),
        ):
            with self.subTest(name):
                report = self.report(model, train, **settings)
                text, written, _ = self.saved(report)
                first = re.search(r"<ol><li>(.{0,40})", text).group(1)
                self.assertTrue(first.startswith("Liu, Gonzalez-Fernandez"), first)
                self.assertIn("\n1. Liu, Gonzalez-Fernandez", written)
                plain = report.to_text()
                self.assertIn("[1] Liu, Gonzalez-Fernandez", plain)
                for address in LINKS:
                    self.assertIn(address, [line.strip() for line in plain.splitlines()])

    def test_a_class_of_the_user(self):
        frame = synthetic_frame(20, 3, 203)
        report = analyze(fit(Drawn([[(0, 0)], [(0, 1)], [(1, 0)]], (2, 2)), frame), frame)
        text, written, _ = self.saved(report)
        self.assertNotIn("About ", text)
        self.assertIn("[1] Liu, Gonzalez-Fernandez", report.to_text())

    def test_the_same_content(self):
        frame = synthetic_frame(20, 10, 204)
        report = self.report(make(DeepInsight, relocate=None, image_size=(3, 3)), frame)
        text, written, _ = self.saved(report)
        shown = plain_words(html.unescape(re.sub(r"<[^>]+>", " ", text.replace("<code>", "")
                                                 .replace("</code>", ""))))
        marked = plain_words(re.sub(r"\\([\\*_<>\[\]#|`])", r"\1", written))
        ascii_text = plain_words(report.to_text())
        table = report.good_practices()
        for row in table.itertuples(index=False):
            for column in (
                "problem", "how_it_happens", "why_it_matters", "what_to_do", "why_it_helps",
                "how_to_check", "published", "limits",
            ):
                value = getattr(row, column)
                if value:
                    for found in (shown, marked, ascii_text):
                        self.assertIn(plain_words(value), found, (row.id, column))

    def test_names_with_any_character(self):
        names = ["a<b>&", "x|y", "cost_$_$", "`tick", "*bold*", "f5", "f6", "f7"]
        frame = synthetic_frame(20, 8, 205)
        frame.columns = names
        model = fit(make(TINTO), frame)
        rows = frame.copy()
        rows[names[:5]] = 0.5
        report = analyze(model, rows)
        text, written, _ = self.saved(report, images=model.transform_to_arrays(rows.iloc[:2]))
        self.assertIn("a&lt;b&gt;&amp;", text)
        self.assertNotIn("a<b>&", text)
        self.assertNotIn("a<b>&", written)
        self.assertIn("5 are constant in the rows", report.to_text())

    def test_images_add_a_figure(self):
        frame = synthetic_frame(20, 8, 206)
        model = fit(make(TINTO), frame)
        report = analyze(model, frame)
        without, _, _ = self.saved(report)
        with_them, _, _ = self.saved(report, images=model.transform_to_arrays(frame.iloc[:3]))
        self.assertEqual(with_them.count("<img"), without.count("<img") + 1)

    def test_extensions_and_errors(self):
        frame = synthetic_frame(20, 8, 207)
        report = self.report(make(TINTO), frame)
        for name in ("a.HTM", "b.Md", "c.PDF"):
            self.assertTrue(report.save(self.root / name).is_file())
        with self.assertRaisesRegex(ValueError, r"\.html.*\.md.*\.pdf"):
            report.save(self.root / "report.txt")
        with self.assertRaises(FileNotFoundError):
            report.save(self.root / "missing" / "report.html")
        with self.assertRaisesRegex(ValueError, "transform_to_arrays"):
            report.save(self.root / "bad.html", images=np.zeros((2, 2)))
        self.assertFalse((self.root / "bad.html").exists())
        self.assertFalse((self.root / "report.txt").exists())

    def test_nothing_else_changes(self):
        frame = synthetic_frame(20, 8, 208)
        report = self.report(make(TINTO), frame)
        target, elsewhere = self.folder("target"), self.folder("elsewhere")
        target.mkdir()
        elsewhere.mkdir()
        (target / "r_files").mkdir()
        (target / "r_files" / "mine.txt").write_text("kept", encoding="utf-8")
        (target / "r.html").write_text("replaced", encoding="utf-8")
        previous = os.getcwd()
        os.chdir(elsewhere)
        self.addCleanup(os.chdir, previous)
        figures, parameters = plt.get_fignums(), dict(matplotlib.rcParams)
        stored = pickle.dumps(report)
        for suffix in (".html", ".md", ".pdf"):
            report.save(target / f"r{suffix}")
        self.assertEqual(plt.get_fignums(), figures)
        self.assertEqual(dict(matplotlib.rcParams), parameters)
        self.assertEqual(pickle.dumps(report), stored)
        self.assertEqual(list(elsewhere.iterdir()), [])
        self.assertEqual(
            sorted(path.name for path in target.iterdir()),
            ["r.html", "r.md", "r.pdf", "r_files"],
        )
        self.assertEqual((target / "r_files" / "mine.txt").read_text(encoding="utf-8"), "kept")


# ----------------------------------------------------------------- N. the new measures


class Bytes(Drawn):
    """Native images of uint8."""

    def _transformAlg(self, x, y):
        for number, values in enumerate(x.to_numpy(dtype=np.float64)):
            image = np.zeros(self.grid, dtype=np.uint8)
            for value, cells in zip(values, self.cells):
                for cell in cells:
                    image[cell] = int(value * 200)
            self._save_image(image, None, number)


class MeasureTests(Base):
    def test_average_and_deviation(self):
        frame = synthetic_frame(20, 8, 211)
        cells = [[(0, k)] for k in range(3)]
        three = synthetic_frame(20, 3, 212)
        three["f2"] = 0.5
        for name, model, train, block in (
            ("tinto", make(TINTO), frame, None),
            ("by blocks", make(TINTO), frame, 1),
            ("channels", make(Combination), frame, None),
            ("uint8", Bytes(cells, (2, 3)), three, 1),
        ):
            with self.subTest(name):
                fit(model, train)
                if block is None:
                    report = analyze(model, train)
                else:
                    with patch.object(_probe, "_BLOCK_BYTES", block):
                        report = analyze(model, train)
                images = model.transform_to_arrays(train).astype(np.float64)
                found = report.average
                np.testing.assert_allclose(found["mean"], images.mean(axis=0), atol=1e-9)
                np.testing.assert_allclose(found["std"], images.std(axis=0), atol=1e-9)
                self.assertEqual((found["images"], found["reason"]), (20, None))
                constant = images.max(axis=0) == images.min(axis=0)
                self.assertTrue(constant.any())
                self.assertEqual(float(np.abs(found["std"][constant]).max()), 0.0)
                self.assertNotIn("mean", report.to_dict()["average"])
                self.assertIn("mean", report.to_dict(include_masks=True)["average"])

    def by_hand(self, model, report, frame):
        """Image and data distance of every pair, from the fitted encoder."""
        coordinates = model.coordinates_
        places = np.stack([coordinates["row"], coordinates["column"]], axis=1).astype(float)
        values = frame.copy()
        if model.transformer != None:  # noqa: E711
            values = model.transformer.transform(values)
        values = np.asarray(values, dtype=np.float64)
        first, second = np.triu_indices(frame.shape[1], 1)
        image = np.sqrt(((places[first] - places[second]) ** 2).sum(axis=1))
        pairs = report.similarity["pairs"]
        np.testing.assert_allclose(pairs["image_distance"], image)
        return pairs, values, first, second, image

    def test_similarity(self):
        frame = synthetic_frame(20, 4, 213)
        model = fit(make(TINTO), frame)
        report = analyze(model, frame)
        pairs, values, first, second, image = self.by_hand(model, report, frame)
        data = np.sqrt(((values[:, first] - values[:, second]) ** 2).sum(axis=0))
        np.testing.assert_allclose(pairs["data_distance"], data)
        self.assertEqual(pairs["feature_a"].tolist(), [frame.columns[i] for i in first])
        expected = spearmanr(image, data).statistic
        if np.isnan(expected):
            self.assertTrue(np.isnan(report.similarity["spearman"]))
        else:
            self.assertAlmostEqual(report.similarity["spearman"], expected)
        self.assertTrue(report.similarity["own_distance"])
        self.assertEqual(int(report.similarity["table"]["pairs"].sum()), 6)

        model = fit(make(IGTD), frame)
        report = analyze(model, frame)
        pairs, values, first, second, _ = self.by_hand(model, report, frame)
        np.testing.assert_allclose(
            pairs["data_distance"], 1 - np.corrcoef(values.T)[first, second]
        )
        self.assertEqual(report.similarity["distance"], "1 - Pearson correlation")

    def test_similarity_limits(self):
        frame = synthetic_frame(20, 8, 214)
        shared = self.report(make(DeepInsight, relocate=None, image_size=(2, 2)), frame)
        self.assertEqual(float(shared.similarity["pairs"]["image_distance"].min()), 0.0)
        self.assertFalse(self.report(make(Fotomics), frame).similarity["own_distance"])
        other = self.report(make(BarGraph), frame)
        self.assertEqual(other.similarity["reason"], "not_placed_by_similarity")
        with self.assertRaisesRegex(ValueError, "does not place the features"):
            other.plot_similarity()
        many = synthetic_frame(20, 65, 215)
        found = self.report(make(TINTO, image_size=(9, 9)), many).similarity
        self.assertIsNone(found["pairs"])
        self.assertEqual(int(found["table"]["pairs"].sum()), 65 * 32)

    def grid(self, report):
        blocks = [
            block for block in _document.build(report)
            if block[0] == "grid" and block[1] == _document_text.SPATIAL_TITLE
        ]
        self.assertEqual(len(blocks), 1)
        return blocks[0]

    def test_spatial_table(self):
        frame = synthetic_frame(20, 8, 216)
        report = self.report(make(TINTO), frame)
        _, _, head, rows, _ = self.grid(report)
        self.assertEqual(head, list(_document_text.SPATIAL_HEAD))
        self.assertEqual([row[0] for row in rows], ["G", "J = S"])
        spatial = report.spatial.set_index("domain")
        for row, domain in zip(rows, ("G", "J")):
            self.assertEqual(row[5], f"{spatial.loc[domain, 'moran_mean']:.2f}")
            self.assertEqual(row[7], f"{spatial.loc[domain, 'geary_mean']:.2f}")
        self.assertNotEqual(rows[0][5:], rows[1][5:])

        apart = synthetic_frame(20, 2, 217)
        report = analyze(fit(Drawn([[(0, 0)], [(0, 2)]], (1, 3)), apart), apart)
        _, _, _, rows, after = self.grid(report)
        self.assertEqual(rows[-1][4:], ["0", "-", "-", "-"])
        self.assertIn(_document_text.SPATIAL_NO_EDGES, after)

        _, _, head, rows, _ = self.grid(self.report(make(Combination), frame))
        self.assertEqual(head[0], "Channel")
        self.assertEqual(sorted({row[0] for row in rows}), ["B", "G", "R"])

    def sizes(self, model, frame):
        report = self.report(model, frame)
        found = report.canvas_sizes()
        self.assertEqual(
            list(found.columns),
            ["canvas", "image_size", "pixels", "items", "spare_pixels", "is_square"],
        )
        return report, found

    def test_canvas_sizes(self):
        frame = synthetic_frame(20, 13, 218)
        _, found = self.sizes(make(TINTO, image_size=(20, 20)), frame)
        self.assertEqual(found["image_size"].tolist(), [(20, 20), (4, 4), (3, 5), (6, 6)])
        self.assertEqual(found["canvas"].tolist(), ["current", "square", "compact", "room"])
        self.assertEqual(found["spare_pixels"].tolist(), [387, 3, 2, 23])
        _, found = self.sizes(make(IGTD), frame)
        self.assertEqual(found["image_size"].tolist(), [(4, 4), (3, 5)])

        report, found = self.sizes(make(Clusters, n_clusters=16), synthetic_frame(40, 8, 219))
        self.assertEqual(found["image_size"].tolist(), [(4, 4)])
        self.assertNotIn("BP5", report.good_practices()["id"].tolist())

        report, found = self.sizes(make(TINTO, image_size=(2, 2)), synthetic_frame(20, 5, 220))
        self.assertEqual(found["spare_pixels"].iloc[0], -1)
        self.assertNotIn("BP5", report.good_practices()["id"].tolist())
        self.assertIn("too small", report.to_text())

        for cls in (BarGraph, DistanceMatrix, Combination, BIE, SuperTML, FeatureWrap):
            with self.subTest(cls.__name__):
                if cls_available(cls):
                    self.assertTrue(self.sizes(make(cls), synthetic_frame(20, 8, 221))[1].empty)

    def test_a_rectangle_in_the_mapping_methods(self):
        frame = synthetic_frame(20, 8, 222)
        for cls in (TINTO, IGTD, REFINED, DeepInsight, Fotomics):
            with self.subTest(cls.__name__), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                report = self.report(make(cls, image_size=(3, 5)), frame)
                self.assertEqual(report.contract["canvas"], (3, 5))
                target = self.folder("rectangle")
                target.mkdir()
                for suffix in (".html", ".md", ".pdf"):
                    self.assertTrue(report.save(target / f"r{suffix}").is_file())

    def test_variogram(self):
        frame = synthetic_frame(20, 8, 223)
        model = fit(make(TINTO), frame)
        report = analyze(model, frame)
        expected = semivariogram(
            model.transform_to_arrays(frame), report.supports["masks"]["J"]
        )
        found = report.variogram["table"]
        pd.testing.assert_frame_equal(found[list(expected.columns)], expected, check_dtype=False)
        self.assertEqual((report.variogram["images"], report.variogram["reason"]), (20, None))
        other = self.report(make(BarGraph), frame)
        self.assertEqual(other.variogram["reason"], "several_pixels_per_feature")
        with self.assertRaisesRegex(ValueError, "several pixels"):
            other.plot_semivariogram()

    def test_the_reference_of_the_semivariogram(self):
        values = [1.0, 2.0, 4.0, 7.0]
        images = np.array(list(itertools.permutations(values))).reshape(-1, 2, 2)
        table = semivariogram(images, np.ones((2, 2), dtype=bool), max_lag=2)
        np.testing.assert_allclose(table["gamma"], np.var(values, ddof=1))

    def test_samples_respect_the_time_limit(self):
        many = synthetic_frame(1500, 4, 224)
        report = self.report(make(Clusters), many, max_seconds=1e-9)
        self.assertTrue(report.pixel_map()["n_samples"].isna().all())
        self.assertIn(
            "the samples of each cluster", [item["what"] for item in report.not_checked()]
        )
        report = self.report(make(Clusters), synthetic_frame(200, 4, 225), max_seconds=1e-9)
        self.assertEqual(int(report.pixel_map()["n_samples"].sum()), 200)


# ----------------------------------------------------------------- O. the new figures


class NewFigureTests(Base):
    def test_the_four_figures(self):
        frame = synthetic_frame(30, 8, 231)
        report = self.report(make(TINTO), frame)
        with patch.object(plt, "show") as show:
            average = report.plot_average()
            similar = report.plot_similarity()
            variogram = report.plot_semivariogram()
        show.assert_not_called()
        self.assertEqual(len(average), 2)
        self.assertIn("distance in the synthetic image", similar.get_xlabel())
        self.assertEqual(variogram.get_title(), "Are nearby pixels alike?")
        with self.assertRaisesRegex(ValueError, "no clusters"):
            report.plot_clusters()

        clusters = self.report(make(Clusters), frame)
        panel = clusters.plot_clusters()
        heights = [bar.get_height() for bar in panel.patches]
        self.assertEqual(heights, sorted(heights, reverse=True))
        self.assertEqual(int(sum(heights)), 30)

    def test_pixel_figures_keep_their_size(self):
        frame = synthetic_frame(20, 8, 232)
        for cls in (SuperTML, DistanceMatrix, BarGraph, TINTO):
            with self.subTest(cls.__name__):
                require_arial(self, cls)
                panel = self.report(make(cls), frame).plot_pixels()
                width, height = panel.figure.figure.get_size_inches()
                self.assertLessEqual(width, 11.001)
                self.assertLessEqual(height, 9.001)


# ----------------------------------------------------------------- P. new notes and words


def without_code(text):
    """The words of the text: no code, addresses nor references."""
    text = text.split("\nREFERENCES")[0]
    kept = [line for line in text.splitlines() if not line.startswith(" " * 8)]
    joined_lines = " ".join(" ".join(kept).split())
    return re.sub(r"`[^`]*`|https?://\S+", "", joined_lines)


class NoteTests(Base):
    def test_augmentation_and_references_in_the_twelve_methods(self):
        frame = synthetic_frame(20, 8, 241)
        for cls in ALL_TWELVE:
            with self.subTest(cls.__name__), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                require_arial(self, cls)
                report = self.report(make(cls), frame)
                table = report.good_practices()
                self.assertIn("BP11", table["id"].tolist())
                ast.parse(table.set_index("id").loc["BP11", "code"])
                for note in _practices.notes(report, report._method):
                    for key in note["keys"]:
                        self.assertIn(key, _practices_text.REFERENCES)
                    self.assertEqual(bool(note["published"]), bool(note["references"]))
                words = without_code(report.to_text())
                for found in re.finditer(r"\bimages?\b", words, flags=re.IGNORECASE):
                    size = re.match(r" sizes?\b", words[found.end():], flags=re.IGNORECASE)
                    if size and found.group().lower() == "image":
                        continue  # "image size" and "image sizes"
                    before = words[: found.start()].rstrip().lower()
                    self.assertTrue(before.endswith("synthetic"), words[found.start() - 60:][:90])
                self.assertIsNone(re.search(r"\btables?\b", words, flags=re.IGNORECASE))
                self.assertEqual("BP12" in table["id"].tolist(), cls is REFINED)

    def test_color_map(self):
        frame = synthetic_frame(20, 8, 242)
        found = self.report(make(TINTO, cmap="viridis"), frame).good_practices()
        found = found.set_index("id")
        self.assertIn("viridis", found.loc["BP12", "problem"])
        self.assertIn('cmap="gray"', found.loc["BP12", "code"])
        self.assertEqual(found.loc["BP2", "title"], "The PNG changes the meaning of the colors")
        self.assertEqual(found.loc["BP12", "section"], "worth_knowing")
        plain = self.report(make(TINTO), frame).good_practices()["id"].tolist()
        self.assertNotIn("BP12", plain)

    def test_no_new_notes_in_a_class_of_the_user(self):
        frame = synthetic_frame(20, 3, 243)
        report = analyze(fit(Drawn([[(0, 0)], [(0, 1)], [(1, 0)]], (2, 2)), frame), frame)
        ids = report.good_practices()["id"].tolist()
        self.assertNotIn("BP11", ids)
        self.assertNotIn("BP5", ids)


# ----------------------------------------------------------------- Q. the finish of the report


def png_inches(data):
    """``(width, height)`` of a figure of the report, from the header of its PNG."""
    return tuple(int.from_bytes(data[i:i + 4], "big") / 150 for i in (16, 20))


class FinishTests(Base):
    def figures(self, report):
        return {
            name: data
            for block in _document.build(report, figures=True) if block[0] == "figure"
            for name, data in block[1]
        }

    def test_sizes_of_the_saved_figures(self):
        frame = synthetic_frame(20, 8, 251)
        for cls in (TINTO, DeepInsight, DistanceMatrix, Combination, Clusters):
            with self.subTest(cls.__name__):
                extra = {"image_size": (20, 20)} if cls in (TINTO, DeepInsight) else {}
                found = self.figures(self.report(make(cls, **extra), frame))
                for name in ("pixels", "overview"):
                    width, height = png_inches(found[name])
                    self.assertLessEqual(width, 7.21, name)
                    self.assertLessEqual(height, 6.21, name)

    def test_overview_has_two_panels_only_in_the_report(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 252))
        saved = _plot.plot(report, (), new_figure=plt.figure, compact=True)
        self.assertEqual(sorted(saved), ["domains", "multiplicity"])
        figure = saved["domains"].figure.figure
        self.assertEqual(tuple(figure.get_size_inches()), (7.2, 4.4))
        public = report.plot()
        self.assertIn("states", public)
        self.assertEqual(tuple(public["states"].figure.figure.get_size_inches()), (15, 5.2))

    def test_the_sentence_of_the_semivariogram(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 253))
        written = report.save(self.root / "r.html").read_text(encoding="utf-8")
        sentence = written.index(_document_text.SEMIVARIOGRAM_PUB[0])
        self.assertLess(written.index("Are nearby pixels alike?"), sentence)
        self.assertLess(sentence, written.index("What changes each pixel"))
        self.assertNotIn("TabMap", report.to_text())

    def test_canvas_paragraphs(self):
        def words(model, frame):
            return " ".join(self.report(model, frame).to_text().split())

        eight = synthetic_frame(20, 8, 254)
        self.assertIn("it has one row and one column for each feature",
                      words(make(Combination), eight))
        small = words(make(TINTO, image_size=(2, 2)), synthetic_frame(20, 5, 255))
        self.assertIn("the synthetic image needs at least 5 pixels", small)
        self.assertNotIn("explains when each one makes sense", small)
        only = words(make(Clusters, n_clusters=16), synthetic_frame(40, 8, 256))
        self.assertIn("it is already the smallest one that holds the 16 clusters", only)
        self.assertNotIn(_document_text.SIZES_TITLE, only)

    def test_percent_of_almost_everything(self):
        self.assertEqual(_practices.percent(399 / 400), ">99%")
        self.assertEqual(_practices.percent(1), "100%")
        self.assertEqual(_practices.percent(0), "0%")

    def test_bp6_and_agglomerative_clusters(self):
        frame = synthetic_frame(20, 8, 257)
        model = Clusters(problem="unsupervised", algorithm="aggloKNN", n_clusters=4)
        self.assertNotIn("BP6", self.report(model, frame).good_practices()["id"].tolist())
        for model in (make(Clusters), kde()):
            self.assertIn("BP6", self.report(model, frame).good_practices()["id"].tolist())

    def test_the_code_fits_in_the_page(self):
        frame = synthetic_frame(20, 8, 258)
        for cls in ALL_TWELVE:
            with self.subTest(cls.__name__), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                require_arial(self, cls)
                table = self.report(make(cls), frame).good_practices()
                for code in [*table["code"], *table["check_code"]]:
                    for line in (code or "").splitlines():
                        self.assertLessEqual(len(line), 88, line)


if __name__ == "__main__":
    unittest.main()
