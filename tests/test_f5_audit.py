"""``TINTOlib.morphology``: the corrections that followed the audit of the release candidate.

Synthetic data only. Every expected value is worked out here.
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

from e4_support import make, np, synthetic_frame  # noqa: E402
from test_f2_morphology import MorphologyBase, analyze, fit, states  # noqa: E402
from TINTOlib.clusters import Clusters  # noqa: E402
from TINTOlib.distanceMatrix import DistanceMatrix  # noqa: E402
from TINTOlib.featureWrap import FeatureWrap  # noqa: E402
from TINTOlib.morphology import (  # noqa: E402
    _audits, _batch, _document, _document_text, _numeric, _practices, _practices_text, _probe,
    analyze_morphology, order_audit, seed_audit, semivariogram,
)
from TINTOlib.morphology._spatial import Autocorrelation  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402


class Mixing:
    """``b`` becomes ``b + a (a - 1) (a - 2)``: a probe with a = 0, 1 and 2 never sees it."""

    def fit_transform(self, x, y=None):
        return self.transform(x)

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        values = np.array(x, dtype=np.float64)
        a = values[:, 0]
        values[:, 1] = values[:, 1] + a * (a - 1) * (a - 2)
        return values


class Subclassed(MinMaxScaler):
    """A subclass is not taken to treat each column on its own."""


def notes(report):
    return {note["id"]: note for note in _practices.notes(report, report._method)}


def blocks_of(report, kind, **kwargs):
    return [block for block in _document.build(report, **kwargs) if block[0] == kind]


def spatial_grid(report, **kwargs):
    found = [
        block for block in blocks_of(report, "grid", **kwargs)
        if block[1] == _document_text.SPATIAL_TITLE
    ]
    return found[0]


class Base(MorphologyBase):
    def tearDown(self):
        plt.close("all")
        super().tearDown()

    def report(self, model, frame, **kwargs):
        return analyze(fit(model, frame), frame, **kwargs)


# ----------------------------------------------------------------- 1. the target (A-01)


class TargetTests(Base):
    def tables(self, labels):
        """TRAIN at fit, where ``a`` is constant, and the features given to the report."""
        first, target, last = labels
        train = synthetic_frame(20, 3, 401)
        train.columns = labels
        train[first] = 0.5
        features = synthetic_frame(20, 3, 402).iloc[:, [0, 2]]
        features.columns = [first, last]
        return train, features

    def test_the_code_keeps_the_target(self):
        for labels, position in (
            (["a", "y", "b"], 1), ([10, 20, 30], 1), (["a", "y", "b"], -2),
        ):
            with self.subTest(labels=labels, position=position):
                first, target, last = labels
                train, features = self.tables(labels)
                model = fit(make(FeatureWrap, problem="regression", target=position), train)
                report = analyze(model, features)
                code = notes(report)["BP1"]["code"]
                self.assertIn(f"target = train.columns[{position}]", code)
                self.assertEqual(code.count("encoder.target = train.columns.get_loc(target)"), 1)
                self.assertNotIn(f"target={position},", code)

                space = {"train": train.copy(), "X_train": features.copy(), "encoder": model}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exec(code, space)
                fitted = space["encoder"]
                self.assertEqual(fitted._fit_target_label, target)
                self.assertEqual(list(fitted._train_feature_labels()), [last])
                self.assertEqual(list(space["X_train"].columns), [last])

    def test_the_last_column_needs_no_new_encoder(self):
        train = synthetic_frame(20, 3, 403)[["f0", "f2", "f1"]]
        train["f0"] = 0.5
        features = synthetic_frame(20, 3, 404)[["f0", "f2"]]
        report = analyze(fit(make(FeatureWrap, problem="regression"), train), features)
        code = notes(report)["BP1"]["code"]
        self.assertEqual(code.splitlines()[-1], "encoder.fit(train)")
        self.assertNotIn("get_loc", code)
        self.assertNotIn("FeatureWrap(", code)

    def test_no_code_when_every_feature_would_be_dropped(self):
        train = synthetic_frame(20, 2, 405)
        train["f0"] = train["f1"] = 0.5
        report = analyze(fit(make(FeatureWrap), train), synthetic_frame(20, 2, 406))
        self.assertEqual(states(report), ["confirmed_lost"] * 2)
        self.assertIsNone(notes(report)["BP1"]["code"])


# ----------------------------------------------------------------- 3. columns mixed (A-03)


class MixedColumnsTests(Base):
    def quality(self, report, domain="J"):
        return self.numbers(report, domain)["quality"]

    def test_j_is_not_exact(self):
        frame = pd.DataFrame({"a": [0.0, 0.5, 1.0, 1.5, 2.0], "b": [0.0] * 5})
        self.assertEqual(self.quality(self.report(make(TINTO), frame)), "exact")
        report = self.report(make(TINTO, transformer=Mixing()), frame)
        self.assertEqual(self.quality(report), "lower_bound")
        self.assertEqual(report.contract["footprint_quality"], "lower_bound")

    def test_a_subclass_proves_no_loss(self):
        frame = synthetic_frame(20, 10, 31)
        model = fit(
            make(TINTO, transformer=Subclassed(), relocate=None, image_size=(3, 3)), frame
        )
        table = model.fitted_state_["coordinates"]
        cells = list(zip(table["row"].tolist(), table["column"].tolist()))
        last = {cell: index for index, cell in enumerate(cells)}
        hidden = [index for index, cell in enumerate(cells) if last[cell] != index]
        self.assertTrue(hidden)

        report = analyze(model, frame)
        found = report.features.iloc[hidden]
        self.assertEqual(found["state"].tolist(), ["no_observed_influence"] * len(hidden))
        self.assertEqual(found["evidence"].tolist(), ["probe"] * len(hidden))
        self.assertEqual(found["reason"].tolist(), ["overwritten"] * len(hidden))
        self.assertEqual(self.quality(report), "lower_bound")
        self.assertIn(" (at least these)", spatial_grid(report)[3][1][1])


# ----------------------------------------------------------------- 4 and 5. extreme values


class ExtremeValueTests(Base):
    def moments(self, *images):
        found = Autocorrelation(np.ones((*images[0].shape, 1), dtype=bool))
        found.add(np.stack(images)[..., None])
        return found

    def test_moran_and_geary_do_not_depend_on_the_scale(self):
        # Two neighbors with different values: I = -1 and C = 1, whatever the scale.
        for high in (1e200, 1e-200):
            with self.subTest(high), warnings.catch_warnings():
                warnings.simplefilter("error")
                found = self.moments(np.array([[0.0, high]])).result(0)
                self.assertEqual((found["moran_mean"], found["geary_mean"]), (-1.0, 1.0))
                self.assertEqual(found["undefined_images"], 0)

    def test_a_normal_image_keeps_its_bits(self):
        normal = np.array([[0.1, 0.7], [0.35, 0.9]])
        alone = self.moments(normal)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            both = self.moments(normal, normal * 1e200)
        for name in ("_moran", "_geary"):
            expected = getattr(alone, name)[0][0]
            self.assertEqual(getattr(both, name)[0][0][0], expected, name)

    def test_what_float64_cannot_hold_is_nan(self):
        mask = np.ones((1, 2), dtype=bool)
        for high in (1e200, 1e-200):
            with self.subTest(high), warnings.catch_warnings():
                warnings.simplefilter("error")
                table = semivariogram(np.array([[[0.0, high]]]), mask)
                first = table.iloc[0]
                self.assertTrue(np.isnan(first["gamma"]))
                self.assertTrue(np.isnan(first["gamma_normalized"]))
                moments = _numeric.Moments()
                moments.add(np.array([0.0, high]).reshape(2, 1, 1, 1))
                self.assertTrue(np.isnan(moments.std()).all())
                self.assertFalse(np.isinf(moments.mean).any())

    def test_an_image_that_hardly_varies_adds_nothing(self):
        # The first image is constant up to rounding: only (0, 1) counts in both terms.
        # gamma = 1 / (2 * 1 pair * 2 images), and the variance over 2 images is the same.
        images = np.array([[[1e16, 1e16 + 8]], [[0.0, 1.0]]])
        first = semivariogram(images, np.ones((1, 2), dtype=bool)).iloc[0]
        self.assertEqual(first["gamma"], 0.25)
        self.assertEqual(first["gamma_normalized"], 1.0)


# ----------------------------------------------------------------- 6. Moran and Geary


class SpatialTextTests(Base):
    def test_the_column_of_a_random_placement(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 411))
        _, _, head, rows, _ = spatial_grid(report)
        column = head.index("If random")
        self.assertEqual(head[column - 1], "Moran's I")
        for row in rows:
            pixels = int(row[head.index("Pixels")])
            self.assertEqual(row[column], f"{-1 / (pixels - 1):.2f}")

    def test_the_values_tried(self):
        report = self.report(make(FeatureWrap), synthetic_frame(20, 8, 412))
        described = [row[1] for row in spatial_grid(report)[3]]
        self.assertTrue(any(" (with the values tried)" in what for what in described))

    def test_each_sentence_about_the_dashes(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 413))
        no_edges = _document_text.SPATIAL_NO_EDGES
        not_computed = _document_text.SPATIAL_NOT_COMPUTED
        after = spatial_grid(report)[4]
        self.assertNotIn(no_edges, after)
        self.assertNotIn(not_computed, after)

        first = report.spatial.index[report.spatial["domain"] == "G"][0]
        report.spatial.loc[first, "quality"] = "not_evaluable"
        for reason, here, absent in (
            ("no_edges", no_edges, not_computed),
            ("estimated_time_above_max_seconds", not_computed, no_edges),
        ):
            with self.subTest(reason):
                report.spatial.loc[first, "reason"] = reason
                _, _, head, rows, after = spatial_grid(report)
                self.assertEqual(rows[0][head.index("If random")], "-")
                self.assertIn(here, after)
                self.assertNotIn(absent, after)


# ----------------------------------------------------------------- 7. the other rows


class BatchTests(Base):
    def run_with(self, change):
        """Two rows, images of maximum 1e9 and 1; the pixel that holds 1 moves by ``change``
        when it is drawn with others."""
        frame = synthetic_frame(2, 2, 421)
        images = np.array([[[0.0, 1e9]], [[0.0, 1.0]]])

        def render(encoder, rows):
            positions = [frame.index.get_loc(label) for label in rows.index]
            found = images[positions].copy()
            if len(rows) > 1:
                found[positions.index(1), 0, 1] += change
            return found

        with patch.object(_probe, "_render", render):
            return _batch.run_batch(
                None, frame, range(2), contract_dependent=False, rate=(0.0, 0.001)
            )

    def test_each_image_against_its_own_values(self):
        self.assertEqual(self.run_with(0.5)["result"], "different")
        self.assertEqual(self.run_with(1e-9)["result"], "rounding_differences")
        self.assertEqual(self.run_with(0.0)["result"], "identical")

    def test_the_sentence_says_what_was_tried(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 422))
        for result, big in (("identical", "not seen"), ("rounding_differences", "tiny"),
                            ("different", "yes")):
            with self.subTest(result):
                report.batch.update(result=result, n_rows=8, batch_size=20)
                sentence = _document_text.BATCH_SENTENCES[result].format(k=8, m=20)
                self.assertEqual(_document._batch(report), sentence)
                tiles = blocks_of(report, "tiles")[0][1]
                self.assertIn(
                    (big, "effect of the other rows (8 rows tried)"), [t[:2] for t in tiles]
                )


# ----------------------------------------------------------------- 8. memory of the probe


class ProbeMemoryTests(Base):
    def test_too_many_features_are_not_probed(self):
        frame = synthetic_frame(20, 8, 431)
        model = fit(make(TINTO), frame)
        with patch.object(_probe, "_PROBE_BYTES", 8), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            report = analyze_morphology(model, frame)
        ours = [w for w in caught if "analyze_morphology" in str(w.message)]
        self.assertEqual([w.category for w in ours], [UserWarning])
        self.assertIn("1 GiB", str(ours[0].message))
        self.assertNotIn("max_seconds", str(ours[0].message))
        self.assertEqual(
            (report.probe["status"], report.probe["reason"]),
            ("skipped", "too_many_features_to_probe"),
        )
        self.assertIsNone(report.probe["n_records"])
        self.assertIsNone(report.supports["masks"]["J"])
        self.assertEqual(report.rows["status"], "complete")
        self.assertIn("more than 1 GiB of memory", report.not_checked()[0]["why"])

    def test_the_pilot_fits_in_a_block(self):
        records = list(range(1, 40))
        block = _probe._BLOCK_BYTES
        self.assertEqual(_probe.pilot_of(records, block // 4), [1, 2, 3])
        self.assertEqual(_probe.pilot_of(records, block * 2), [1])
        self.assertEqual(_probe.pilot_of(records, 8), records[:_probe._PILOT])


# ----------------------------------------------------------------- 9. audits (A-09)


class AuditTests(Base):
    def test_the_seeds_are_the_ones_asked_for(self):
        frame = synthetic_frame(20, 8, 441)
        calls = []

        def shifted(seed):
            return make(TINTO, random_seed=seed + 100)

        def first_fails(seed):
            calls.append(seed)
            return make(TINTO, random_seed=99 if len(calls) == 1 else seed)

        for factory in (shifted, first_fails):
            with self.subTest(factory.__name__):
                with self.assertRaisesRegex(ValueError, "does not use its argument"):
                    seed_audit(factory, frame)

    def test_no_permutation_is_the_identity(self):
        frame = synthetic_frame(20, 2, 442)
        orders, original = [], _audits._fitted

        def spy(encoder, X_train, order):
            orders.append(order.tolist())
            return original(encoder, X_train, order)

        with patch.object(_audits, "_fitted", spy), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            order_audit(lambda: make(DistanceMatrix), frame, n_permutations=6)
        self.assertEqual(orders, [[0, 1], [0, 1]] + [[1, 0]] * 6)


# ----------------------------------------------------------------- 10 to 13. texts


class TextTests(Base):
    def test_weaker_statements(self):
        self.assertIn(
            "What does not reach them cannot be recovered by any later layer.",
            _document_text.INTRO,
        )
        self.assertIn("can be background", _document_text.FIGURES["overview"][2])
        self.assertIn(
            "not the quantity that the method optimizes",
            _document_text.FIGURES["similarity_goal"][True],
        )
        self.assertIn("It does not say how much", _practices_text.BP9_HELPS)

    def test_the_example_of_torchvision_says_so(self):
        self.assertEqual(
            _practices_text.BP11_CODE.splitlines()[0],
            "# only an example: torchvision is not installed with TINTOlib",
        )

    def test_every_reference_has_an_address(self):
        for key, (_, full, _) in _practices_text.REFERENCES.items():
            self.assertRegex(full, r"https://\S+$", key)
        self.assertEqual(
            _practices_text.REFERENCES["PERMGRAD"][0], "Escalera-Gonzalez et al., 2026"
        )

    def test_names_with_an_ampersand_in_markdown(self):
        names = ["a&b", "x&amp;y", "f2", "f3", "f4", "f5", "f6", "f7"]
        frame = synthetic_frame(20, 8, 451)
        frame.columns = names
        model = fit(make(TINTO), frame)
        rows = frame.copy()
        rows[names[:2]] = 0.5
        report = analyze(model, rows)
        target = self.folder("markdown")
        target.mkdir()
        written = report.save(target / "r.md", detail="basic").read_text(encoding="utf-8")
        self.assertIn("a&amp;b", written)
        self.assertIn("x&amp;amp;y", written)


# ----------------------------------------------------------------- 14. mixMethod


class MixedVoteTests(Base):
    def mixed(self, **channels):
        model = Clusters(
            problem="unsupervised", algorithm="mixMethod", n_clusters=4,
            ensamMethod=["kmeans", "aggloKNN"],
        )
        report = self.report(model, synthetic_frame(40, 8, 461))
        for channel, sizes in channels.items():
            places = [p for p in report._layout["places"] if p["channel"] == channel]
            self.assertEqual(len(places), len(sizes), channel)
            for place, size in zip(places, sizes):
                place["n_samples"] = size
        return report

    def small_print(self, report):
        tiles = blocks_of(report, "tiles")[0][1]
        return next(tile[1] for tile in tiles if "samples" in tile[1])

    def test_the_channel_of_the_votes_is_left_out(self):
        report = self.mixed(R=[7, 9, 11, 13], G=[0, 0, 20, 20])
        self.assertIn(
            _practices_text.BP8_SIZES.format(low=7, high=13, N=40, median="10"),
            notes(report)["BP8"]["problem"],
        )
        self.assertEqual(
            self.small_print(report), "between 7 and 13 samples each, channel G apart"
        )
        sentence = _document._fewest_samples(report)
        self.assertTrue(sentence.startswith(
            "The clusters with fewest of the 40 TRAIN samples, channel G apart, are cluster "
        ))
        self.assertNotIn("(0)", sentence)
        self.assertNotIn("of channel G (", sentence)
        self.assertIn("The median cluster has 10.", sentence)

    def test_every_channel_of_votes(self):
        report = self.mixed(R=[7, 9, 11, 13], G=[0, 0, 20, 20])
        report.contract["parameters"]["ensamMethod"] = ["aggloKNN", "aggloKNN"]
        note = notes(report)["BP8"]
        self.assertIn(
            _practices_text.BP8_SIZES_KNN.format(low=0, high=20, N=40, median="10"),
            note["problem"],
        )
        self.assertNotIn("k-NN of aggloKNN decides", note["problem"])
        self.assertEqual(
            self.small_print(report), "the k-NN assigns between 0 and 20 samples to each"
        )
        self.assertTrue(_document._fewest_samples(report).startswith(
            "The clusters to which the k-NN assigns fewest of the 40 TRAIN samples are "
        ))


# ----------------------------------------------------------------- 15. the basic report


class BasicReferenceTests(Base):
    def test_no_title_over_the_only_reference(self):
        report = self.report(make(TINTO), synthetic_frame(20, 8, 471))
        basic = _document.build(report, detail="basic")
        self.assertEqual(basic[-2], ("text", *_document_text.CITE))
        self.assertEqual(basic[-1], ("references",))
        self.assertNotIn(("heading", "References"), basic)
        self.assertIn(("heading", "References"), _document.build(report))
        text = report.to_text(detail="basic")
        self.assertNotIn("\nREFERENCES\n", text)
        self.assertIn("[1] Liu, Gonzalez-Fernandez", text)


if __name__ == "__main__":
    unittest.main()
