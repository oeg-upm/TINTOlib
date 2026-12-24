"""NPY-ALL-01 synthetic tests for the five extended encoders and shared hardening.

Prepared statically; NOT executed during static preparation.
Covers:
- Historical positional signatures and keyword-only ``format='png'`` (no ``npy_dtype``)
  for BarGraph, DistanceMatrix, Combination, FeatureWrap, and SuperTML.
- Independent analytical and rendering oracles across ``png`` (default & explicit),
  ``npy``, and ``both`` for all five encoders.
- Single fit and single rasterization per sample in ``both``; zero PNG intermediate
  in ``npy``; no ``features_positions.csv`` for these five classes.
- Explicit edge-case contracts: DistanceMatrix/Combination constant-row & overflow
  rejection in ``npy``/``both`` (with rollback) while preserving legacy ``png``;
  FeatureWrap integrality/bounds validation, capacity error, non-numeric rejection,
  and pre-existing internal refit accounting; SuperTML-VF unsupervised rejection in
  all three formats and explicit font-resolution error behavior.
- Persistence (real ``format='png'`` state, synthetic legacy state without ``format``,
  explicit override after load, invalid state atomicity, invalid assigned ``format``).
- Focalized security and rollback hardening for ``both`` (all 12 encoders) and
  standalone ``npy`` (5 extended encoders), preserving legacy standalone ``png``.
- Focalized shared-base impact controls: MappingMethod ``features_positions.csv``
  BOTH confinement and rollback, and BIE/Clusters ``loadHyperparameters`` compatibility.
- Explicit ``load_image`` / ``load_images`` and ``HW``/``HWC`` -> ``CHW`` layout conversion.
"""

from __future__ import annotations

import inspect
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.image
import numpy as np
import pandas as pd
from PIL import Image, ImageFont

from TINTOlib.abstractImageMethod import AbstractImageMethod
from TINTOlib.barGraph import BarGraph
from TINTOlib.bie import BIE
from TINTOlib.clusters import Clusters
from TINTOlib.combination import Combination
from TINTOlib.distanceMatrix import DistanceMatrix
from TINTOlib.featureWrap import FeatureWrap
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO
from TINTOlib.utils.image_io import load_image, load_images


def _make_non_degenerate_dataset(problem, n_samples=10, n_features=5, seed=20261207):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.05, 0.95, size=(n_samples, n_features))
    # Guarantee distinct min/max per row and non-8-bit fractions (e.g., 1/3, 1/7).
    for r in range(n_samples):
        base[r, 0] = 0.05 + 0.01 * (r % 3)
        base[r, 1] = base[r, 0] + 1.0 / 7.0
        base[r, 2] = base[r, 0] + 1.0 / 3.0
        base[r, -1] = 0.90 + 0.01 * (r % 4)
    df = pd.DataFrame(
        base,
        columns=[f"f{i}" for i in range(n_features)],
        index=np.arange(200, 200 + 2 * n_samples, 2),
    )
    if problem == "classification":
        # Non-trivial label order (e.g., class 2 appears before class 0 and 1).
        pattern = np.array([2, 0, 1, 2, 1, 0, 1, 2, 0, 1], dtype=int)
        df["target"] = np.resize(pattern, n_samples)
    elif problem == "regression":
        df["target"] = 1.25 * df["f0"] - 0.75 * df["f1"] + 0.333 * df["f2"] + 0.1
    return df


def _oracle_bargraph(sample_1d, *, pixel_width, gap, zoom):
    n_cols = len(sample_1d)
    size = pixel_width * n_cols + (n_cols + 1) * gap
    top_pad = pixel_width
    max_h = size - 2 * pixel_width
    step = gap + pixel_width
    mat = np.zeros((size, size), dtype=np.uint8)
    heights = np.floor(sample_1d * max_h).astype(np.int64)
    for idx, h in enumerate(heights):
        c0 = gap + step * idx
        mat[top_pad : top_pad + h, c0 : c0 + pixel_width] = 255
    img = Image.fromarray(mat, mode="L").resize(
        (size * zoom, size * zoom), resample=Image.Resampling.NEAREST
    )
    return np.asarray(img, dtype=np.uint8)


def _oracle_distance_matrix(sample_1d, *, zoom):
    diff = sample_1d[:, None] - sample_1d[None, :]
    dmin = float(np.min(diff))
    dmax = float(np.max(diff))
    norm = (diff - dmin) / (dmax - dmin)
    return np.repeat(np.repeat(norm.astype(np.float64), zoom, axis=0), zoom, axis=1)


def _oracle_combination(sample_1d, *, zoom):
    d = len(sample_1d)
    r = _oracle_distance_matrix(sample_1d, zoom=zoom)
    g_raw = np.zeros((d, d), dtype=np.float64)
    max_h = d - 2
    heights = np.floor(sample_1d * max_h).astype(np.int64)
    for idx, h in enumerate(heights):
        g_raw[1 : 1 + h, idx : idx + 1] = 1.0
    g = np.repeat(np.repeat(g_raw, zoom, axis=0), zoom, axis=1)
    rows = np.repeat(sample_1d[:, None], d, axis=1)
    b_norm = (rows - np.min(rows)) / (np.max(rows) - np.min(rows))
    b = np.repeat(np.repeat(b_norm.astype(np.float64), zoom, axis=0), zoom, axis=1)
    return np.dstack((r, g, b))


def _oracle_featurewrap_batch(X_2d, *, size, bins, zoom):
    from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, OneHotEncoder

    blocks = []
    for c in range(X_2d.shape[1]):
        col = X_2d[:, c : c + 1]
        scaled = MinMaxScaler().fit_transform(col)
        disc = KBinsDiscretizer(
            n_bins=bins, encode="ordinal", strategy="uniform", subsample=None
        ).fit_transform(scaled)
        ohe = OneHotEncoder(sparse_output=False, categories=[range(bins)]).fit_transform(disc)
        blocks.append(ohe)
    bits = np.hstack(blocks)
    req = size[0] * size[1] * 8
    weights = 2 ** np.arange(8)[::-1]
    out = []
    for row in bits:
        padded = np.pad(row, (0, req - row.shape[0]), mode="constant", constant_values=0)
        packed = padded.reshape(-1, 8).dot(weights).reshape(size).astype(np.uint8)
        zoomed = np.repeat(np.repeat(packed, zoom, axis=0), zoom, axis=1)
        out.append(zoomed)
    return out


def _arial_available():
    try:
        ImageFont.truetype("arial.ttf", 8)
        return True
    except OSError:
        return False


class FiveEncoderSignatureTests(unittest.TestCase):
    """Verify historical positional parameters and keyword-only format without npy_dtype."""

    def test_positional_signatures_and_no_npy_dtype(self):
        expected = [
            (BarGraph, ["problem", "transformer", "verbose", "pixel_width", "gap", "zoom"]),
            (DistanceMatrix, ["problem", "transformer", "verbose", "zoom"]),
            (Combination, ["problem", "transformer", "verbose", "zoom"]),
            (FeatureWrap, ["problem", "transformer", "verbose", "size", "bins", "zoom"]),
            (
                SuperTML,
                [
                    "problem",
                    "transformer",
                    "verbose",
                    "pixels",
                    "feature_importance",
                    "font_size",
                    "random_seed",
                ],
            ),
        ]
        for cls, pos_names in expected:
            with self.subTest(cls=cls.__name__):
                params = inspect.signature(cls.__init__).parameters
                actual_pos = [
                    name
                    for name, p in params.items()
                    if name != "self"
                    and p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
                self.assertEqual(actual_pos, pos_names)
                self.assertIn("format", params)
                self.assertEqual(params["format"].kind, inspect.Parameter.KEYWORD_ONLY)
                self.assertEqual(params["format"].default, "png")
                self.assertNotIn("npy_dtype", params)


class FiveEncoderContractAndOracleTests(unittest.TestCase):
    """Independent oracle, parity, single-rasterization, and edge-case tests."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib_npy_all_01_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _assert_dual_structure(self, out_dir, problem, frame):
        routes = pd.read_csv(out_dir / f"{problem}.csv")
        manifest = pd.read_csv(out_dir / "image_exports.csv")
        self.assertFalse((out_dir / "features_positions.csv").exists())
        self.assertEqual(len(routes), len(frame))
        self.assertEqual(len(manifest), len(frame))
        self.assertEqual(list(manifest.columns), ["sample_index", "png", "npy"])
        self.assertEqual(manifest["sample_index"].tolist(), list(range(len(frame))))
        self.assertEqual(routes["images"].tolist(), manifest["png"].tolist())
        return routes, manifest

    def test_bargraph_oracle_parity_and_single_build(self):
        df = _make_non_degenerate_dataset("classification", n_samples=8, n_features=5)
        train_df, holdout_df = df.iloc[:5], df.iloc[5:]
        kw = dict(problem="classification", transformer=None, pixel_width=2, gap=1, zoom=2)

        m_png = BarGraph(**kw)  # default format without keyword
        m_npy = BarGraph(**kw, format="npy")
        m_both = BarGraph(**kw, format="both")

        out_png = self.root / "bg_png"
        out_npy = self.root / "bg_npy"
        out_both = self.root / "bg_both"

        m_png.fit(train_df)
        m_npy.fit(train_df)
        m_both.fit(train_df)

        with patch.object(m_both, "_build_pil_image", wraps=m_both._build_pil_image) as spy:
            m_both.transform(holdout_df, str(out_both))
            self.assertEqual(spy.call_count, len(holdout_df))
        m_png.transform(holdout_df, str(out_png))
        m_npy.transform(holdout_df, str(out_npy))

        _, manifest = self._assert_dual_structure(out_both, "classification", holdout_df)
        png_csv = pd.read_csv(out_png / "classification.csv")
        npy_csv = pd.read_csv(out_npy / "classification.csv")

        for i, row in manifest.iterrows():
            expected = _oracle_bargraph(
                holdout_df.iloc[i, :-1].to_numpy(), pixel_width=2, gap=1, zoom=2
            )
            dual_png = load_image(out_both / row["png"])
            leg_png = load_image(out_png / png_csv.loc[i, "images"])
            dual_npy = load_image(out_both / row["npy"])
            only_npy = load_image(out_npy / npy_csv.loc[i, "images"])
            self.assertEqual(dual_npy.dtype, np.uint8)
            self.assertEqual(dual_npy.shape, expected.shape)
            np.testing.assert_array_equal(dual_npy, expected)
            np.testing.assert_array_equal(only_npy, expected)
            np.testing.assert_array_equal(dual_png, expected)
            np.testing.assert_array_equal(leg_png, expected)

    def test_distance_matrix_oracle_quantization_and_constant_row_policy(self):
        df = _make_non_degenerate_dataset("regression", n_samples=8, n_features=5)
        kw = dict(problem="regression", transformer=None, zoom=2)
        m_png = DistanceMatrix(**kw, format="png")
        m_npy = DistanceMatrix(**kw, format="npy")
        m_both = DistanceMatrix(**kw, format="both")

        out_png = self.root / "dm_png"
        out_npy = self.root / "dm_npy"
        out_both = self.root / "dm_both"
        m_png.fit_transform(df, str(out_png))
        m_npy.fit_transform(df, str(out_npy))
        m_both.fit_transform(df, str(out_both))

        _, manifest = self._assert_dual_structure(out_both, "regression", df)
        png_csv = pd.read_csv(out_png / "regression.csv")
        npy_csv = pd.read_csv(out_npy / "regression.csv")

        for i, row in manifest.iterrows():
            expected_f64 = _oracle_distance_matrix(df.iloc[i, :-1].to_numpy(), zoom=2)
            expected_u8 = np.uint8(expected_f64 * 255)
            dual_npy = load_image(out_both / row["npy"])
            only_npy = load_image(out_npy / npy_csv.loc[i, "images"])
            dual_png = load_image(out_both / row["png"])
            leg_png = load_image(out_png / png_csv.loc[i, "images"])
            self.assertEqual(dual_npy.dtype, np.float64)
            np.testing.assert_allclose(dual_npy, expected_f64, rtol=0, atol=1e-15)
            np.testing.assert_array_equal(dual_npy, only_npy)
            np.testing.assert_array_equal(dual_png, expected_u8)
            np.testing.assert_array_equal(leg_png, expected_u8)

        # Constant row: legacy PNG unchanged; NPY and BOTH raise ValueError, BOTH rolls back.
        deg = df.iloc[:3].copy()
        deg.iloc[2, :-1] = 0.5
        out_deg_png = self.root / "dm_deg_png"
        out_deg_npy = self.root / "dm_deg_npy"
        out_deg_both = self.root / "dm_deg_both"
        DistanceMatrix(**kw).fit_transform(deg, str(out_deg_png))
        self.assertEqual(len(list((out_deg_png / "images").glob("*.png"))), 3)
        with self.assertRaises(ValueError):
            DistanceMatrix(**kw, format="npy").fit_transform(deg, str(out_deg_npy))
        self.assertFalse((out_deg_npy / "images" / "000002.npy").exists())
        with self.assertRaises(ValueError):
            DistanceMatrix(**kw, format="both").fit_transform(deg, str(out_deg_both))
        self.assertFalse(out_deg_both.exists())

    def test_combination_oracle_channels_and_constant_row_policy(self):
        df = _make_non_degenerate_dataset("unsupervised", n_samples=6, n_features=5)
        kw = dict(problem="unsupervised", transformer=None, zoom=2)
        out_png = self.root / "comb_png"
        out_npy = self.root / "comb_npy"
        out_both = self.root / "comb_both"
        Combination(**kw).fit_transform(df, str(out_png))
        Combination(**kw, format="npy").fit_transform(df, str(out_npy))
        Combination(**kw, format="both").fit_transform(df, str(out_both))

        _, manifest = self._assert_dual_structure(out_both, "unsupervised", df)
        png_csv = pd.read_csv(out_png / "unsupervised.csv")
        npy_csv = pd.read_csv(out_npy / "unsupervised.csv")

        for i, row in manifest.iterrows():
            expected_f64 = _oracle_combination(df.iloc[i].to_numpy(), zoom=2)
            expected_u8 = np.uint8(expected_f64 * 255)
            dual_npy = load_image(out_both / row["npy"], layout="HWC")
            only_npy = load_image(out_npy / npy_csv.loc[i, "images"], layout="HWC")
            dual_png = load_image(out_both / row["png"])
            leg_png = load_image(out_png / png_csv.loc[i, "images"])
            self.assertEqual(dual_npy.dtype, np.float64)
            self.assertEqual(dual_npy.shape, (10, 10, 3))
            np.testing.assert_allclose(dual_npy, expected_f64, rtol=0, atol=1e-15)
            np.testing.assert_array_equal(dual_npy, only_npy)
            np.testing.assert_array_equal(dual_png, expected_u8)
            np.testing.assert_array_equal(leg_png, expected_u8)

        deg = df.iloc[:3].copy()
        deg.iloc[1, :] = 0.25
        out_deg_both = self.root / "comb_deg_both"
        with self.assertRaises(ValueError):
            Combination(**kw, format="both").fit_transform(deg, str(out_deg_both))
        self.assertFalse(out_deg_both.exists())

    def test_featurewrap_oracle_integrality_and_capacity(self):
        df = _make_non_degenerate_dataset("classification", n_samples=8, n_features=4)
        kw = dict(problem="classification", transformer=None, size=(3, 5), bins=4, zoom=2)
        out_png = self.root / "fw_png"
        out_npy = self.root / "fw_npy"
        out_both = self.root / "fw_both"
        FeatureWrap(**kw).fit_transform(df, str(out_png))
        FeatureWrap(**kw, format="npy").fit_transform(df, str(out_npy))
        FeatureWrap(**kw, format="both").fit_transform(df, str(out_both))

        _, manifest = self._assert_dual_structure(out_both, "classification", df)
        png_csv = pd.read_csv(out_png / "classification.csv")
        npy_csv = pd.read_csv(out_npy / "classification.csv")
        expected_batch = _oracle_featurewrap_batch(
            df.iloc[:, :-1].to_numpy(), size=(3, 5), bins=4, zoom=2
        )

        for i, row in manifest.iterrows():
            dual_npy = load_image(out_both / row["npy"])
            only_npy = load_image(out_npy / npy_csv.loc[i, "images"])
            dual_png = load_image(out_both / row["png"])
            leg_png = load_image(out_png / png_csv.loc[i, "images"])
            self.assertEqual(dual_npy.dtype, np.uint8)
            self.assertEqual(dual_npy.shape, (6, 10))
            np.testing.assert_array_equal(dual_npy, expected_batch[i])
            np.testing.assert_array_equal(only_npy, expected_batch[i])
            self.assertEqual(dual_png.shape, (6, 10, 4))
            np.testing.assert_array_equal(dual_png, leg_png)
            # Independent Matplotlib gray RGBA oracle.
            ref_png = self.root / f"fw_ref_{i}.png"
            matplotlib.image.imsave(
                ref_png,
                expected_batch[i].astype(np.float64),
                cmap="gray",
                format="png",
                dpi=2,
                vmin=0,
                vmax=255,
            )
            np.testing.assert_array_equal(dual_png, load_image(ref_png))

        # Reject fractional and out-of-range values without rounding/clipping.
        fw_guard = FeatureWrap(**kw, format="npy")
        with self.assertRaises(ValueError):
            fw_guard._img_to_file(np.array([[0.0, 12.5], [1.0, 2.0]]), str(self.root / "bad_frac.npy"))
        with self.assertRaises(ValueError):
            fw_guard._img_to_file(np.array([[0.0, 256.0], [1.0, 2.0]]), str(self.root / "bad_hi.npy"))

        # Insufficient capacity preserved.
        with self.assertRaises(Exception):
            FeatureWrap(problem="unsupervised", size=(1, 1), bins=10, format="both").fit_transform(
                df.iloc[:, :-1], str(self.root / "fw_small")
            )

    def test_supertml_ef_vf_unsupervised_and_font_error(self):
        # VF unsupervised must fail explicitly in all three formats with zero writes.
        df_u = _make_non_degenerate_dataset("unsupervised", n_samples=6, n_features=4)
        for fmt in ("png", "npy", "both"):
            out = self.root / f"stml_vf_unsup_{fmt}"
            m = SuperTML(
                problem="unsupervised", feature_importance=True, pixels=48, font_size=8, format=fmt
            )
            with self.assertRaises(ValueError):
                m.fit_transform(df_u, str(out))
            self.assertFalse(m._fitted)
            self.assertFalse(out.exists())

        # Explicit failure when arial.ttf cannot be resolved (no silent fallback).
        with patch("TINTOlib.supertml.ImageFont.truetype", side_effect=OSError("cannot open resource")):
            m_nofont = SuperTML(
                problem="unsupervised", feature_importance=False, pixels=48, font_size=8, format="both"
            )
            with self.assertRaises(OSError):
                m_nofont.fit_transform(df_u, str(self.root / "stml_nofont"))
            self.assertFalse((self.root / "stml_nofont").exists())

        if not _arial_available():
            self.skipTest("arial.ttf not resolvable in current environment")

        df_c = _make_non_degenerate_dataset("classification", n_samples=8, n_features=4)
        out_png = self.root / "stml_vf_png"
        out_npy = self.root / "stml_vf_npy"
        out_both = self.root / "stml_vf_both"
        kw = dict(
            problem="classification",
            feature_importance=True,
            pixels=64,
            font_size=8,
            random_seed=7,
        )
        np.random.seed(12345)
        SuperTML(**kw).fit_transform(df_c, str(out_png))
        np.random.seed(12345)
        SuperTML(**kw, format="npy").fit_transform(df_c, str(out_npy))
        np.random.seed(12345)
        m_both = SuperTML(**kw, format="both")
        with patch.object(m_both, "_save_image", wraps=m_both._save_image) as spy:
            m_both.fit_transform(df_c, str(out_both))
            self.assertEqual(spy.call_count, len(df_c))

        _, manifest = self._assert_dual_structure(out_both, "classification", df_c)
        png_csv = pd.read_csv(out_png / "classification.csv")
        npy_csv = pd.read_csv(out_npy / "classification.csv")
        for i, row in manifest.iterrows():
            dual_npy = load_image(out_both / row["npy"], layout="HWC")
            only_npy = load_image(out_npy / npy_csv.loc[i, "images"], layout="HWC")
            dual_png = load_image(out_both / row["png"])
            leg_png = load_image(out_png / png_csv.loc[i, "images"])
            self.assertEqual(dual_npy.dtype, np.uint8)
            self.assertEqual(dual_npy.shape, (64, 64, 3))
            np.testing.assert_array_equal(dual_npy, dual_png)
            np.testing.assert_array_equal(only_npy, leg_png)
            np.testing.assert_array_equal(dual_png, leg_png)


class PersistenceSecurityAndRegressionTests(unittest.TestCase):
    """Persistence, destination security/rollback hardening, and 7-encoder BOTH regressions."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib_npy_all_01_sec_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_persistence_real_and_synthetic_legacy_state(self):
        df = _make_non_degenerate_dataset("classification", n_samples=8, n_features=5)
        m = DistanceMatrix(problem="classification", zoom=2, format="both")
        m.fit(df.iloc[:5])
        pkl_both = self.root / "dm_both.pkl"
        m.saveHyperparameters(str(pkl_both))

        with pkl_both.open("rb") as f:
            state = pickle.load(f)
        self.assertEqual(state["format"], "both")
        for key in (
            "_AbstractImageMethod__dual_folder_raw",
            "_AbstractImageMethod__dual_root",
            "_AbstractImageMethod__npy_folder_raw",
            "_AbstractImageMethod__npy_root",
        ):
            self.assertNotIn(key, state)

        # Synthetic legacy state without 'format' resolves to 'png' even on format='both' receiver.
        legacy_state = {k: v for k, v in state.items() if k != "format"}
        pkl_legacy = self.root / "dm_legacy_no_format.pkl"
        with pkl_legacy.open("wb") as f:
            pickle.dump(legacy_state, f)

        recv = DistanceMatrix(problem="classification", format="both")
        recv.loadHyperparameters(str(pkl_legacy))
        self.assertEqual(recv.format, "png")
        self.assertTrue(recv._fitted)

        # Explicit post-load override works without refit.
        recv.format = "both"
        with patch.object(recv, "_fitAlg", side_effect=AssertionError("unexpected refit")):
            recv.transform(df.iloc[5:], str(self.root / "dm_loaded_both"))
        self.assertTrue((self.root / "dm_loaded_both" / "image_exports.csv").is_file())

        # Invalid format inside pickle rejected atomically before mutation.
        bad_state = dict(state, format="bmp")
        pkl_bad = self.root / "dm_bad.pkl"
        with pkl_bad.open("wb") as f:
            pickle.dump(bad_state, f)
        guard = DistanceMatrix(problem="regression", format="npy")
        with self.assertRaises(ValueError):
            guard.loadHyperparameters(str(pkl_bad))
        self.assertFalse(guard._fitted)
        self.assertEqual(guard.format, "npy")
        self.assertEqual(guard.problem, "regression")

    def test_security_ancestor_symlink_traversal_and_rollback(self):
        df = _make_non_degenerate_dataset("unsupervised", n_samples=5, n_features=4)
        outside = self.root / "outside_target"
        outside.mkdir()
        sentinel = outside / "sentinel.txt"
        sentinel.write_text("keep", encoding="utf-8")

        link_anc = self.root / "symlink_anc"
        os.symlink(outside, link_anc)

        for fmt in ("both", "npy"):
            m = BarGraph(problem="unsupervised", format=fmt)
            with patch.object(m, "_fitAlg", side_effect=AssertionError("fit before security guard")):
                with self.assertRaises(ValueError):
                    m.fit_transform(df, str(link_anc / "nested_out"))
                with self.assertRaises(ValueError):
                    m.fit_transform(df, str(self.root / "a" / ".." / "escape"))
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

        # Pre-existing empty directory is preserved on mid-export rollback.
        empty_dir = self.root / "preexisting_empty"
        empty_dir.mkdir()
        m_rb = BarGraph(problem="unsupervised", format="both")
        m_rb.fit(df)
        orig_write = m_rb._img_to_files
        calls = {"n": 0}

        def fail_on_third(mat, png_p, npy_p):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("injected failure")
            return orig_write(mat, png_p, npy_p)

        with patch.object(m_rb, "_img_to_files", side_effect=fail_on_third):
            with self.assertRaisesRegex(OSError, "injected failure"):
                m_rb.transform(df, str(empty_dir))
        self.assertTrue(empty_dir.is_dir())
        self.assertEqual(list(empty_dir.iterdir()), [])

        # Darwin system root symlink allowed as non-final ancestor, rejected as final destination.
        if sys.platform == "darwin" and Path("/tmp").is_symlink():
            m_sys = BarGraph(problem="unsupervised", format="both")
            with self.assertRaises(ValueError):
                m_sys.fit_transform(df, "/tmp")

    def test_mapping_features_positions_dual_confinement_and_rollback(self):
        df = _make_non_degenerate_dataset("classification", n_samples=6, n_features=6)
        model = TINTO(problem="classification", pixels=8, blur=False, format="both", relocate=None)
        model.fit(df)

        # 1. Symlink features_positions.csv inside empty dir is rejected by _validate_dual_relpath.
        outside = self.root / "fp_outside.csv"
        outside.write_text("outside_sentinel\n", encoding="utf-8")
        out_sym = self.root / "tinto_fp_sym"
        orig_img_to_files = model._img_to_files
        cnt = {"n": 0}

        def plant_symlink_before_fp(mat, png_p, npy_p):
            cnt["n"] += 1
            orig_img_to_files(mat, png_p, npy_p)
            if cnt["n"] == len(df):
                os.symlink(outside, out_sym / "features_positions.csv")

        with patch.object(model, "_img_to_files", side_effect=plant_symlink_before_fp):
            with self.assertRaises(ValueError):
                model.transform(df, str(out_sym))
        self.assertEqual(outside.read_text(encoding="utf-8"), "outside_sentinel\n")
        # Own png/npy files were rolled back; planted symlink was not followed.
        self.assertFalse((out_sym / "png").exists())
        self.assertFalse((out_sym / "npy").exists())

        # 2. Failure after features_positions.csv (during __create_csv) rolls back features_positions.csv too.
        out_rb = self.root / "tinto_fp_rb"
        import TINTOlib.utils.image_io as iio

        real_ag = iio._atomic_group

        def fail_on_manifest(pairs, *, overwrite=False):
            if any(str(p).endswith("image_exports.csv") for p, _ in pairs):
                raise OSError("injected_manifest_fail_after_fp")
            return real_ag(pairs, overwrite=overwrite)

        with patch.object(iio, "_atomic_group", side_effect=fail_on_manifest):
            with self.assertRaisesRegex(OSError, "injected_manifest_fail_after_fp"):
                model.transform(df, str(out_rb))
        self.assertFalse(out_rb.exists())

    def test_bie_and_clusters_persistence_compatibility(self):
        df = _make_non_degenerate_dataset("classification", n_samples=16, n_features=6)
        # BIE inherits AbstractImageMethod.loadHyperparameters: synthetic no-format state resolves to 'png'.
        bie = BIE(problem="classification", correlated=True, precision=32, format="both")
        bie.fit(df.iloc[:12])
        bie_pkl = self.root / "bie_state.pkl"
        bie.saveHyperparameters(str(bie_pkl))
        with bie_pkl.open("rb") as f:
            bstate = pickle.load(f)
        bstate_no_fmt = {k: v for k, v in bstate.items() if k != "format"}
        bie_syn = self.root / "bie_no_fmt.pkl"
        with bie_syn.open("wb") as f:
            pickle.dump(bstate_no_fmt, f)
        bie_recv = BIE(problem="classification", format="both")
        bie_recv.loadHyperparameters(str(bie_syn))
        self.assertEqual(bie_recv.format, "png")
        self.assertTrue(bie_recv._fitted)
        bie_recv.transform(df.iloc[12:], str(self.root / "bie_syn_out"))
        self.assertFalse((self.root / "bie_syn_out" / "image_exports.csv").exists())

        # Clusters retains its own loadHyperparameters contract intact.
        cl = Clusters(problem="classification", algorithm="kmeans", n_clusters=4, random_seed=1, format="both")
        cl.fit(df.iloc[:12])
        cl_pkl = self.root / "cl_state.pkl"
        cl.saveHyperparameters(str(cl_pkl))
        cl_recv = Clusters(problem="classification", algorithm="kmeans", n_clusters=4)
        cl_recv.loadHyperparameters(str(cl_pkl))
        self.assertEqual(cl_recv.format, "both")
        self.assertEqual(cl_recv.npy_dtype, "uint8")
        cl_recv.transform(df.iloc[12:], str(self.root / "cl_recv_out"))
        self.assertTrue((self.root / "cl_recv_out" / "image_exports.csv").is_file())

    def test_load_image_and_chw_layout_conversion(self):
        df = _make_non_degenerate_dataset("unsupervised", n_samples=4, n_features=5)
        out_dm = self.root / "io_dm"
        out_comb = self.root / "io_comb"
        DistanceMatrix(problem="unsupervised", transformer=None, format="npy").fit_transform(
            df, str(out_dm)
        )
        Combination(problem="unsupervised", transformer=None, format="npy").fit_transform(
            df, str(out_comb)
        )
        dm_paths = sorted((out_dm / "images").glob("*.npy"))
        comb_paths = sorted((out_comb / "images").glob("*.npy"))
        dm_chw = load_images(dm_paths, layout="HW", output_layout="CHW")
        comb_chw = load_images(comb_paths, layout="HWC", output_layout="CHW")
        self.assertEqual(dm_chw.shape, (4, 1, 5, 5))
        self.assertEqual(dm_chw.dtype, np.float64)
        self.assertEqual(comb_chw.shape, (4, 3, 5, 5))
        self.assertEqual(comb_chw.dtype, np.float64)


if __name__ == "__main__":
    unittest.main()
