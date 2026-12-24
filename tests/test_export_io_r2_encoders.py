"""EXPORT-IO-R2 synthetic tests for the seven target encoders and five non-target encoders.

Prepared statically; NOT executed during static preparation.
Covers:
- Separated ``output/png/`` and ``output/npy/`` dual export for all 7 target classes:
  TINTO, IGTD, REFINED (non-MPI transform-only), DeepInsight, Fotomics, BIE/cBIE, Clusters.
- Exact equivalence with historical single-format ``format='png'`` and ``format='npy'``.
- Single fit and single rasterization per sample in ``format='both'``.
- BIE classic (``correlated=False``) and cBIE (``correlated=True``), 32/64-bit precision,
  supervised and unsupervised, uint8 {0, 255} storage dtype vs IEEE-754 encoding precision.
- Clusters monochannel and RGB (``mixMethod``), uint8 default and opt-in pre-quantization
  float64 NPY, without modifying historical PNG outputs.
- Positional parameter preservation, successive transforms without refit, legacy pickle
  compatibility, partial-failure rollback, native NPY/dual capability on BarGraph,
  DistanceMatrix, Combination, FeatureWrap, and SuperTML, explicit PNG->NPY conversion,
  and explicit rejection of unsupported custom AbstractImageMethod subclasses.

REFINED MPI fit tests live separately in ``tests/test_export_io_r2_refined_mpi.py``.
"""

from __future__ import annotations

import inspect
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bitstring
import matplotlib.image
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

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
from TINTOlib.refined import REFINED
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO
from TINTOlib.utils.image_io import load_image, png_to_npy


def _make_features(n_samples=12, n_features=6, seed=20261206):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.uniform(0.1, 0.9, size=(n_samples, n_features)),
        columns=[f"x{i}" for i in range(n_features)],
        index=np.arange(100, 100 + n_samples),
    )


def _make_dataset(problem, n_samples=12, n_features=6, seed=20261206):
    df = _make_features(n_samples=n_samples, n_features=n_features, seed=seed)
    if problem == "classification":
        df["target"] = np.arange(n_samples) % 2
    elif problem == "regression":
        df["target"] = (
            1.5 * df["x0"] - 0.8 * df["x1"] + 0.3 * df["x2"]
        )
    return df


def _mapping_factories():
    return [
        ("TINTO", lambda **kw: TINTO(pixels=8, blur=False, **kw, relocate=None)),
        ("IGTD", lambda **kw: IGTD(scale=[2, 3], max_step=20, val_step=5, **kw)),
        ("DeepInsight", lambda **kw: DeepInsight(image_dim=8, **kw, relocate=None)),
        ("Fotomics", lambda **kw: Fotomics(image_dim=8, **kw, relocate=None)),
        ("REFINED", lambda **kw: REFINED(hcIterations=1, n_processors=2, **kw)),
    ]


class SeparatedDualExportAndParityTests(unittest.TestCase):
    """Separated png/ and npy/ dual export for the 5 MappingMethod encoders."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib r2 mapping ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _assert_separated_dual_tree(
        self, model, frame, out_dir, *, expect_features_positions: bool
    ):
        routes = pd.read_csv(out_dir / f"{model.problem}.csv")
        manifest = pd.read_csv(out_dir / "image_exports.csv")

        self.assertEqual(len(routes), len(frame))
        self.assertEqual(len(manifest), len(frame))
        self.assertEqual(list(manifest.columns), ["sample_index", "png", "npy"])
        self.assertEqual(manifest["sample_index"].tolist(), list(range(len(frame))))
        self.assertEqual(routes["images"].tolist(), manifest["png"].tolist())
        self.assertEqual(len(set(manifest["png"])), len(frame))
        self.assertEqual(len(set(manifest["npy"])), len(frame))

        feat_cols = list(
            frame.columns if model.problem == "unsupervised" else frame.columns[:-1]
        )
        self.assertEqual(list(routes.columns), ["images", "values", *feat_cols])
        np.testing.assert_allclose(
            routes[feat_cols].to_numpy(), frame[feat_cols].to_numpy(), rtol=0, atol=1e-14
        )
        if model.problem != "unsupervised":
            np.testing.assert_allclose(
                routes["values"].to_numpy(), frame.iloc[:, -1].to_numpy(), rtol=0, atol=1e-14
            )

        fp_path = out_dir / "features_positions.csv"
        self.assertEqual(fp_path.is_file(), expect_features_positions)
        if expect_features_positions:
            mapping = pd.read_csv(fp_path)
            self.assertEqual(mapping["feature"].tolist(), feat_cols)

        png_files = sorted((out_dir / "png").rglob("*.png"))
        npy_files = sorted((out_dir / "npy").rglob("*.npy"))
        self.assertEqual(len(png_files), len(frame))
        self.assertEqual(len(npy_files), len(frame))

        for i, row in manifest.iterrows():
            png_rel = Path(row["png"])
            npy_rel = Path(row["npy"])
            self.assertEqual(png_rel.parts[0], "png")
            self.assertEqual(npy_rel.parts[0], "npy")
            self.assertEqual(png_rel.parts[1:-1], npy_rel.parts[1:-1])
            self.assertEqual(png_rel.stem, f"{i:06d}")
            self.assertEqual(npy_rel.stem, f"{i:06d}")
            self.assertTrue((out_dir / png_rel).is_file())
            self.assertTrue((out_dir / npy_rel).is_file())

    def test_four_mapping_methods_dual_and_legacy_parity(self):
        for name, factory in _mapping_factories()[:-1]:
            for problem in ("classification", "regression", "unsupervised"):
                with self.subTest(method=name, problem=problem):
                    df = _make_dataset(problem)
                    out_dual = self.root / f"{name}_{problem}_both"
                    out_png = self.root / f"{name}_{problem}_png"
                    out_npy = self.root / f"{name}_{problem}_npy"

                    model_both = factory(problem=problem, format="both", zoom=2)
                    with patch.object(
                        model_both, "_fitAlg", wraps=model_both._fitAlg
                    ) as fit_spy, patch.object(
                        model_both, "_save_image", wraps=model_both._save_image
                    ) as save_spy:
                        model_both.fit_transform(df, str(out_dual))
                        self.assertEqual(fit_spy.call_count, 1)
                        self.assertEqual(save_spy.call_count, len(df))

                    self._assert_separated_dual_tree(
                        model_both, df, out_dual, expect_features_positions=True
                    )

                    # Compare against independent legacy single-format PNG and NPY runs.
                    model_png = factory(problem=problem, format="png", zoom=2)
                    model_png.fit_transform(df, str(out_png))
                    model_npy = factory(problem=problem, format="npy", zoom=2)
                    model_npy.fit_transform(df, str(out_npy))

                    self.assertFalse((out_png / "image_exports.csv").exists())
                    self.assertFalse((out_npy / "image_exports.csv").exists())
                    self.assertFalse((out_png / "png").exists())
                    self.assertFalse((out_npy / "npy").exists())

                    manifest = pd.read_csv(out_dual / "image_exports.csv")
                    png_csv = pd.read_csv(out_png / f"{problem}.csv")
                    npy_csv = pd.read_csv(out_npy / f"{problem}.csv")
                    for i, row in manifest.iterrows():
                        np.testing.assert_array_equal(
                            load_image(out_dual / row["png"]),
                            load_image(out_png / png_csv.loc[i, "images"]),
                        )
                        dual_npy = load_image(out_dual / row["npy"])
                        legacy_npy = load_image(out_npy / npy_csv.loc[i, "images"])
                        self.assertEqual(dual_npy.dtype, np.float64)
                        np.testing.assert_array_equal(dual_npy, legacy_npy)

                    # Successive transform reuses fitted state without refit.
                    out_second = self.root / f"{name}_{problem}_both_second"
                    with patch.object(
                        model_both, "_fitAlg", side_effect=AssertionError("unexpected refit")
                    ):
                        model_both.transform(df, str(out_second))
                    self._assert_separated_dual_tree(
                        model_both, df, out_second, expect_features_positions=True
                    )

    def test_refined_transform_only_separated_dual_without_mpi(self):
        df = _make_dataset("unsupervised", n_samples=8, n_features=6) * 2.5 - 0.5
        coords = np.array([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], dtype=int)

        model = REFINED(
            problem="unsupervised", transformer=None, format="both", zoom=2, n_processors=2
        )
        model.gene_names_MDS = list(range(6))
        model.coords_MDS = coords
        model.map_in_int_MDS = np.zeros((3, 3), dtype=int)
        model._build_features_mapping(df.columns, coords)
        model._fitted = True

        out_dir = self.root / "refined_transform_only_both"
        with patch.object(model, "_fitAlg", side_effect=AssertionError("MPI not permitted")):
            model.transform(df, str(out_dir))

        self._assert_separated_dual_tree(
            model, df, out_dir, expect_features_positions=True
        )
        manifest = pd.read_csv(out_dir / "image_exports.csv")
        for i, row in manifest.iterrows():
            expected = np.zeros((3, 3), dtype=np.float64)
            expected[coords[:, 0], coords[:, 1]] = df.iloc[i].to_numpy()
            expected = np.repeat(np.repeat(expected, 2, axis=0), 2, axis=1)
            np.testing.assert_array_equal(load_image(out_dir / row["npy"]), expected)
            ref = self.root / "refined_ref.png"
            plt.imsave(ref, expected, cmap="viridis", format="png")
            np.testing.assert_array_equal(load_image(out_dir / row["png"]), load_image(ref))

    def test_dual_partial_failure_rolls_back_created_files(self):
        df = _make_dataset("classification", n_samples=6, n_features=6)
        out_dir = self.root / "partial_fail_dir"
        model = TINTO(problem="classification", pixels=8, blur=False, format="both", relocate=None)
        model.fit(df)

        original_write = model._img_to_files
        call_count = {"n": 0}

        def fail_on_third(matrix, png_file, npy_file):
            call_count["n"] += 1
            if call_count["n"] == 3:
                raise OSError("synthetic mid-export failure")
            return original_write(matrix, png_file, npy_file)

        with patch.object(model, "_img_to_files", side_effect=fail_on_third):
            with self.assertRaisesRegex(OSError, "synthetic mid-export failure"):
                model.transform(df, str(out_dir))

        # No orphaned PNG/NPY/CSV/manifest files remain after partial failure rollback.
        self.assertFalse(out_dir.exists())

    def test_dual_rejects_nonempty_directory_before_fit(self):
        existing = self.root / "nonempty"
        existing.mkdir()
        keep = existing / "sentinel.txt"
        keep.write_text("preserve", encoding="utf-8")
        model = TINTO(problem="unsupervised", pixels=8, blur=False, format="both", relocate=None)
        with patch.object(
            model, "_fitAlg", side_effect=AssertionError("fit before destination guard")
        ):
            with self.assertRaises(FileExistsError):
                model.fit_transform(_make_features(), str(existing))
        self.assertEqual(keep.read_text(encoding="utf-8"), "preserve")
        self.assertEqual(list(existing.iterdir()), [keep])


class BIEAndCBIEExportTests(unittest.TestCase):
    """Native NPY (uint8 {0, 255}) and separated dual export for BIE and cBIE."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib r2 bie ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _expected_bie_bits(self, row_values, precision, zoom):
        mat = np.asarray(
            [
                [
                    255 if b == "1" else 0
                    for b in bitstring.BitArray(float=float(v), length=precision).bin
                ]
                for v in row_values
            ],
            dtype=np.uint8,
        )
        return np.repeat(np.repeat(mat, zoom, axis=0), zoom, axis=1)

    def test_bie_classic_and_cbie_32_64_bits_npy_and_dual_export(self):
        for correlated in (True, False):
            for precision in (32, 64):
                for problem in ("classification", "regression", "unsupervised"):
                    with self.subTest(
                        correlated=correlated, precision=precision, problem=problem
                    ):
                        df = _make_dataset(problem, n_samples=10, n_features=4)
                        out_both = self.root / f"bie_{correlated}_{precision}_{problem}_both"
                        out_png = self.root / f"bie_{correlated}_{precision}_{problem}_png"
                        out_npy = self.root / f"bie_{correlated}_{precision}_{problem}_npy"

                        m_both = BIE(
                            problem=problem,
                            transformer=None,
                            precision=precision,
                            zoom=2,
                            correlated=correlated,
                            format="both",
                        )
                        m_png = BIE(
                            problem=problem,
                            transformer=None,
                            precision=precision,
                            zoom=2,
                            correlated=correlated,
                            format="png",
                        )
                        m_npy = BIE(
                            problem=problem,
                            transformer=None,
                            precision=precision,
                            zoom=2,
                            correlated=correlated,
                            format="npy",
                        )

                        with patch.object(
                            m_both, "_fitAlg", wraps=m_both._fitAlg
                        ) as fit_spy, patch.object(
                            m_both, "_save_image", wraps=m_both._save_image
                        ) as save_spy:
                            m_both.fit_transform(df, str(out_both))
                            self.assertEqual(fit_spy.call_count, 1)
                            self.assertEqual(save_spy.call_count, len(df))

                        m_png.fit_transform(df, str(out_png))
                        m_npy.fit_transform(df, str(out_npy))

                        # BIE does not produce features_positions.csv.
                        self.assertFalse((out_both / "features_positions.csv").exists())

                        # Learned order preserved identically across formats.
                        self.assertEqual(
                            m_both._BIE__columns_sorted, m_png._BIE__columns_sorted
                        )
                        self.assertEqual(
                            m_both._BIE__columns_sorted, m_npy._BIE__columns_sorted
                        )
                        if correlated and problem != "unsupervised":
                            self.assertEqual(len(m_both._BIE__columns_sorted), 4)
                            col_order = m_both._BIE__columns_sorted
                        else:
                            self.assertEqual(m_both._BIE__columns_sorted, [])
                            col_order = list(df.columns[:4])

                        manifest = pd.read_csv(out_both / "image_exports.csv")
                        png_csv = pd.read_csv(out_png / f"{problem}.csv")
                        npy_csv = pd.read_csv(out_npy / f"{problem}.csv")
                        self.assertEqual(len(manifest), len(df))

                        for i, row in manifest.iterrows():
                            npy_arr = load_image(out_both / row["npy"])
                            legacy_npy = load_image(out_npy / npy_csv.loc[i, "images"])
                            self.assertEqual(npy_arr.dtype, np.uint8)
                            # Encoding precision (32 or 64) determines width, distinct from uint8 dtype.
                            self.assertEqual(npy_arr.shape, (4 * 2, precision * 2))
                            self.assertTrue(np.all((npy_arr == 0) | (npy_arr == 255)))
                            np.testing.assert_array_equal(npy_arr, legacy_npy)

                            expected_bits = self._expected_bie_bits(
                                [df.iloc[i][c] for c in col_order], precision, zoom=2
                            )
                            np.testing.assert_array_equal(npy_arr, expected_bits)

                            # Legacy PNG matches dual PNG pixel-for-pixel.
                            np.testing.assert_array_equal(
                                load_image(out_both / row["png"]),
                                load_image(out_png / png_csv.loc[i, "images"]),
                            )

    def test_bie_successive_transform_and_legacy_pickle_compatibility(self):
        df = _make_dataset("classification", n_samples=10, n_features=4)
        model = BIE(problem="classification", transformer=None, precision=32, format="both")
        model.fit(df)
        learned_order = list(model._BIE__columns_sorted)

        # Save and simulate a legacy v1.4.0 pickle (format='png', no dual runtime keys).
        pkl_path = self.root / "bie_legacy_v140.pkl"
        model.saveHyperparameters(str(pkl_path))
        with pkl_path.open("rb") as f:
            state = pickle.load(f)
        self.assertNotIn("_AbstractImageMethod__dual_export_routes", state)
        state["format"] = "png"
        with pkl_path.open("wb") as f:
            pickle.dump(state, f)

        restored = BIE(problem="classification", transformer=None)
        restored.loadHyperparameters(str(pkl_path))
        self.assertEqual(restored._BIE__columns_sorted, learned_order)
        self.assertEqual(restored.format, "png")
        restored.transform(df.iloc[:4], str(self.root / "bie_restored_png"))
        restored.format = "both"
        restored.transform(df.iloc[:4], str(self.root / "bie_restored_both"))
        self.assertEqual(restored._BIE__columns_sorted, learned_order)


class ClustersExportTests(unittest.TestCase):
    """Native NPY (uint8 default + opt-in pre-quantization float64) and dual export for Clusters."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib r2 clusters ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_clusters_monochannel_and_rgb_uint8_npy_and_dual_parity(self):
        configs = [
            ("kmeans_gray", dict(algorithm="kmeans", n_clusters=4, random_seed=1), (2, 2)),
            (
                "mix_rgb_2ch",
                dict(
                    algorithm="mixMethod",
                    ensamMethod=["kmeans", "gaussianMix"],
                    n_clusters=4,
                    random_seed=1,
                ),
                (2, 2, 3),
            ),
            (
                "mix_rgb_3ch",
                dict(
                    algorithm="mixMethod",
                    ensamMethod=["kmeans", "gaussianMix", "factor"],
                    n_clusters=4,
                    random_seed=1,
                ),
                (2, 2, 3),
            ),
        ]
        for label, cfg, expected_shape in configs:
            for problem in ("classification", "unsupervised"):
                with self.subTest(config=label, problem=problem):
                    df = _make_dataset(problem, n_samples=16, n_features=6)
                    out_png = self.root / f"cl_{label}_{problem}_png"
                    out_npy = self.root / f"cl_{label}_{problem}_npy"
                    out_both = self.root / f"cl_{label}_{problem}_both"

                    m_png = Clusters(problem=problem, format="png", **cfg)
                    m_npy = Clusters(problem=problem, format="npy", **cfg)
                    m_both = Clusters(problem=problem, format="both", **cfg)

                    m_png.fit_transform(df, str(out_png))
                    m_npy.fit_transform(df, str(out_npy))
                    with patch.object(
                        m_both, "_fitAlg", wraps=m_both._fitAlg
                    ) as fit_spy, patch.object(
                        m_both, "_save_image", wraps=m_both._save_image
                    ) as save_spy:
                        m_both.fit_transform(df, str(out_both))
                        self.assertEqual(fit_spy.call_count, 1)
                        self.assertEqual(save_spy.call_count, len(df))

                    self.assertFalse((out_both / "features_positions.csv").exists())
                    manifest = pd.read_csv(out_both / "image_exports.csv")
                    png_csv = pd.read_csv(out_png / f"{problem}.csv")
                    npy_csv = pd.read_csv(out_npy / f"{problem}.csv")
                    layout = "HW" if len(expected_shape) == 2 else "HWC"

                    for i, row in manifest.iterrows():
                        legacy_png_arr = load_image(out_png / png_csv.loc[i, "images"])
                        dual_png_arr = load_image(out_both / row["png"])
                        dual_npy_arr = load_image(out_both / row["npy"], layout=layout)
                        single_npy_arr = load_image(
                            out_npy / npy_csv.loc[i, "images"], layout=layout
                        )

                        self.assertEqual(dual_npy_arr.dtype, np.uint8)
                        self.assertEqual(dual_npy_arr.shape, expected_shape)
                        np.testing.assert_array_equal(dual_png_arr, legacy_png_arr)
                        np.testing.assert_array_equal(dual_npy_arr, legacy_png_arr)
                        np.testing.assert_array_equal(single_npy_arr, legacy_png_arr)

    def test_clusters_opt_in_prequantization_float64_preserves_png_and_semantics(self):
        # Reject npy_dtype='float64' with format='png'.
        with self.assertRaises(ValueError):
            Clusters(algorithm="kmeans", n_clusters=4, format="png", npy_dtype="float64")
        with self.assertRaises(ValueError):
            Clusters(algorithm="kmeans", n_clusters=4, format="npy", npy_dtype="float16")

        train = _make_dataset("unsupervised", n_samples=16, n_features=6, seed=11)
        # Shifted transform split induces out-of-range pre-quantization values (>255 or <0).
        unseen = _make_dataset("unsupervised", n_samples=6, n_features=6, seed=22) * 3.0

        m_legacy = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4, random_seed=1)
        m_f64 = Clusters(
            problem="unsupervised",
            algorithm="kmeans",
            n_clusters=4,
            random_seed=1,
            format="both",
            npy_dtype="float64",
        )
        m_legacy.fit(train)
        m_f64.fit(train)

        out_legacy = self.root / "cl_f64_legacy_png"
        out_f64 = self.root / "cl_f64_both"
        m_legacy.transform(unseen, str(out_legacy))
        m_f64.transform(unseen, str(out_f64))

        manifest = pd.read_csv(out_f64 / "image_exports.csv")
        legacy_csv = pd.read_csv(out_legacy / "unsupervised.csv")
        for i, row in manifest.iterrows():
            f64_arr = load_image(out_f64 / row["npy"])
            dual_png = load_image(out_f64 / row["png"])
            leg_png = load_image(out_legacy / legacy_csv.loc[i, "images"])

            self.assertEqual(f64_arr.dtype, np.float64)
            self.assertEqual(f64_arr.shape, (2, 2))
            # Applying _to_uint8_safe to the pre-quantization float64 raster recovers the exact PNG.
            np.testing.assert_array_equal(Clusters._to_uint8_safe(f64_arr), leg_png)
            np.testing.assert_array_equal(dual_png, leg_png)

    def test_clusters_legacy_v140_pickle_without_npy_dtype_loads_cleanly(self):
        df = _make_dataset("classification", n_samples=16, n_features=6)
        m = Clusters(problem="classification", algorithm="kmeans", n_clusters=4, random_seed=1)
        m.fit(df)
        pkl_path = self.root / "clusters_legacy_v140.pkl"
        m.saveHyperparameters(str(pkl_path))
        with pkl_path.open("rb") as f:
            state = pickle.load(f)
        state.pop("npy_dtype", None)
        with pkl_path.open("wb") as f:
            pickle.dump(state, f)

        loaded = Clusters(problem="classification", algorithm="kmeans", n_clusters=4)
        loaded.loadHyperparameters(str(pkl_path))
        self.assertEqual(loaded.npy_dtype, "uint8")
        loaded.transform(df.iloc[:4], str(self.root / "cl_loaded_png"))
        loaded.format = "both"
        loaded.transform(df.iloc[:4], str(self.root / "cl_loaded_both"))
        self.assertTrue((self.root / "cl_loaded_both" / "image_exports.csv").is_file())


class SignaturePreservationAndNonTargetInventoryTests(unittest.TestCase):
    """Historical parameter positions, 5-encoder NPY/dual extension, and unsupported-subclass guard."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib r2 compat ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_historical_positional_parameter_order_preserved(self):
        # BIE: 6 historical positional params + keyword-only format='png'.
        bie_params = inspect.signature(BIE.__init__).parameters
        bie_pos = [
            name
            for name, p in bie_params.items()
            if name != "self"
            and p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        self.assertEqual(
            bie_pos, ["problem", "transformer", "verbose", "precision", "zoom", "correlated"]
        )
        self.assertEqual(bie_params["format"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(bie_params["format"].default, "png")

        # Clusters: 15 historical positional params + keyword-only format='png', npy_dtype='uint8'.
        cl_params = inspect.signature(Clusters.__init__).parameters
        cl_pos = [
            name
            for name, p in cl_params.items()
            if name != "self"
            and p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        self.assertEqual(
            cl_pos,
            [
                "problem",
                "normalize",
                "verbose",
                "algorithm",
                "n_clusters",
                "random_seed",
                "n_init",
                "max_iter",
                "algorithmMethod",
                "covariance_type",
                "ensamMethod",
                "bandwidth",
                "kernel",
                "metric",
                "RBFMethod",
            ],
        )
        self.assertEqual(cl_params["format"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(cl_params["format"].default, "png")
        self.assertEqual(cl_params["npy_dtype"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(cl_params["npy_dtype"].default, "uint8")

    def test_five_extended_encoders_native_and_png_to_npy_and_unsupported_subclass_reject(self):
        gray = np.array([[0.0, 0.5, 1.0], [1.0, 0.25, 0.0]], dtype=np.float64)
        binary = (gray > 0.4).astype(np.float64)
        rgb = np.stack([gray, gray[::-1], binary], axis=-1)
        q = np.rint(gray * 255.0).astype(np.uint8)
        color = np.stack([q, q[::-1], q], axis=-1)

        cases = [
            ("BarGraph", BarGraph(zoom=2), binary[..., None]),
            ("DistanceMatrix", DistanceMatrix(), gray),
            ("Combination", Combination(), rgb),
            ("FeatureWrap", FeatureWrap(), q.astype(int)),
            ("SuperTML", SuperTML(), Image.fromarray(color)),
        ]
        for name, model, raster in cases:
            with self.subTest(method=name):
                self.assertEqual(model.format, "png")
                self.assertTrue(model._supports_npy_export())
                self.assertTrue(model._supports_dual_export())

                # Legacy PNG writer still works and its PNG can be converted via png_to_npy.
                p = self.root / f"{name}.png"
                model._img_to_file(raster, str(p))
                actual = load_image(p)
                conv = png_to_npy(p, self.root / f"{name}.npy")
                np.testing.assert_array_equal(
                    load_image(conv, layout="HW" if actual.ndim == 2 else "HWC"),
                    actual,
                )

                # Invalid format string or non-str type is still rejected before fit.
                for bad_fmt, exc_type in (("bmp", ValueError), (123, TypeError)):
                    model.format = bad_fmt
                    with patch.object(
                        model, "_fitAlg", side_effect=AssertionError("fit on invalid format")
                    ):
                        with self.assertRaises(exc_type):
                            model.fit_transform(
                                _make_dataset("classification", n_samples=6, n_features=4),
                                str(self.root / f"reject_invalid_{name}_{bad_fmt}"),
                            )
                    model.format = "png"

        # A custom AbstractImageMethod subclass without native NPY/dual opt-in must still
        # be rejected cleanly in __init__ and before fit on format mutation.
        class _UnsupportedCustomEncoder(AbstractImageMethod):
            def __init__(self, problem=None, verbose=None, *, format="png"):
                super().__init__(problem=problem, verbose=verbose, format=format)

            def _fitAlg(self, x, y):
                return self

            def _transformAlg(self, x, y):
                return None

            def _img_to_file(self, image_matrix, file):
                raise AssertionError("should not write")

        for unsupported_fmt in ("npy", "both"):
            with self.assertRaises(ValueError):
                _UnsupportedCustomEncoder(format=unsupported_fmt)

        ctrl = _UnsupportedCustomEncoder()
        self.assertEqual(ctrl.format, "png")
        self.assertFalse(ctrl._supports_npy_export())
        self.assertFalse(ctrl._supports_dual_export())
        for unsupported_fmt in ("npy", "both"):
            ctrl.format = unsupported_fmt
            with patch.object(
                ctrl, "_fitAlg", side_effect=AssertionError("fit on unsupported subclass")
            ):
                with self.assertRaises(ValueError):
                    ctrl.fit_transform(
                        _make_dataset("classification", n_samples=6, n_features=4),
                        str(self.root / f"reject_custom_{unsupported_fmt}"),
                    )


if __name__ == "__main__":
    unittest.main()
