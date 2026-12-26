"""Focused test suite for TINTOlib 1.4.2 CLIP-01 (MappingMethod fixed-scale PNG
clipping) and BAR-RANGE-01 (BarGraph & Combination geometric bar clipping).

All datasets are minimal deterministic synthetic tables (4-6 samples, 4-12
features, zero external/real/TEST datasets, zero MPI).
"""

import copy
import inspect
import io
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
from PIL import Image
from sklearn.preprocessing import MinMaxScaler, StandardScaler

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
from TINTOlib.utils.relocate import _OMITTED_RELOCATE
from TINTOlib.tinto import TINTO
from TINTOlib.utils.LogScaler import LogScaler
from TINTOlib.utils import image_io


_INLINE_FIXTURES = {
    "synth_fotomics_train_6x6.csv": (
        "f0,f1,f2,f3,f4,f5,target\n"
        "0.0,0.05,0.4,0.6,0.8,1.0,0\n"
        "1.0,0.0,0.2,0.8,0.4,0.6,1\n"
        "0.4,1.0,0.0,0.2,1.0,0.0,0\n"
        "0.6,0.4,1.0,0.0,0.2,0.8,1\n"
        "0.2,0.8,0.6,1.0,0.0,0.4,0\n"
        "0.8,0.6,0.8,0.4,0.6,0.2,1\n"
    ),
    "synth_holdout_train_6x6.csv": (
        "f0,f1,f2,f3,f4,f5,target\n"
        "0.0,0.2,0.4,0.6,0.8,1.0,0\n"
        "1.0,0.0,0.2,0.8,0.4,0.6,1\n"
        "0.4,1.0,0.0,0.2,1.0,0.0,0\n"
        "0.6,0.4,1.0,0.0,0.2,0.8,1\n"
        "0.2,0.8,0.6,1.0,0.0,0.4,0\n"
        "0.8,0.6,0.8,0.4,0.6,0.2,1\n"
    ),
    "synth_holdout_shift_6x6.csv": (
        "f0,f1,f2,f3,f4,f5,target\n"
        "0.5,0.1,0.2,0.3,0.4,0.6,0\n"
        "0.5,0.0,0.25,0.75,1.0,0.4,1\n"
        "-0.5,0.0,0.5,1.0,1.6,0.25,0\n"
        "-0.8,1.4,-0.2,1.9,0.5,0.0,1\n"
    ),
    "synth_subrange_6x6.csv": (
        "f0,f1,f2,f3,f4,f5,target\n"
        "0.20,0.05,0.10,0.15,0.25,0.00,1.5\n"
        "0.20,-2.00,0.50,1.00,5.00,0.10,2.5\n"
        "0.15,0.22,0.08,0.18,0.12,0.24,3.5\n"
        "0.00,0.30,0.10,0.40,0.20,0.50,4.5\n"
    ),
    "synth_unscaled_4x4.csv": (
        "f0,f1,f2,f3\n"
        "-1.5,0.0,0.5,1.0\n"
        "0.5,2.5,-0.5,1.5\n"
        "-2.5,0.25,3.5,0.75\n"
        "0.0,0.5,1.0,0.25\n"
    ),
    "synth_bar_extrema_6f.csv": (
        "b0,b1,b2,b3,b4,b5,target\n"
        "-0.6,0.75,1.5,0.0,1.0,0.25,0\n"
        "0.0,0.25,0.5,0.75,1.0,0.5,1\n"
        "-1.25,-0.01,1.01,2.5,0.5,0.99,0\n"
        "0.24,0.26,0.49,0.51,0.74,0.76,1\n"
    ),
}


def _load_fixture_df(name: str) -> pd.DataFrame:
    """Load deterministic synthetic CSV from CLIP01_FIXTURES_DIR if set, else inline."""
    fixtures_dir = os.environ.get("CLIP01_FIXTURES_DIR")
    if fixtures_dir:
        path = Path(fixtures_dir) / name
        raw = path.read_text(encoding="utf-8")
        if raw != _INLINE_FIXTURES[name]:
            raise AssertionError(f"Fixture {name} content mismatch vs frozen inline copy")
        return pd.read_csv(path)
    return pd.read_csv(io.StringIO(_INLINE_FIXTURES[name]))


def _decode_png(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im)


def _render_matplotlib_oracle(
    raster: np.ndarray,
    tmp_path: Path,
    *,
    cmap,
    bounds=None,
) -> np.ndarray:
    if bounds is None:
        plt.imsave(tmp_path, raster, cmap=cmap, format="png")
    else:
        lo, hi = bounds
        clipped = np.clip(np.asarray(raster, dtype=np.float64), lo, hi)
        plt.imsave(tmp_path, clipped, cmap=cmap, format="png", vmin=lo, vmax=hi)
    return _decode_png(tmp_path)


def _bar_geometric_oracle(
    sample: np.ndarray,
    *,
    pixel_width: int,
    gap: int,
    zoom: int = 1,
    clip_bars: bool = True,
) -> np.ndarray:
    """Independent analytic BarGraph/Combination-G uint8 {0, 255} oracle."""
    n_columns = len(sample)
    image_size = pixel_width * n_columns + (n_columns + 1) * gap
    top_padding = pixel_width
    bottom_padding = pixel_width
    max_bar_height = image_size - (bottom_padding + top_padding)
    step_column = gap + pixel_width
    canvas = np.zeros((image_size, image_size), dtype=np.uint8)
    arr = np.array(sample, copy=True)
    if clip_bars:
        if max_bar_height > 0:
            lo = arr.dtype.type(0.0) if arr.dtype.kind == "f" else arr.dtype.type(0)
            hi = arr.dtype.type(1.0) if arr.dtype.kind == "f" else arr.dtype.type(1)
            clipped = np.clip(arr, lo, hi)
            heights = np.floor(clipped * max_bar_height).astype(np.int64)
            for j, h in enumerate(heights):
                if h > 0:
                    c0 = gap + step_column * j
                    canvas[top_padding : top_padding + int(h), c0 : c0 + pixel_width] = 255
    else:
        heights = np.floor(arr * max_bar_height).astype(np.int64)
        for j, h in enumerate(heights):
            c0 = gap + step_column * j
            canvas[top_padding : top_padding + int(h), c0 : c0 + pixel_width] = 255
    if zoom != 1:
        canvas = np.repeat(np.repeat(canvas, zoom, axis=0), zoom, axis=1)
    return canvas


class _CustomMinMaxSubclass(MinMaxScaler):
    """Subclass of MinMaxScaler; must NOT trigger automatic D2 inference."""


class _CustomLogSubclass(LogScaler):
    """Subclass of LogScaler; must NOT trigger automatic D2 inference."""


class _InjectNonFiniteTransformer:
    """Deterministic scaler that injects NaN or Inf on a chosen row after tabular load."""

    def __init__(self, *, row_idx: int, col_idx: int, value: float):
        self.row_idx = row_idx
        self.col_idx = col_idx
        self.value = value

    def fit_transform(self, X, y=None):
        return self.transform(X, y)

    def transform(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64).copy()
        if arr.shape[0] > self.row_idx and arr.shape[1] > self.col_idx:
            arr[self.row_idx, self.col_idx] = self.value
        return arr


class TestClip01BarRange01(unittest.TestCase):
    """Focused CLIP-01 and BAR-RANGE-01 verification suite (11 isolated test groups)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tintolib_clip01_")
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # CLIP-01-T01
    # ------------------------------------------------------------------
    def test_clip_01_t01_bounds_extremes_and_autoscale_elimination(self):
        train_df = _load_fixture_df("synth_holdout_train_6x6.csv")
        holdout_df = _load_fixture_df("synth_holdout_shift_6x6.csv")

        # 1. Public fit_transform with png_clip='auto', format='both'
        base_model = TINTO(
            problem="classification",
            pixels=20,
            blur=False,
            algorithm="PCA",
            random_seed=1,
            format="both",
            png_clip="auto", relocate=None,
        )
        out_ft = self.root / "t01_fit_transform"
        base_model.fit_transform(train_df, str(out_ft))
        self.assertTrue(base_model._fitted)
        self.assertTrue((out_ft / "image_exports.csv").is_file())
        self.assertTrue((out_ft / "classification.csv").is_file())
        self.assertTrue((out_ft / "features_positions.csv").is_file())

        # Helper-level non-mutation check for _write_native_png and _write_native_pair
        raw_arr = np.array([[-0.5, 0.5], [1.6, 0.0]], dtype=np.float64)
        raw_snapshot = raw_arr.copy()
        image_io._write_native_png(
            raw_arr, self.root / "helper_clip.png", cmap="binary", png_bounds=(0.0, 1.0)
        )
        np.testing.assert_array_equal(raw_arr, raw_snapshot)
        image_io._write_native_pair(
            raw_arr,
            self.root / "helper_pair.png",
            self.root / "helper_pair.npy",
            cmap="binary",
            png_bounds=(0.0, 1.0),
        )
        np.testing.assert_array_equal(raw_arr, raw_snapshot)
        np.testing.assert_array_equal(np.load(self.root / "helper_pair.npy"), raw_snapshot)

        # 2. Reuse frozen fitted state across 5 paired transform variants (zero refit)
        def _clone_for(fmt: str, clip_val):
            m = copy.deepcopy(base_model)
            m.format = fmt
            m.png_clip = clip_val
            return m

        m_default_png = TINTO(
            problem="classification", pixels=20, blur=False, algorithm="PCA", random_seed=1, relocate=None
        )
        # Copy fitted state onto freshly constructed default (omitted png_clip) instance
        for k, v in base_model.__dict__.items():
            if k not in ("format", "png_clip"):
                setattr(m_default_png, k, copy.deepcopy(v))
        self.assertIsNone(m_default_png.png_clip)
        self.assertNotIn("png_range", vars(m_default_png))

        m_explicit_false_png = _clone_for("png", None)
        m_both_false = _clone_for("both", None)
        m_both_true = _clone_for("both", "auto")
        m_png_true = _clone_for("png", "auto")

        out_def_png = self.root / "t01_default_png"
        out_exp_png = self.root / "t01_explicit_false_png"
        out_both_f = self.root / "t01_both_false"
        out_both_t = self.root / "t01_both_true"
        out_png_t = self.root / "t01_png_true"

        for m, folder in (
            (m_default_png, out_def_png),
            (m_explicit_false_png, out_exp_png),
            (m_both_false, out_both_f),
            (m_png_true, out_png_t),
        ):
            with patch.object(m, "_fitAlg", side_effect=AssertionError("unexpected refit")):
                m.transform(holdout_df, str(folder))

        # Spy on single rasterization / single _write_native_pair per sample in BOTH True
        orig_img_to_files = m_both_true._img_to_files
        orig_write_pair = image_io._write_native_pair
        img_to_files_calls = {"n": 0}
        write_pair_calls = {"n": 0}

        def _count_files(*args, **kwargs):
            img_to_files_calls["n"] += 1
            return orig_img_to_files(*args, **kwargs)

        def _count_pair(*args, **kwargs):
            write_pair_calls["n"] += 1
            return orig_write_pair(*args, **kwargs)

        with patch.object(m_both_true, "_fitAlg", side_effect=AssertionError("unexpected refit")), \
             patch.object(m_both_true, "_img_to_files", side_effect=_count_files), \
             patch.object(image_io, "_write_native_pair", side_effect=_count_pair):
            m_both_true.transform(holdout_df, str(out_both_t))

        self.assertEqual(img_to_files_calls["n"], len(holdout_df))
        self.assertEqual(write_pair_calls["n"], len(holdout_df))

        # 3. Verify CSV, manifest, and features_positions.csv schema & values
        man_f = pd.read_csv(out_both_f / "image_exports.csv")
        man_t = pd.read_csv(out_both_t / "image_exports.csv")
        pd.testing.assert_frame_equal(man_f, man_t)
        self.assertEqual(list(man_t.columns), ["sample_index", "png", "npy"])

        cls_f = pd.read_csv(out_both_f / "classification.csv")
        cls_t = pd.read_csv(out_both_t / "classification.csv")
        pd.testing.assert_frame_equal(cls_f, cls_t)

        fpos_f = pd.read_csv(out_both_f / "features_positions.csv")
        fpos_t = pd.read_csv(out_both_t / "features_positions.csv")
        pd.testing.assert_frame_equal(fpos_f, fpos_t)

        # Locate f0 coordinate and guarantee non-collision
        f0_rows = fpos_t[fpos_t["feature"] == "f0"]
        self.assertEqual(len(f0_rows), 1)
        r0 = int(f0_rows.iloc[0]["row"])
        c0 = int(f0_rows.iloc[0]["column"])
        same_cell = fpos_t[(fpos_t["row"] == r0) & (fpos_t["column"] == c0)]
        self.assertEqual(len(same_cell), 1, "f0 pixel must be free of feature collision")

        # 4. Inspect actual NPY rasters & compare all PNG outputs against oracles
        cls_def = pd.read_csv(out_def_png / "classification.csv")
        cls_exp = pd.read_csv(out_exp_png / "classification.csv")
        cls_pt = pd.read_csv(out_png_t / "classification.csv")

        npys = []
        pngs_false = []
        pngs_true = []
        for idx, row in man_t.iterrows():
            npy_f_path = out_both_f / row["npy"]
            npy_t_path = out_both_t / row["npy"]
            # Exact .npy file bytes & array equality between png_clip=None and 'auto'
            self.assertEqual(npy_f_path.read_bytes(), npy_t_path.read_bytes())
            arr_f = np.load(npy_f_path)
            arr_t = np.load(npy_t_path)
            self.assertEqual(arr_t.dtype, np.float64)
            np.testing.assert_array_equal(arr_f, arr_t)
            npys.append(arr_t)

            # Default omitted vs explicit False vs BOTH False vs legacy oracle
            p_def = _decode_png(out_def_png / cls_def.iloc[idx]["images"])
            p_exp = _decode_png(out_exp_png / cls_exp.iloc[idx]["images"])
            p_bf = _decode_png(out_both_f / row["png"])
            p_legacy_oracle = _render_matplotlib_oracle(
                arr_t, self.root / f"legacy_oracle_{idx}.png", cmap="binary", bounds=None
            )
            np.testing.assert_array_equal(p_def, p_exp)
            np.testing.assert_array_equal(p_def, p_bf)
            np.testing.assert_array_equal(p_def, p_legacy_oracle)
            pngs_false.append(p_bf)

            # PNG-only True vs BOTH True vs fixed-scale [0, 1] oracle
            p_pt = _decode_png(out_png_t / cls_pt.iloc[idx]["images"])
            p_bt = _decode_png(out_both_t / row["png"])
            p_clip_oracle = _render_matplotlib_oracle(
                arr_t, self.root / f"clip_oracle_{idx}.png", cmap="binary", bounds=(0.0, 1.0)
            )
            np.testing.assert_array_equal(p_pt, p_bt)
            np.testing.assert_array_equal(p_bt, p_clip_oracle)
            pngs_true.append(p_bt)

        # Verify actual raster preconditions on NPY matrices (not just tabular inputs)
        self.assertAlmostEqual(float(npys[0][r0, c0]), 0.5, places=12)
        self.assertAlmostEqual(float(npys[1][r0, c0]), 0.5, places=12)
        self.assertAlmostEqual(float(npys[0].min()), 0.0, places=12)
        self.assertAlmostEqual(float(npys[0].max()), 0.6, places=12)
        self.assertAlmostEqual(float(npys[1].min()), 0.0, places=12)
        self.assertAlmostEqual(float(npys[1].max()), 1.0, places=12)
        self.assertLess(float(npys[2].min()), 0.0)
        self.assertGreater(float(npys[2].max()), 1.0)
        self.assertTrue(np.any(npys[2] == 0.0))
        self.assertTrue(np.any(npys[2] == 1.0))
        self.assertLess(float(npys[3].min()), 0.0)
        self.assertGreater(float(npys[3].max()), 1.0)

        # Autoscale elimination proof at common pixel (r0, c0):
        # Legacy autoscale diverges; fixed-scale png_clip='auto' gives identical RGBA
        self.assertFalse(
            np.array_equal(pngs_false[0][r0, c0], pngs_false[1][r0, c0]),
            "Legacy autoscale must map 0.5 differently on [0,0.6] vs [0,1.0]",
        )
        np.testing.assert_array_equal(pngs_true[0][r0, c0], pngs_true[1][r0, c0])
        # Out-of-range sample 2 must render differently under fixed-scale clipping vs legacy
        self.assertFalse(np.array_equal(pngs_false[2], pngs_true[2]))

    # ------------------------------------------------------------------
    # CLIP-01-T02
    # ------------------------------------------------------------------
    def test_clip_01_t02_blur_collisions_zoom_and_cmap(self):
        train_df = _load_fixture_df("synth_holdout_train_6x6.csv")
        holdout_df = _load_fixture_df("synth_holdout_shift_6x6.csv")
        train_unsup = train_df.drop(columns=["target"])
        holdout_unsup = holdout_df.drop(columns=["target"])

        # A. TINTO blur=True (mean & maximum), zoom=2, custom cmap='plasma'
        for option in ("mean", "maximum"):
            m_fit = TINTO(
                problem="classification",
                pixels=12,
                blur=True,
                submatrix=True,
                option=option,
                zoom=2,
                cmap="plasma",
                format="both",
                random_seed=1, relocate=None,
            )
            m_fit.fit(train_df)

            m_f = copy.deepcopy(m_fit)
            m_f.png_clip = None
            m_t = copy.deepcopy(m_fit)
            m_t.png_clip = "auto"

            out_f = self.root / f"t02_tinto_{option}_f"
            out_t = self.root / f"t02_tinto_{option}_t"
            with patch.object(m_f, "_fitAlg", side_effect=AssertionError("unexpected refit")):
                m_f.transform(holdout_df, str(out_f))
            with patch.object(m_t, "_fitAlg", side_effect=AssertionError("unexpected refit")):
                m_t.transform(holdout_df, str(out_t))

            man = pd.read_csv(out_t / "image_exports.csv")
            for idx, row in man.iterrows():
                self.assertEqual(
                    (out_f / row["npy"]).read_bytes(), (out_t / row["npy"]).read_bytes()
                )
                npy = np.load(out_t / row["npy"])
                self.assertEqual(npy.shape, (24, 24))  # zoom=2 applied exactly once
                png_t = _decode_png(out_t / row["png"])
                self.assertEqual(png_t.shape[:2], (24, 24))
                oracle = _render_matplotlib_oracle(
                    npy,
                    self.root / f"t02_tinto_{option}_oracle_{idx}.png",
                    cmap="plasma",
                    bounds=(0.0, 1.0),
                )
                np.testing.assert_array_equal(png_t, oracle)
            # Confirm blur actually populated neighborhood pixels (> 6 feature pixels)
            self.assertGreater(int(np.count_nonzero(np.load(out_t / man.iloc[1]["npy"]))), 6 * 4)

        # B. DeepInsight unsupervised, image_dim=2 on 6 features (guaranteed collisions),
        #    avg & relevance groupings, zoom=2, custom cmap='coolwarm' and default 'gray'
        for group_method, cmap_name in (("avg", "coolwarm"), ("rev", "gray")):
            di_fit = DeepInsight(
                image_dim=2,
                problem="unsupervised",
                group_method=group_method,
                relocate=False,
                zoom=2,
                cmap=cmap_name,
                format="both",
                random_seed=1,
            )
            di_fit.fit(train_unsup)
            self.assertTrue(
                di_fit._duplicated(di_fit._features_positions),
                "image_dim=2 with 6 features must exercise genuine pixel collisions",
            )

            di_f = copy.deepcopy(di_fit)
            di_f.png_clip = None
            di_t = copy.deepcopy(di_fit)
            di_t.png_clip = "auto"

            # Append uniform out-of-range rows so exceedances are mathematically
            # guaranteed regardless of which features share a pixel under avg/relevance.
            di_eval = pd.concat(
                [
                    holdout_unsup,
                    pd.DataFrame(
                        [[-0.5] * 6, [1.8] * 6],
                        columns=holdout_unsup.columns,
                    ),
                ],
                ignore_index=True,
            )

            out_f = self.root / f"t02_di_{group_method}_f"
            out_t = self.root / f"t02_di_{group_method}_t"
            with patch.object(di_f, "_fitAlg", side_effect=AssertionError("unexpected refit")):
                di_f.transform(di_eval, str(out_f))
            with patch.object(di_t, "_fitAlg", side_effect=AssertionError("unexpected refit")):
                di_t.transform(di_eval, str(out_t))

            man = pd.read_csv(out_t / "image_exports.csv")
            saw_exceedance = False
            for idx, row in man.iterrows():
                self.assertEqual(
                    (out_f / row["npy"]).read_bytes(), (out_t / row["npy"]).read_bytes()
                )
                npy = np.load(out_t / row["npy"])
                self.assertEqual(npy.shape, (4, 4))  # zoom=2 applied exactly once
                if npy.min() < 0.0 or npy.max() > 1.0:
                    saw_exceedance = True
                png_t = _decode_png(out_t / row["png"])
                oracle = _render_matplotlib_oracle(
                    npy,
                    self.root / f"t02_di_{group_method}_oracle_{idx}.png",
                    cmap=cmap_name,
                    bounds=(0.0, 1.0),
                )
                np.testing.assert_array_equal(png_t, oracle)
            self.assertTrue(saw_exceedance, "Holdout DeepInsight NPY must contain real exceedances")

    # ------------------------------------------------------------------
    # CLIP-01-T03
    # ------------------------------------------------------------------
    def test_clip_01_t03_refined_transform_only_no_mpi(self):
        # Subcase A: transformer=None requires explicit png_clip=(0.0, 1.0) (D2)
        df_unsup = _load_fixture_df("synth_unscaled_4x4.csv")
        coords_2x2 = np.array([(0, 0), (0, 1), (1, 0), (1, 1)], dtype=int)

        def _build_refined_4f(fmt, clip):
            m = REFINED(
                problem="unsupervised",
                transformer=None,
                format=fmt,
                zoom=2,
                cmap="viridis",
                n_processors=2,
                png_clip=clip,
            )
            m.gene_names_MDS = list(range(4))
            m.coords_MDS = coords_2x2
            m.map_in_int_MDS = np.zeros((2, 2), dtype=int)
            m._build_features_mapping(df_unsup.columns, coords_2x2)
            m._fitted = True
            return m

        m_both_f = _build_refined_4f("both", None)
        m_both_t = _build_refined_4f("both", (0.0, 1.0))
        m_png_t = _build_refined_4f("png", (0.0, 1.0))

        out_bf = self.root / "t03_ref_bf"
        out_bt = self.root / "t03_ref_bt"
        out_pt = self.root / "t03_ref_pt"
        for m, folder in ((m_both_f, out_bf), (m_both_t, out_bt), (m_png_t, out_pt)):
            with patch.object(m, "_fitAlg", side_effect=AssertionError("MPI not permitted")):
                m.transform(df_unsup, str(folder))

        man = pd.read_csv(out_bt / "image_exports.csv")
        unsup_pt = pd.read_csv(out_pt / "unsupervised.csv")
        saw_below, saw_above = False, False
        for idx, row in man.iterrows():
            self.assertEqual(
                (out_bf / row["npy"]).read_bytes(), (out_bt / row["npy"]).read_bytes()
            )
            npy = np.load(out_bt / row["npy"])
            self.assertEqual(npy.shape, (4, 4))
            if npy.min() < 0.0:
                saw_below = True
            if npy.max() > 1.0:
                saw_above = True
            png_bt = _decode_png(out_bt / row["png"])
            png_pt = _decode_png(out_pt / unsup_pt.iloc[idx]["images"])
            oracle = _render_matplotlib_oracle(
                npy,
                self.root / f"t03_ref_a_oracle_{idx}.png",
                cmap="viridis",
                bounds=(0.0, 1.0),
            )
            np.testing.assert_array_equal(png_bt, png_pt)
            np.testing.assert_array_equal(png_bt, oracle)
        self.assertTrue(saw_below and saw_above)

        # Subcase B: automatic D2 inference using exact MinMaxScaler fitted ONLY on TRAIN
        train_df = _load_fixture_df("synth_holdout_train_6x6.csv")
        holdout_df = _load_fixture_df("synth_holdout_shift_6x6.csv")
        scaler = MinMaxScaler()
        scaler.fit(train_df.drop(columns=["target"]))
        coords_3x3 = np.array([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], dtype=int)

        m_auto = REFINED(
            problem="classification",
            transformer=scaler,
            format="both",
            zoom=1,
            cmap="viridis",
            n_processors=2,
            png_clip="auto",
        )
        self.assertEqual(m_auto._resolve_png_bounds(), (0.0, 1.0))
        m_auto.gene_names_MDS = list(range(6))
        m_auto.coords_MDS = coords_3x3
        m_auto.map_in_int_MDS = np.zeros((3, 3), dtype=int)
        m_auto._build_features_mapping(train_df.drop(columns=["target"]).columns, coords_3x3)
        m_auto._fitted = True

        out_auto = self.root / "t03_ref_auto"
        with patch.object(m_auto, "_fitAlg", side_effect=AssertionError("MPI not permitted")):
            m_auto.transform(holdout_df, str(out_auto))

        man_auto = pd.read_csv(out_auto / "image_exports.csv")
        npy2 = np.load(out_auto / man_auto.iloc[2]["npy"])
        self.assertLess(float(npy2.min()), 0.0)
        self.assertGreater(float(npy2.max()), 1.0)
        oracle2 = _render_matplotlib_oracle(
            npy2, self.root / "t03_ref_b_oracle.png", cmap="viridis", bounds=(0.0, 1.0)
        )
        np.testing.assert_array_equal(_decode_png(out_auto / man_auto.iloc[2]["png"]), oracle2)

    # ------------------------------------------------------------------
    # CLIP-01-T04
    # ------------------------------------------------------------------
    def test_clip_01_t04_fotomics_logscaler_and_igtd_255(self):
        fot_train_df = _load_fixture_df("synth_fotomics_train_6x6.csv")
        igtd_train_df = _load_fixture_df("synth_holdout_train_6x6.csv")
        subrange_df = _load_fixture_df("synth_subrange_6x6.csv")
        shift_df = _load_fixture_df("synth_holdout_shift_6x6.csv")

        # A. Fotomics default LogScaler (regression, sub-range [0, 0.35], avg & relevance)
        for group_method in ("avg", "rev"):
            fot_fit = Fotomics(
                image_dim=2,
                problem="regression",
                group_method=group_method,
                relocate=False,
                format="both",
                random_seed=1,
            )
            fot_fit.fit(fot_train_df)
            self.assertIs(type(fot_fit.transformer), LogScaler)
            self.assertTrue(
                fot_fit._duplicated(fot_fit._features_positions),
                "image_dim=2 with 6 features must exercise genuine pixel collisions",
            )

            fot_f = copy.deepcopy(fot_fit)
            fot_f.png_clip = None
            fot_t = copy.deepcopy(fot_fit)
            fot_t.png_clip = "auto"
            self.assertEqual(fot_t._resolve_png_bounds(), (0.0, 1.0))

            out_f = self.root / f"t04_fot_{group_method}_f"
            out_t = self.root / f"t04_fot_{group_method}_t"
            with patch.object(fot_f, "_fitAlg", side_effect=AssertionError("unexpected refit")):
                fot_f.transform(subrange_df, str(out_f))
            with patch.object(fot_t, "_fitAlg", side_effect=AssertionError("unexpected refit")):
                fot_t.transform(subrange_df, str(out_t))

            man = pd.read_csv(out_t / "image_exports.csv")
            npy0 = np.load(out_t / man.iloc[0]["npy"])
            # Explicit oracle prechecks: Row 0 LogScaler values lie strictly in [0.0, 0.35] and non-constant
            self.assertGreaterEqual(float(npy0.min()), 0.0)
            self.assertLessEqual(float(npy0.max()), 0.35)
            self.assertGreater(float(npy0.max()), float(npy0.min()))
            # Row 1 demonstrates LogScaler upstream saturation stays within [0.0, 1.0]
            npy1 = np.load(out_t / man.iloc[1]["npy"])
            self.assertGreaterEqual(float(npy1.min()), 0.0)
            self.assertLessEqual(float(npy1.max()), 1.0)

            # Under png_clip=None, Row 0 autoscales max to 255; under True, stays dark gray
            png0_f = _decode_png(out_f / man.iloc[0]["png"])
            png0_t = _decode_png(out_t / man.iloc[0]["png"])
            self.assertEqual(int(png0_f[..., :3].max()), 255)
            self.assertLess(int(png0_t[..., :3].max()), 100)
            for idx, row in man.iterrows():
                self.assertEqual(
                    (out_f / row["npy"]).read_bytes(), (out_t / row["npy"]).read_bytes()
                )
                oracle = _render_matplotlib_oracle(
                    np.load(out_t / row["npy"]),
                    self.root / f"t04_fot_{group_method}_oracle_{idx}.png",
                    cmap="gray",
                    bounds=(0.0, 1.0),
                )
                np.testing.assert_array_equal(_decode_png(out_t / row["png"]), oracle)

        # B. Fotomics non-unit MinMaxScaler(feature_range=(0.5, 2.0)) with background 0.0 outside range
        #    relocate=True on image_dim=4 (16 cells >= 6 features) guarantees distinct pixels.
        fot_nonunit = Fotomics(
            image_dim=4,
            problem="classification",
            transformer=MinMaxScaler(feature_range=(0.5, 2.0)),
            relocate=True,
            format="both",
            png_clip="auto",
            random_seed=1,
        )
        self.assertEqual(fot_nonunit._resolve_png_bounds(), (0.5, 2.0))
        fot_nonunit.fit(fot_train_df)
        out_nu = self.root / "t04_fot_nonunit"
        with patch.object(fot_nonunit, "_fitAlg", side_effect=AssertionError("unexpected refit")):
            fot_nonunit.transform(shift_df, str(out_nu))
        man_nu = pd.read_csv(out_nu / "image_exports.csv")
        npy_nu2 = np.load(out_nu / man_nu.iloc[2]["npy"])
        # Explicit prechecks: unassigned background 0.0 < 0.5, negative feature < 0.5, and shifted holdout > 2.0
        self.assertTrue(np.any(npy_nu2 == 0.0))
        self.assertLess(float(npy_nu2.min()), 0.5)
        self.assertGreater(float(npy_nu2.max()), 2.0)
        oracle_nu2 = _render_matplotlib_oracle(
            npy_nu2, self.root / "t04_fot_nonunit_oracle.png", cmap="gray", bounds=(0.5, 2.0)
        )
        np.testing.assert_array_equal(_decode_png(out_nu / man_nu.iloc[2]["png"]), oracle_nu2)

        # C. IGTD nominal [0, 255] inverted gray polarity & inductive TRAIN-bound scaling (Phase I)
        igtd_fit = IGTD(
            problem="regression",
            transformer=StandardScaler(),  # IGTD infers (0.0, 255.0) regardless of scaler (D2)
            scale=[3, 3],
            fea_dist_method="Euclidean",
            max_step=20,
            val_step=10,
            format="both",
            png_clip="auto",
            random_seed=1,
        )
        self.assertEqual(igtd_fit._resolve_png_bounds(), (0.0, 255.0))
        igtd_fit.fit(igtd_train_df)

        igtd_f = copy.deepcopy(igtd_fit)
        igtd_f.png_clip = None
        igtd_t = copy.deepcopy(igtd_fit)
        igtd_t.png_clip = "auto"

        out_ig_f = self.root / "t04_igtd_f"
        out_ig_t = self.root / "t04_igtd_t"
        with patch.object(igtd_f, "_fitAlg", side_effect=AssertionError("unexpected refit")):
            igtd_f.transform(subrange_df, str(out_ig_f))
        with patch.object(igtd_t, "_fitAlg", side_effect=AssertionError("unexpected refit")):
            igtd_t.transform(subrange_df, str(out_ig_t))

        man_ig = pd.read_csv(out_ig_t / "image_exports.csv")
        npy_ig0 = np.load(out_ig_t / man_ig.iloc[0]["npy"])
        # TRAIN-bound scaled Row 0 sits well above 0 (narrow sub-band) with padded cells at 255;
        # verify against independent TRAIN-bound oracle and confirm Row 1 keeps unclipped extrema
        train_z = igtd_fit.transformer.transform(igtd_train_df.iloc[:, :-1])
        train_lo, train_hi = float(train_z.min()), float(train_z.max())
        self.assertEqual(igtd_fit.intensity_bounds_, (train_lo, train_hi))
        sub_z = igtd_fit.transformer.transform(subrange_df.iloc[:, :-1])
        perm = igtd_fit.index[igtd_fit.min_id, :].astype(int)
        expected_ig0 = np.full((3, 3), 255.0, dtype=np.float64)
        expected_ig0[igtd_fit.coordinate] = 255.0 - (sub_z[0, perm] - train_lo) / (train_hi - train_lo) * 255.0
        np.testing.assert_allclose(npy_ig0, expected_ig0, rtol=0.0, atol=1e-12)
        self.assertGreater(float(npy_ig0.min()), 50.0)
        self.assertAlmostEqual(float(npy_ig0.max()), 255.0, places=12)
        npy_ig1 = np.load(out_ig_t / man_ig.iloc[1]["npy"])
        self.assertLess(float(npy_ig1.min()), 0.0)
        self.assertGreater(float(npy_ig1.max()), 255.0)

        png_ig0_f = _decode_png(out_ig_f / man_ig.iloc[0]["png"])
        png_ig0_t = _decode_png(out_ig_t / man_ig.iloc[0]["png"])
        # Explicit png_clip=None autoscales Row 0 min down to black (0); fixed [0, 255] preserves gray
        self.assertEqual(int(png_ig0_f[..., :3].min()), 0)
        self.assertGreater(int(png_ig0_t[..., :3].min()), 50)

        for idx, row in man_ig.iterrows():
            self.assertEqual(
                (out_ig_f / row["npy"]).read_bytes(), (out_ig_t / row["npy"]).read_bytes()
            )
            oracle_ig = _render_matplotlib_oracle(
                np.load(out_ig_t / row["npy"]),
                self.root / f"t04_igtd_oracle_{idx}.png",
                cmap="gray",
                bounds=(0.0, 255.0),
            )
            np.testing.assert_array_equal(_decode_png(out_ig_t / row["png"]), oracle_ig)

    # ------------------------------------------------------------------
    # CLIP-01-T05
    # ------------------------------------------------------------------
    def test_clip_01_t05_validation_custom_scaler_and_npy_guard(self):
        # 1. D1: png_clip='auto' + format='npy' forbidden across all 5 MappingMethod encoders
        for factory in (
            lambda: TINTO(format="npy", png_clip="auto", relocate=None),
            lambda: IGTD(format="npy", png_clip="auto"),
            lambda: REFINED(format="npy", n_processors=2, png_clip="auto"),
            lambda: DeepInsight(image_dim=4, format="npy", png_clip="auto", relocate=None),
            lambda: Fotomics(image_dim=4, format="npy", png_clip="auto", relocate=None),
        ):
            with self.assertRaises(ValueError):
                factory()

        # 2. D3: the former png_range keyword is rejected by the signature
        with self.assertRaises(TypeError):
            TINTO(png_range=(0.0, 1.0), relocate=None)
        with self.assertRaises(TypeError):
            IGTD(png_range=(0.0, 255.0))

        # 3. png_clip accepts only None, 'auto' or a tuple
        for bad_type in (0, 1, True, False, np.bool_(True), np.bool_(False)):
            with self.assertRaises(TypeError):
                TINTO(png_clip=bad_type, relocate=None)
        with self.assertRaises(ValueError):
            TINTO(png_clip="true", relocate=None)

        # 4. Invalid png_clip bounds errors (preserve RasterScale.from_bounds error types)
        for bad_type_range in ((True, 1.0), (0.0, False), ("0", "1"), (None, 1.0)):
            with self.assertRaises(TypeError):
                TINTO(png_clip=bad_type_range, relocate=None)
        for bad_val_range in (
            (1.0, 1.0),
            (2.0, 1.0),
            (float("nan"), 1.0),
            (0.0, float("inf")),
            (-float("inf"), 1.0),
            (-1e308, 1e308),  # infinite width (b - a == inf)
            (0.0,),
            (0.0, 0.5, 1.0),
            "0,1",
        ):
            with self.assertRaises(ValueError):
                TINTO(png_clip=bad_val_range, relocate=None)

        # 5. D2 exact type check (no isinstance inference for custom subclasses)
        for unknown_tr in (None, StandardScaler(), _CustomMinMaxSubclass(), _CustomLogSubclass()):
            with self.assertRaises(ValueError):
                TINTO(transformer=unknown_tr, png_clip="auto", relocate=None)
            with self.assertRaises(ValueError):
                DeepInsight(image_dim=4, transformer=unknown_tr, png_clip="auto", relocate=None)
            with self.assertRaises(ValueError):
                Fotomics(image_dim=4, transformer=unknown_tr, png_clip="auto", relocate=None)
            with self.assertRaises(ValueError):
                REFINED(transformer=unknown_tr, n_processors=2, png_clip="auto")
            # IGTD always infers (0.0, 255.0) regardless of scaler
            ig = IGTD(transformer=unknown_tr, png_clip="auto")
            self.assertEqual(ig._resolve_png_bounds(), (0.0, 255.0))

        # 6. Explicit png_clip bounds work with unknown/custom scalers & canonicalizes to float tuple
        m_custom = TINTO(
            problem="unsupervised",
            pixels=8,
            blur=False,
            transformer=None,
            format="both",
            png_clip=(-2, 3),
            random_seed=1, relocate=None,
        )
        self.assertEqual(m_custom.png_clip, (-2.0, 3.0))
        self.assertIsInstance(m_custom.png_clip, tuple)
        self.assertIsInstance(m_custom.png_clip[0], float)

        df_unscaled = _load_fixture_df("synth_unscaled_4x4.csv")
        out_unscaled = self.root / "t05_unscaled_explicit"
        m_custom.fit_transform(df_unscaled, str(out_unscaled))
        man_u = pd.read_csv(out_unscaled / "image_exports.csv")
        npy2 = np.load(out_unscaled / man_u.iloc[2]["npy"])
        self.assertLess(float(npy2.min()), -2.0)
        self.assertGreater(float(npy2.max()), 3.0)
        oracle_u2 = _render_matplotlib_oracle(
            npy2, self.root / "t05_oracle.png", cmap="binary", bounds=(-2.0, 3.0)
        )
        np.testing.assert_array_equal(_decode_png(out_unscaled / man_u.iloc[2]["png"]), oracle_u2)

        # 7. Post-init mutated attributes fail BEFORE _fitAlg and BEFORE creating directory
        train_df = _load_fixture_df("synth_holdout_train_6x6.csv")
        for mutator, expected_exc in (
            (lambda m: setattr(m, "format", "npy"), ValueError),
            (lambda m: setattr(m, "transformer", StandardScaler()), ValueError),
            (lambda m: setattr(m, "png_clip", 1), TypeError),
            (lambda m: setattr(m, "png_clip", (5.0, 1.0)), ValueError),
        ):
            bad_m = TINTO(format="png", png_clip="auto", relocate=None)
            mutator(bad_m)
            target_dir = self.root / f"t05_must_not_exist_{expected_exc.__name__}_{id(bad_m)}"
            with patch.object(bad_m, "_fitAlg", side_effect=AssertionError("must not fit")):
                with self.assertRaises(expected_exc):
                    bad_m.fit_transform(train_df, str(target_dir))
            self.assertFalse(target_dir.exists())

        # Post-init mutation on an ALREADY fitted model fails before dir creation & keeps _fitted
        fitted_mut = copy.deepcopy(m_custom)
        fitted_mut.format = "npy"
        mut_dir = self.root / "t05_fitted_mut_dir"
        with self.assertRaises(ValueError):
            fitted_mut.transform(df_unscaled, str(mut_dir))
        self.assertFalse(mut_dir.exists())
        self.assertTrue(fitted_mut._fitted)

        # 8. Signature inspection: positional params preserved; kw-only png_clip plus the admitted relocation options
        expected_positional = {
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
        for cls, pos_names in expected_positional.items():
            sig = inspect.signature(cls.__init__)
            pos = [
                p.name for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY)
            ]
            kw = [
                p.name for p in sig.parameters.values()
                if p.kind == inspect.Parameter.KEYWORD_ONLY
            ]
            self.assertEqual(pos, pos_names, f"Positional drift in {cls.__name__}")
            expected_kw = (
                ["png_clip", "relocate", "relocate_metric", "image_size"]
                if cls is TINTO
                else ["png_clip", "relocate_metric"]
                if cls is ParamImageMethod
                else ["png_clip"]
                if cls is MappingMethod
                else ["png_clip", "relocate_metric", "image_size"]
                if cls in (DeepInsight, Fotomics)
                else ["png_clip", "image_size"]
            ) + ["png_channels", "target"]
            self.assertEqual(kw, expected_kw, f"Keyword-only drift in {cls.__name__}")
            if cls is IGTD:
                # Phase I: IGTD uses a private non-persisted sentinel default for png_clip
                # resolving to 'auto' on png/both and None on npy; explicit None disables clipping.
                default_val = sig.parameters["png_clip"].default
                self.assertIsNotNone(default_val)
                self.assertIs(type(default_val), object)
                self.assertEqual(IGTD(format="png").png_clip, "auto")
                self.assertEqual(IGTD(format="both").png_clip, "auto")
                self.assertIsNone(IGTD(format="npy").png_clip)
                self.assertIsNone(IGTD(format="png", png_clip=None).png_clip)
                self.assertIsNone(IGTD(format="both", png_clip=None).png_clip)
            else:
                self.assertIsNone(sig.parameters["png_clip"].default)
            self.assertNotIn("png_range", sig.parameters)
            if cls is TINTO:
                self.assertIs(sig.parameters["relocate"].default, _OMITTED_RELOCATE)

    # ------------------------------------------------------------------
    # CLIP-01-T06
    # ------------------------------------------------------------------
    def test_clip_01_t06_nonfinite_rejection_and_both_rollback(self):
        train_df = _load_fixture_df("synth_holdout_train_6x6.csv")
        holdout_df = _load_fixture_df("synth_holdout_shift_6x6.csv")

        base_fit = TINTO(
            problem="classification",
            pixels=10,
            blur=False,
            format="both",
            png_clip=(0.0, 1.0),
            random_seed=1, relocate=None,
        )
        base_fit.fit(train_df)

        # A. Non-finite rejection at writer boundary (NaN & +Inf injected post-load)
        for bad_val, tag in ((float("nan"), "nan"), (float("inf"), "inf")):
            # A1: PNG-only must NOT publish failing sample file
            m_png = copy.deepcopy(base_fit)
            m_png.format = "png"
            m_png.transformer = _InjectNonFiniteTransformer(row_idx=1, col_idx=0, value=bad_val)
            out_png = self.root / f"t06_png_{tag}"
            with self.assertRaises(ValueError):
                m_png.transform(holdout_df, str(out_png))
            # Sample 0 (target=0) succeeded; sample 1 (target=1) must NOT exist
            self.assertTrue((out_png / "00" / "000000.png").is_file())
            self.assertFalse((out_png / "01" / "000001.png").exists())
            self.assertTrue(m_png._fitted)

            # A2: BOTH fails on sample 1 after sample 0 published -> rollback cleans own files
            m_both = copy.deepcopy(base_fit)
            m_both.format = "both"
            m_both.transformer = _InjectNonFiniteTransformer(row_idx=1, col_idx=0, value=bad_val)
            out_both = self.root / f"t06_both_{tag}"
            with self.assertRaises(ValueError):
                m_both.transform(holdout_df, str(out_both))
            # Root created by this op is completely removed; features_positions.csv never existed
            self.assertFalse(out_both.exists())
            self.assertTrue(m_both._fitted)

        # B. Injected write error inside _atomic_group during clipped PNG branch
        sentinel = self.root / "foreign_sentinel.txt"
        sentinel.write_text("DO_NOT_TOUCH", encoding="utf-8")

        m_err = copy.deepcopy(base_fit)
        out_err = self.root / "t06_atomic_png_err"
        real_imsave = plt.imsave
        calls = {"n": 0, "saw_clipped_bounds": False}

        def _failing_clipped_imsave(fname, arr, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                self.assertIn("vmin", kwargs)
                self.assertIn("vmax", kwargs)
                calls["saw_clipped_bounds"] = True
                Path(fname).write_bytes(b"partial-png-bytes")
                raise OSError("simulated clipped png write failure")
            return real_imsave(fname, arr, *args, **kwargs)

        with patch("matplotlib.pyplot.imsave", side_effect=_failing_clipped_imsave):
            with self.assertRaisesRegex(OSError, "simulated clipped png write failure"):
                m_err.transform(holdout_df, str(out_err))

        self.assertTrue(calls["saw_clipped_bounds"])
        self.assertFalse(out_err.exists())
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "DO_NOT_TOUCH")
        self.assertEqual(list(self.root.glob(".tintolib-*.tmp")), [])
        self.assertTrue(m_err._fitted)

        # C. Failure AFTER features_positions.csv is created & registered (prove existence then cleanup)
        m_post = copy.deepcopy(base_fit)
        out_post = self.root / "t06_post_fpos_fail"
        fpos_seen = {"existed": False}

        def _fail_after_fpos(X_orig):
            fpos_path = out_post / "features_positions.csv"
            fpos_seen["existed"] = fpos_path.is_file()
            self.assertTrue(fpos_seen["existed"], "features_positions.csv must exist before failure")
            raise RuntimeError("simulated post-features-map failure")

        with patch.object(m_post, "_AbstractImageMethod__create_csv", side_effect=_fail_after_fpos):
            with self.assertRaisesRegex(RuntimeError, "simulated post-features-map failure"):
                m_post.transform(holdout_df, str(out_post))
        self.assertTrue(fpos_seen["existed"])
        self.assertFalse(out_post.exists())
        self.assertTrue(m_post._fitted)

        # D. Failed fit_transform at writer boundary (after _fitAlg + sample 0 published)
        #    must roll back sample 0 and leave _fitted == False
        m_ft_fail = TINTO(
            problem="classification",
            pixels=10,
            blur=False,
            format="both",
            png_clip=(0.0, 1.0),
            random_seed=1, relocate=None,
        )
        out_ft_fail = self.root / "t06_ft_fail"
        orig_ft_files = m_ft_fail._img_to_files
        ft_calls = {"n": 0}

        def _inject_nan_second_sample(mat, png_f, npy_f):
            ft_calls["n"] += 1
            if ft_calls["n"] == 2:
                bad_mat = np.array(mat, dtype=np.float64, copy=True)
                bad_mat[0, 0] = float("nan")
                return orig_ft_files(bad_mat, png_f, npy_f)
            return orig_ft_files(mat, png_f, npy_f)

        with patch.object(m_ft_fail, "_img_to_files", side_effect=_inject_nan_second_sample):
            with self.assertRaises(ValueError):
                m_ft_fail.fit_transform(train_df, str(out_ft_fail))
        self.assertEqual(ft_calls["n"], 2)
        self.assertFalse(m_ft_fail._fitted)
        self.assertFalse(out_ft_fail.exists())

    # ------------------------------------------------------------------
    # CLIP-01-T07
    # ------------------------------------------------------------------
    def test_clip_01_t07_persistence_legacy_and_roundtrip(self):
        train_df = _load_fixture_df("synth_holdout_train_6x6.csv")
        holdout_df = _load_fixture_df("synth_holdout_shift_6x6.csv")

        # Fit TINTO and save canonical roundtrip pickle
        tinto_orig = TINTO(
            problem="classification",
            pixels=12,
            blur=False,
            format="both",
            png_clip=(0, 2),  # canonicalized to (0.0, 2.0)
            random_seed=1, relocate=None,
        )
        self.assertEqual(tinto_orig.png_clip, (0.0, 2.0))
        tinto_orig.fit(train_df)
        pkl_new = self.root / "tinto_new.pkl"
        tinto_orig.saveHyperparameters(str(pkl_new))

        # 1. Single pickle.load call + faithful roundtrip on TINTO
        tinto_loaded = TINTO(format="png", png_clip=None, relocate=None)
        with patch.object(image_io.pickle, "load", wraps=pickle.load) as spy_load:
            tinto_loaded.loadHyperparameters(str(pkl_new))
            self.assertEqual(spy_load.call_count, 1)
        self.assertEqual(tinto_loaded.format, "both")
        self.assertEqual(tinto_loaded.png_clip, (0.0, 2.0))
        self.assertNotIn("png_range", vars(tinto_loaded))
        self.assertTrue(tinto_loaded._fitted)

        out_rt = self.root / "t07_tinto_rt"
        with patch.object(tinto_loaded, "_fitAlg", side_effect=AssertionError("unexpected refit")):
            tinto_loaded.transform(holdout_df, str(out_rt))
        man_rt = pd.read_csv(out_rt / "image_exports.csv")
        oracle_rt = _render_matplotlib_oracle(
            np.load(out_rt / man_rt.iloc[2]["npy"]),
            self.root / "t07_rt_oracle.png",
            cmap="binary",
            bounds=(0.0, 2.0),
        )
        np.testing.assert_array_equal(_decode_png(out_rt / man_rt.iloc[2]["png"]), oracle_rt)

        # Valid post-load override
        tinto_loaded.png_clip = (0.0, 1.5)
        out_ov = self.root / "t07_tinto_override"
        with patch.object(tinto_loaded, "_fitAlg", side_effect=AssertionError("unexpected refit")):
            tinto_loaded.transform(holdout_df, str(out_ov))
        man_ov = pd.read_csv(out_ov / "image_exports.csv")
        oracle_ov = _render_matplotlib_oracle(
            np.load(out_ov / man_ov.iloc[2]["npy"]),
            self.root / "t07_ov_oracle.png",
            cmap="binary",
            bounds=(0.0, 1.5),
        )
        np.testing.assert_array_equal(_decode_png(out_ov / man_ov.iloc[2]["png"]), oracle_ov)

        # 2. Legacy synthetic pickles (missing format & flags; and legacy format='npy' without flags)
        #    loaded into receiver initialized with format='both', png_clip=(0, 2)
        with open(pkl_new, "rb") as f:
            base_state = pickle.load(f)

        legacy_no_fmt = dict(base_state)
        for k in ("format", "png_clip", "png_range"):
            legacy_no_fmt.pop(k, None)
        pkl_legacy_no_fmt = self.root / "legacy_no_fmt.pkl"
        with open(pkl_legacy_no_fmt, "wb") as f:
            pickle.dump(legacy_no_fmt, f)

        recv1 = TINTO(format="both", png_clip=(0, 2), relocate=None)
        with patch.object(image_io.pickle, "load", wraps=pickle.load) as spy_load:
            recv1.loadHyperparameters(str(pkl_legacy_no_fmt))
            self.assertEqual(spy_load.call_count, 1)
        self.assertEqual(recv1.format, "png")
        self.assertIsNone(recv1.png_clip)
        self.assertNotIn("png_range", vars(recv1))

        legacy_npy = dict(legacy_no_fmt)
        legacy_npy["format"] = "npy"
        pkl_legacy_npy = self.root / "legacy_npy.pkl"
        with open(pkl_legacy_npy, "wb") as f:
            pickle.dump(legacy_npy, f)

        recv2 = TINTO(format="both", png_clip=(0, 2), relocate=None)
        recv2.loadHyperparameters(str(pkl_legacy_npy))
        self.assertEqual(recv2.format, "npy")
        self.assertIsNone(recv2.png_clip)
        self.assertNotIn("png_range", vars(recv2))

        # 3. A state with the earlier two fields and a list range canonicalizes on load
        uncanon = dict(base_state)
        uncanon.update(png_clip=True, png_range=[0, 3])
        pkl_uncanon = self.root / "uncanon.pkl"
        with open(pkl_uncanon, "wb") as f:
            pickle.dump(uncanon, f)
        recv_u = TINTO(relocate=None)
        recv_u.loadHyperparameters(str(pkl_uncanon))
        self.assertEqual(recv_u.png_clip, (0.0, 3.0))

        # 4. Corrupt / invalid pickles fail BEFORE mutating receiver
        invalid_payloads = [
            (["not", "a", "dict"], TypeError),
            ({**base_state, "format": "bmp"}, ValueError),
            ({**base_state, "format": "npy", "png_clip": True}, ValueError),
            ({**base_state, "png_clip": False, "png_range": (0.0, 1.0)}, ValueError),
            ({**base_state, "png_clip": "yes"}, ValueError),
            ({**base_state, "png_clip": True, "png_range": None, "transformer": StandardScaler()}, ValueError),
        ]
        for idx, (payload, exc_type) in enumerate(invalid_payloads):
            bad_pkl = self.root / f"invalid_{idx}.pkl"
            with open(bad_pkl, "wb") as f:
                pickle.dump(payload, f)
            guarded = TINTO(format="both", png_clip=(0.25, 1.75), relocate=None)
            guarded._sentinel_marker = "intact"
            with self.assertRaises(exc_type):
                guarded.loadHyperparameters(str(bad_pkl))
            self.assertEqual(guarded.format, "both")
            self.assertEqual(guarded.png_clip, (0.25, 1.75))
            self.assertFalse(guarded._fitted)
            self.assertEqual(guarded._sentinel_marker, "intact")

        # 5. Roundtrip on IGTD (shared MappingMethod persistence + (0, 255) nominal default)
        igtd_orig = IGTD(
            problem="classification",
            transformer=None,
            scale=[3, 3],
            fea_dist_method="Euclidean",
            max_step=15,
            val_step=5,
            format="both",
            png_clip="auto",
            random_seed=1,
        )
        igtd_orig.fit(train_df)
        pkl_igtd = self.root / "igtd_new.pkl"
        igtd_orig.saveHyperparameters(str(pkl_igtd))

        igtd_loaded = IGTD(format="png", png_clip=None)
        with patch.object(image_io.pickle, "load", wraps=pickle.load) as spy_load:
            igtd_loaded.loadHyperparameters(str(pkl_igtd))
            self.assertEqual(spy_load.call_count, 1)
        self.assertEqual(igtd_loaded.format, "both")
        self.assertEqual(igtd_loaded.png_clip, "auto")
        self.assertNotIn("png_range", vars(igtd_loaded))
        self.assertEqual(igtd_loaded._resolve_png_bounds(), (0.0, 255.0))
        out_ig_rt = self.root / "t07_igtd_rt"
        with patch.object(igtd_loaded, "_fitAlg", side_effect=AssertionError("unexpected refit")):
            igtd_loaded.transform(holdout_df, str(out_ig_rt))
        self.assertTrue((out_ig_rt / "image_exports.csv").is_file())

    # ------------------------------------------------------------------
    # BAR-01-T01
    # ------------------------------------------------------------------
    def test_bar_01_t01_bargraph_f01_neg_gt1_extrema_and_padding(self):
        df = _load_fixture_df("synth_bar_extrema_6f.csv")
        df_before = df.copy(deep=True)
        features = df.drop(columns=["target"]).to_numpy()

        # 1. Public fit_transform (clip_bars=True, format='both') + subsequent transform without refit
        bg_ft = BarGraph(
            problem="classification",
            transformer=None,
            pixel_width=1,
            gap=0,
            zoom=1,
            format="both",
            clip_bars=True,
        )
        out_ft = self.root / "bar01_fit_transform"
        bg_ft.fit_transform(df, str(out_ft))
        self.assertTrue(bg_ft._fitted)
        pd.testing.assert_frame_equal(df, df_before)

        out_tr = self.root / "bar01_transform_norefit"
        with patch.object(bg_ft, "_fitAlg", side_effect=AssertionError("unexpected refit")):
            bg_ft.transform(df, str(out_tr))
        pd.testing.assert_frame_equal(df, df_before)

        # 2. Legacy clip_bars=False reproduces exact F01 collision (d=6: -0.6 == 0.75 -> 3 rows)
        #    and overflow into bottom_padding (row 5) for 1.5
        bg_legacy = BarGraph(
            problem="classification",
            transformer=None,
            pixel_width=1,
            gap=0,
            zoom=1,
            format="both",
            clip_bars=False,
        )
        out_leg = self.root / "bar01_legacy"
        bg_legacy.fit_transform(df, str(out_leg))
        man_leg = pd.read_csv(out_leg / "image_exports.csv")
        leg0 = np.load(out_leg / man_leg.iloc[0]["npy"])
        np.testing.assert_array_equal(leg0[:, 0], leg0[:, 1])  # exact F01 collision (-0.6 vs 0.75)
        self.assertEqual(int(np.count_nonzero(leg0[:, 0] == 255)), 3)
        self.assertEqual(int(leg0[5, 2]), 255)  # legacy overflow into bottom_padding!

        # 3. clip_bars=True across all 3 formats (png, npy, both) vs independent analytic oracle
        out_png = self.root / "bar01_png"
        out_npy = self.root / "bar01_npy"
        BarGraph(problem="classification", transformer=None, format="png", clip_bars=True).fit_transform(
            df, str(out_png)
        )
        BarGraph(problem="classification", transformer=None, format="npy", clip_bars=True).fit_transform(
            df, str(out_npy)
        )

        man_t = pd.read_csv(out_tr / "image_exports.csv")
        cls_png = pd.read_csv(out_png / "classification.csv")
        cls_npy = pd.read_csv(out_npy / "classification.csv")
        for idx, row in man_t.iterrows():
            expected = _bar_geometric_oracle(features[idx], pixel_width=1, gap=0, zoom=1, clip_bars=True)
            both_npy = np.load(out_tr / row["npy"])
            both_png = _decode_png(out_tr / row["png"])
            only_png = _decode_png(out_png / cls_png.iloc[idx]["images"])
            only_npy = np.load(out_npy / cls_npy.iloc[idx]["images"])

            self.assertEqual(both_npy.dtype, np.uint8)
            np.testing.assert_array_equal(both_npy, expected)
            np.testing.assert_array_equal(both_png, expected)
            np.testing.assert_array_equal(only_png, expected)
            np.testing.assert_array_equal(only_npy, expected)
            # Top & bottom padding strictly zero
            self.assertEqual(int(both_npy[0, :].sum()), 0)
            self.assertEqual(int(both_npy[-1, :].sum()), 0)

        # Row 1 (all in-range [0, 1]): exact parity between clip_bars=False and clip_bars=True
        np.testing.assert_array_equal(
            np.load(out_leg / man_leg.iloc[1]["npy"]),
            np.load(out_tr / man_t.iloc[1]["npy"]),
        )

        # 4. zoom=2 with pixel_width=2, gap=1
        bg_z = BarGraph(
            problem="classification",
            transformer=None,
            pixel_width=2,
            gap=1,
            zoom=2,
            format="both",
            clip_bars=True,
        )
        out_z = self.root / "bar01_zoom2"
        bg_z.fit_transform(df, str(out_z))
        man_z = pd.read_csv(out_z / "image_exports.csv")
        expected_z0 = _bar_geometric_oracle(features[0], pixel_width=2, gap=1, zoom=2, clip_bars=True)
        np.testing.assert_array_equal(np.load(out_z / man_z.iloc[0]["npy"]), expected_z0)
        np.testing.assert_array_equal(_decode_png(out_z / man_z.iloc[0]["png"]), expected_z0)

        # 5. float32 boundary test: d=12 (max_bar_height=10), float32(0.7)*10 == 7.0 -> height 7
        #    (proves no unconditional float64 upcast, which would produce floor(6.99999988) == 6!)
        f32_vals = np.array(
            [[0.7, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0, 0.35]],
            dtype=np.float32,
        )
        df_f32 = pd.DataFrame(f32_vals, columns=[f"c{i}" for i in range(12)])
        out_f32_f = self.root / "bar01_f32_false"
        out_f32_t = self.root / "bar01_f32_true"
        BarGraph(problem="unsupervised", transformer=None, format="npy", clip_bars=False).fit_transform(
            df_f32, str(out_f32_f)
        )
        BarGraph(problem="unsupervised", transformer=None, format="npy", clip_bars=True).fit_transform(
            df_f32, str(out_f32_t)
        )
        arr_f32_f = np.load(out_f32_f / "images" / "000000.npy")
        arr_f32_t = np.load(out_f32_t / "images" / "000000.npy")
        np.testing.assert_array_equal(arr_f32_t, arr_f32_f)
        self.assertEqual(int(np.count_nonzero(arr_f32_t[:, 0] == 255)), 7)

        # 6. Degenerate valid geometry with max_bar_height <= 0 -> 0 lit pixels
        #    (Note: d=1, pw=1, gap=0 yields 1x1x1 squeezed to 0D by untouched legacy PIL helper)
        for n_cols, pw, gap, vals in (
            (1, 2, 0, [[-1.0], [0.5], [1.5]]),   # image_size=2, max_bar_height=-2
            (2, 1, 0, [[-0.6, 1.5]]),            # image_size=2, max_bar_height=0
            (1, 3, 1, [[-1.0], [1.5]]),          # image_size=5, top_pad=3, max_bar_height=-1
        ):
            df_deg = pd.DataFrame(vals, columns=[f"d{i}" for i in range(n_cols)])
            out_deg = self.root / f"bar01_deg_{n_cols}_{pw}_{gap}"
            BarGraph(
                problem="unsupervised",
                transformer=None,
                pixel_width=pw,
                gap=gap,
                format="both",
                clip_bars=True,
            ).fit_transform(df_deg, str(out_deg))
            man_deg = pd.read_csv(out_deg / "image_exports.csv")
            for _, r in man_deg.iterrows():
                self.assertEqual(int(np.load(out_deg / r["npy"]).sum()), 0)
                self.assertEqual(int(_decode_png(out_deg / r["png"]).sum()), 0)

        # 7. Focused unit controls for shared _compute_clipped_bar_heights (R1-F02)
        #    using independent integer expected outputs (no 4M-pixel image allocation).
        # 7a. float16 with H=2051 (float16(2051)==2052 ties-to-even; BarGraph d=3, pw=3, gap=512)
        f16_2051 = np.array([-0.5, 0.0, 0.5, 0.9995, 1.0, 1.5], dtype=np.float16)
        f16_2051_snap = f16_2051.copy()
        h_2051 = image_io._compute_clipped_bar_heights(f16_2051, 2051)
        np.testing.assert_array_equal(f16_2051, f16_2051_snap)
        self.assertEqual(h_2051.dtype, np.int64)
        self.assertTrue(np.all((h_2051 >= 0) & (h_2051 <= 2051)))
        np.testing.assert_array_equal(h_2051[[0, 1, 4, 5]], np.array([0, 0, 2051, 2051], dtype=np.int64))
        self.assertIn(int(h_2051[2]), (1025, 1026))
        self.assertLessEqual(int(h_2051[3]), 2051)

        # 7b. float16 with H=2049 (float16(2049)==2048; x>=1 must hit exact 2049, not 2048)
        f16_2049 = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float16)
        h_2049 = image_io._compute_clipped_bar_heights(f16_2049, 2049)
        np.testing.assert_array_equal(h_2049, np.array([0, 0, 2049, 2049], dtype=np.int64))

        # 7c. float16 with H=70000 (> finfo(float16).max == 65504; overflow fallback to safe int64)
        f16_huge = np.array([-0.1, 0.0, 0.5, 1.0, 1.2], dtype=np.float16)
        h_huge = image_io._compute_clipped_bar_heights(f16_huge, 70000)
        np.testing.assert_array_equal(h_huge, np.array([0, 0, 35000, 70000, 70000], dtype=np.int64))

        # 7d. Narrow integers (int8 with H=200 > 127; uint8 with H=300 > 255) without overflow
        i8_vec = np.array([-5, 0, 1, 5], dtype=np.int8)
        u8_vec = np.array([0, 1, 2, 255], dtype=np.uint8)
        np.testing.assert_array_equal(
            image_io._compute_clipped_bar_heights(i8_vec, 200),
            np.array([0, 0, 200, 200], dtype=np.int64),
        )
        np.testing.assert_array_equal(
            image_io._compute_clipped_bar_heights(u8_vec, 300),
            np.array([0, 300, 300, 300], dtype=np.int64),
        )

        # 7e. float32 threshold (0.7 * 10 == 7 in float32, independent literal 7)
        np.testing.assert_array_equal(
            image_io._compute_clipped_bar_heights(np.array([0.7], dtype=np.float32), 10),
            np.array([7], dtype=np.int64),
        )

        # 7f. H<=0 returns all zeros for finite inputs and still rejects NaN/Inf
        for h_deg in (0, -2):
            np.testing.assert_array_equal(
                image_io._compute_clipped_bar_heights(np.array([-0.5, 0.5, 1.5], dtype=np.float16), h_deg),
                np.array([0, 0, 0], dtype=np.int64),
            )
            with self.assertRaises(ValueError):
                image_io._compute_clipped_bar_heights(np.array([0.5, float("nan")], dtype=np.float32), h_deg)
            with self.assertRaises(ValueError):
                image_io._compute_clipped_bar_heights(np.array([0.5, float("inf")], dtype=np.float32), h_deg)

    # ------------------------------------------------------------------
    # BAR-01-T02
    # ------------------------------------------------------------------
    def test_bar_01_t02_combination_channel_g_isolation(self):
        df = _load_fixture_df("synth_bar_extrema_6f.csv")
        df_before = df.copy(deep=True)
        features = df.drop(columns=["target"]).to_numpy()

        # 1. Public fit_transform (regression, transformer=None, format='both', clip_bars=True)
        #    + subsequent transform without refit
        comb_t = Combination(
            problem="regression", transformer=None, zoom=1, format="both", clip_bars=True
        )
        out_ft = self.root / "bar02_ft"
        comb_t.fit_transform(df, str(out_ft))
        self.assertTrue(comb_t._fitted)
        pd.testing.assert_frame_equal(df, df_before)

        out_bt = self.root / "bar02_both_true"
        with patch.object(comb_t, "_fitAlg", side_effect=AssertionError("unexpected refit")):
            comb_t.transform(df, str(out_bt))
        pd.testing.assert_frame_equal(df, df_before)

        comb_f = Combination(
            problem="regression", transformer=None, zoom=1, format="both", clip_bars=False
        )
        out_bf = self.root / "bar02_both_false"
        comb_f.fit_transform(df, str(out_bf))

        out_png_t = self.root / "bar02_png_true"
        out_npy_t = self.root / "bar02_npy_true"
        Combination(problem="regression", transformer=None, format="png", clip_bars=True).fit_transform(
            df, str(out_png_t)
        )
        Combination(problem="regression", transformer=None, format="npy", clip_bars=True).fit_transform(
            df, str(out_npy_t)
        )

        man_f = pd.read_csv(out_bf / "image_exports.csv")
        man_t = pd.read_csv(out_bt / "image_exports.csv")
        reg_png = pd.read_csv(out_png_t / "regression.csv")
        reg_npy = pd.read_csv(out_npy_t / "regression.csv")

        for idx, row in man_t.iterrows():
            npy_f = np.load(out_bf / man_f.iloc[idx]["npy"])
            npy_t = np.load(out_bt / row["npy"])
            npy_only = np.load(out_npy_t / reg_npy.iloc[idx]["images"])
            png_bt = _decode_png(out_bt / row["png"])
            png_only = _decode_png(out_png_t / reg_png.iloc[idx]["images"])

            # R (ch 0) and B (ch 2) remain bit-identical float64 between clip_bars=False and True
            np.testing.assert_array_equal(npy_t[:, :, 0], npy_f[:, :, 0])
            np.testing.assert_array_equal(npy_t[:, :, 2], npy_f[:, :, 2])
            np.testing.assert_array_equal(npy_t, npy_only)
            np.testing.assert_array_equal(png_bt, png_only)

            # G (ch 1) matches independent analytic oracle
            g_expected_u8 = _bar_geometric_oracle(
                features[idx], pixel_width=1, gap=0, zoom=1, clip_bars=True
            )
            np.testing.assert_array_equal(npy_t[:, :, 1], (g_expected_u8 // 255).astype(np.float64))
            np.testing.assert_array_equal(png_bt[:, :, 1], g_expected_u8)

        # Confirm legacy F01 collision in Row 0 G channel vs fixed clip_bars=True
        npy_f0 = np.load(out_bf / man_f.iloc[0]["npy"])
        np.testing.assert_array_equal(npy_f0[:, 0, 1], npy_f0[:, 1, 1])
        self.assertEqual(float(npy_f0[5, 2, 1]), 1.0)
        # In-range Row 1: exact equality across all 3 channels between False and True
        np.testing.assert_array_equal(
            np.load(out_bf / man_f.iloc[1]["npy"]),
            np.load(out_bt / man_t.iloc[1]["npy"]),
        )

        # 2. Shifted MinMaxScaler + zoom=2
        train_df = _load_fixture_df("synth_holdout_train_6x6.csv")
        shift_df = _load_fixture_df("synth_holdout_shift_6x6.csv")
        c_fit_f = Combination(problem="classification", zoom=2, format="both", clip_bars=False)
        c_fit_f.fit(train_df)
        c_fit_t = copy.deepcopy(c_fit_f)
        c_fit_t.clip_bars = True

        out_sf = self.root / "bar02_shift_f"
        out_st = self.root / "bar02_shift_t"
        c_fit_f.transform(shift_df, str(out_sf))
        c_fit_t.transform(shift_df, str(out_st))
        man_st = pd.read_csv(out_st / "image_exports.csv")
        npy_sf2 = np.load(out_sf / man_st.iloc[2]["npy"])
        npy_st2 = np.load(out_st / man_st.iloc[2]["npy"])
        self.assertEqual(npy_st2.shape, (12, 12, 3))
        np.testing.assert_array_equal(npy_st2[:, :, 0], npy_sf2[:, :, 0])
        np.testing.assert_array_equal(npy_st2[:, :, 2], npy_sf2[:, :, 2])
        self.assertFalse(np.array_equal(npy_st2[:, :, 1], npy_sf2[:, :, 1]))

        # 3. float32 boundary test on Combination (d=12, max_bar_height=10, float32(0.7) -> height 7)
        f32_vals = np.array(
            [[0.7, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0, 0.35]],
            dtype=np.float32,
        )
        df_f32 = pd.DataFrame(f32_vals, columns=[f"c{i}" for i in range(12)])
        out_cf32_f = self.root / "bar02_f32_false"
        out_cf32_t = self.root / "bar02_f32_true"
        Combination(problem="unsupervised", transformer=None, format="npy", clip_bars=False).fit_transform(
            df_f32, str(out_cf32_f)
        )
        Combination(problem="unsupervised", transformer=None, format="npy", clip_bars=True).fit_transform(
            df_f32, str(out_cf32_t)
        )
        cf32_f = np.load(out_cf32_f / "images" / "000000.npy")
        cf32_t = np.load(out_cf32_t / "images" / "000000.npy")
        np.testing.assert_array_equal(cf32_t[:, :, 1], cf32_f[:, :, 1])
        self.assertEqual(int(np.count_nonzero(cf32_t[:, 0, 1] == 1.0)), 7)

        # 4. Degenerate d=2 non-constant (max_bar_height == 0) -> 0 lit pixels in G, finite R/B
        df_d2 = pd.DataFrame([[-0.6, 1.5]], columns=["x0", "x1"])
        out_d2 = self.root / "bar02_d2"
        Combination(problem="unsupervised", transformer=None, format="both", clip_bars=True).fit_transform(
            df_d2, str(out_d2)
        )
        d2_npy = np.load(out_d2 / "npy" / "images" / "000000.npy")
        d2_png = _decode_png(out_d2 / "png" / "images" / "000000.png")
        self.assertEqual(float(d2_npy[:, :, 1].sum()), 0.0)
        self.assertEqual(int(d2_png[:, :, 1].sum()), 0)
        self.assertTrue(np.isfinite(d2_npy[:, :, 0]).all())
        self.assertTrue(np.isfinite(d2_npy[:, :, 2]).all())

    # ------------------------------------------------------------------
    # BAR-01-T03
    # ------------------------------------------------------------------
    def test_bar_01_t03_validation_nonfinite_and_legacy_persistence(self):
        df = _load_fixture_df("synth_bar_extrema_6f.csv")

        # 1. Strict Python bool on clip_bars in constructor & post-init mutation
        for cls in (BarGraph, Combination):
            for bad_bool in (0, 1, "true", None, np.bool_(True), np.bool_(False)):
                with self.assertRaises(TypeError):
                    cls(clip_bars=bad_bool)

            m_mut = cls(format="both", clip_bars=True)
            m_mut.clip_bars = 1
            mut_dir = self.root / f"bar03_mut_{cls.__name__}"
            with patch.object(m_mut, "_fitAlg", side_effect=AssertionError("must not fit")):
                with self.assertRaises(TypeError):
                    m_mut.fit_transform(df, str(mut_dir))
            self.assertFalse(mut_dir.exists())

        # 2. Post-scaler non-finite (NaN / +Inf / -Inf) raises ValueError (NOT tabular TypeError)
        #    and for Combination emits zero RuntimeWarning before failing!
        for cls in (BarGraph, Combination):
            for bad_val, tag in ((float("nan"), "nan"), (float("inf"), "posinf"), (-float("inf"), "neginf")):
                for fmt in ("png", "npy", "both"):
                    m = cls(
                        problem="classification",
                        transformer=_InjectNonFiniteTransformer(row_idx=0, col_idx=1, value=bad_val),
                        format=fmt,
                        clip_bars=True,
                    )
                    out_nf = self.root / f"bar03_nf_{cls.__name__}_{fmt}_{tag}"
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", RuntimeWarning)
                        with self.assertRaises(ValueError):
                            m.fit_transform(df, str(out_nf))
                    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
                    self.assertEqual(
                        runtime_warns,
                        [],
                        f"{cls.__name__}({fmt}, {tag}) must fail before emitting RuntimeWarning",
                    )
                    if fmt == "both":
                        self.assertFalse(out_nf.exists())

        # 3. Persistence: single pickle.load, legacy reset, pre-mutation validation, roundtrip
        for cls in (BarGraph, Combination):
            orig = cls(problem="classification", transformer=None, format="both", clip_bars=True)
            orig.fit(df)
            pkl_path = self.root / f"bar03_{cls.__name__}_new.pkl"
            orig.saveHyperparameters(str(pkl_path))

            # Roundtrip + single pickle.load spy
            loaded = cls(format="png", clip_bars=False)
            with patch.object(image_io.pickle, "load", wraps=pickle.load) as spy_load:
                loaded.loadHyperparameters(str(pkl_path))
                self.assertEqual(spy_load.call_count, 1)
            self.assertEqual(loaded.format, "both")
            self.assertIs(loaded.clip_bars, True)
            self.assertTrue(loaded._fitted)

            out_rt = self.root / f"bar03_{cls.__name__}_rt"
            with patch.object(loaded, "_fitAlg", side_effect=AssertionError("unexpected refit")):
                loaded.transform(df, str(out_rt))
            self.assertTrue((out_rt / "image_exports.csv").is_file())

            # Legacy pickle missing format & clip_bars resets receiver cleanly to ('png', False)
            with open(pkl_path, "rb") as f:
                state = pickle.load(f)
            legacy_state = dict(state)
            legacy_state.pop("format", None)
            legacy_state.pop("clip_bars", None)
            legacy_pkl = self.root / f"bar03_{cls.__name__}_legacy.pkl"
            with open(legacy_pkl, "wb") as f:
                pickle.dump(legacy_state, f)

            recv = cls(format="both", clip_bars=True)
            with patch.object(image_io.pickle, "load", wraps=pickle.load) as spy_load:
                recv.loadHyperparameters(str(legacy_pkl))
                self.assertEqual(spy_load.call_count, 1)
            self.assertEqual(recv.format, "png")
            self.assertIs(recv.clip_bars, False)

            # Corrupt pickles fail BEFORE mutating receiver
            for idx, (payload, exc_type) in enumerate(
                (
                    ("not_a_dict", TypeError),
                    ({**state, "format": "bmp"}, ValueError),
                    ({**state, "clip_bars": 1}, TypeError),
                    ({**state, "clip_bars": "true"}, TypeError),
                )
            ):
                bad_pkl = self.root / f"bar03_{cls.__name__}_bad_{idx}.pkl"
                with open(bad_pkl, "wb") as f:
                    pickle.dump(payload, f)
                guarded = cls(format="both", clip_bars=True)
                guarded._sentinel_marker = "intact"
                with self.assertRaises(exc_type):
                    guarded.loadHyperparameters(str(bad_pkl))
                self.assertEqual(guarded.format, "both")
                self.assertIs(guarded.clip_bars, True)
                self.assertFalse(guarded._fitted)
                self.assertEqual(guarded._sentinel_marker, "intact")

        # 4. Signature inspection for BarGraph and Combination
        sig_bg = inspect.signature(BarGraph.__init__)
        self.assertEqual(
            [p.name for p in sig_bg.parameters.values() if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD],
            ["self", "problem", "transformer", "verbose", "pixel_width", "gap", "zoom"],
        )
        self.assertEqual(
            [p.name for p in sig_bg.parameters.values() if p.kind == inspect.Parameter.KEYWORD_ONLY],
            ["format", "clip_bars", "target"],
        )
        self.assertIs(sig_bg.parameters["clip_bars"].default, False)

        sig_cb = inspect.signature(Combination.__init__)
        self.assertEqual(
            [p.name for p in sig_cb.parameters.values() if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD],
            ["self", "problem", "transformer", "verbose", "zoom"],
        )
        self.assertEqual(
            [p.name for p in sig_cb.parameters.values() if p.kind == inspect.Parameter.KEYWORD_ONLY],
            ["format", "clip_bars", "target"],
        )
        self.assertIs(sig_cb.parameters["clip_bars"].default, False)

    # ------------------------------------------------------------------
    # SCOPE-01-T01
    # ------------------------------------------------------------------
    def test_scope_01_t01_non_target_api_boundary_and_transfer(self):
        # AbstractImageMethod must NOT expose any new CLIP-01 or BAR-RANGE-01 parameters
        aim_params = set(inspect.signature(AbstractImageMethod.__init__).parameters)
        for forbidden in ("png_clip", "png_range", "clip_bars"):
            self.assertNotIn(forbidden, aim_params)

        # The 5 untouched encoders must reject all 3 new keyword arguments with TypeError
        non_targets = (Clusters, BIE, FeatureWrap, SuperTML, DistanceMatrix)
        for cls in non_targets:
            sig_params = set(inspect.signature(cls.__init__).parameters)
            for forbidden in ("png_clip", "png_range", "clip_bars"):
                self.assertNotIn(
                    forbidden, sig_params, f"{cls.__name__} must not accept {forbidden}"
                )
            with self.assertRaises(TypeError):
                cls(png_clip=True)
            with self.assertRaises(TypeError):
                cls(png_range=(0.0, 1.0))
            with self.assertRaises(TypeError):
                cls(clip_bars=True)


if __name__ == "__main__":
    unittest.main()
