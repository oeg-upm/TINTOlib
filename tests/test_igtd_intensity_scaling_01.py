"""Phase I focused unit tests: IGTD original PNG scale, inductive TRAIN intensity scaling,
and read-only post-fit inspection (``intensity_bounds_`` and ``fitted_state_``).

Prepared statically during Phase I (``IGTD-INTENSITY-FINAL-DERIVATIVE-PREP-01``);
NOT executed during static preparation.

Coverage foci (F1-F6):
- F1: ``png_clip`` sentinel default on IGTD vs explicit ``None``/``'auto'``/tuple,
  ``png``/``npy``/``both`` consistency, no new public switches, non-IGTD defaults intact.
- F2: Inductive invariance across isolated single-sample, extreme-outlier batch,
  permuted, and duplicated inference inputs aligned by sample identity; no transformer,
  default ``MinMaxScaler``, ``StandardScaler``, and custom fit-only transformer;
  single-sample and constant inference valid when TRAIN bounds are valid.
- F3: Independent TRAIN formula oracle ``255 - (x - lo) / (hi - lo) * 255``,
  unclipped NPY outside ``[0, 255]`` on both sides, PNG ``'auto'`` saturation vs
  explicit ``None`` per-image visual autoscale vs custom tuple, ``both`` coherence,
  rectangular padding ``255.0`` vs anchor hitting ``255.0`` via COORD ``get_image_mapping``,
  full grid, and ``zoom``.
- F4: Invalid TRAIN and transform domains (globally constant TRAIN, empty rows/features,
  ``NaN``/``Inf`` including from custom transformer, unsupported dtypes, overflow,
  large ``int64``/``uint64`` outside ``[-2**53, 2**53]``), zero partial files written,
  dual-export rollback, and dtype behavior across ``float64``, ``float32``, ``uint8``,
  ``int8``, ``int32``, and ``int64`` (no integer overflow or unsigned wraparound).
- F5: Real ``saveHyperparameters`` / ``loadHyperparameters`` persistence into fresh and
  previously fitted receivers, refit and failed-refit invalidation/recovery, legacy
  pickles without bounds (with/without ``png_clip``), incomplete legacy pickles,
  partial/corrupt pickles rejected before mutating receiver, and pre-fit guards.
- F6: ``fitted_state_`` schema/types/semantics (including controlled optimizer-return
  verification of ``best_record_index``, ``selected_permutation``, and ``objective_value``),
  defensive copy isolation (including DataFrame and nested dicts), read-only setters,
  zero side effects on RNG/files/fit/transform, no raw TRAIN/estimator leakage,
  and explicit unavailable-state reporting for legacy pickles.

All datasets are minimal deterministic synthetic tables defined inline with explicit
seeds (zero external/real/TEST datasets, zero MPI/Numba/ASG/network).
"""

from __future__ import annotations

import copy
import inspect
import pickle
import tempfile
import unittest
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
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.fotomics import Fotomics
from TINTOlib.igtd import IGTD
from TINTOlib.mappingMethod import MappingMethod
from TINTOlib.refined import REFINED
from TINTOlib.tinto import TINTO


SEED_MAIN = 20261222
SEED_ALT = 20261223


def _make_train_df(problem: str = "unsupervised", n_samples: int = 8, n_features: int = 4, seed: int = SEED_MAIN):
    rng = np.random.default_rng(seed)
    data = rng.uniform(0.0, 10.0, size=(n_samples, n_features))
    # Guarantee exact global bounds 0.0 and 10.0 across columns while keeping non-degenerate variance
    data[0, 0] = 0.0
    data[-1, -1] = 10.0
    cols = [f"f{j}" for j in range(n_features)]
    df = pd.DataFrame(data, columns=cols)
    if problem == "classification":
        df["target"] = np.arange(n_samples) % 2
    elif problem == "regression":
        df["target"] = np.linspace(1.0, float(n_samples), n_samples)
    return df


def _decode_png(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img)


def _png_oracle_fixed(raster: np.ndarray, bounds: tuple[float, float], cmap: str = "gray") -> np.ndarray:
    lo, hi = bounds
    clipped = np.clip(np.asarray(raster, dtype=np.float64), lo, hi)
    return matplotlib.colormaps[cmap](Normalize(vmin=lo, vmax=hi)(clipped), bytes=True)


def _png_oracle_autoscale(raster: np.ndarray, tmp_path: Path, cmap: str = "gray") -> np.ndarray:
    plt.imsave(tmp_path, np.asarray(raster, dtype=np.float64), cmap=cmap, format="png")
    return _decode_png(tmp_path)


class _FitOnlyAffineTransformer:
    """Custom transformer that learns column means on fit and never refits on transform."""

    def __init__(self, scale: float = 2.0):
        self.scale = scale
        self.fit_calls = 0
        self.transform_calls = 0
        self.offset_ = None

    def fit_transform(self, x):
        self.fit_calls += 1
        arr = np.asarray(x, dtype=np.float64)
        self.offset_ = np.mean(arr, axis=0)
        return (arr - self.offset_) * self.scale

    def transform(self, x):
        self.transform_calls += 1
        arr = np.asarray(x, dtype=np.float64)
        return (arr - self.offset_) * self.scale


class _InjectNonFiniteOnTransform:
    """Valid on fit_transform, injects NaN or Inf during transform."""

    def __init__(self, bad_value: float = np.nan, row_index: int = 1):
        self.bad_value = bad_value
        self.row_index = row_index

    def fit_transform(self, x):
        return np.asarray(x, dtype=np.float64).copy()

    def transform(self, x):
        arr = np.asarray(x, dtype=np.float64).copy()
        arr[self.row_index, 0] = self.bad_value
        return arr


class _InjectDtypeTransformer:
    """Returns an array with a caller-chosen dtype on fit_transform/transform."""

    def __init__(self, dtype, *, on_fit: bool = True, on_transform: bool = True):
        self.dtype = np.dtype(dtype)
        self.on_fit = on_fit
        self.on_transform = on_transform

    def fit_transform(self, x):
        arr = np.asarray(x)
        return arr.astype(self.dtype) if self.on_fit else arr.astype(np.float64)

    def transform(self, x):
        arr = np.asarray(x)
        return arr.astype(self.dtype) if self.on_transform else arr.astype(np.float64)


class _FailOnFitTransformer:
    """Always fails during preprocessing in fit/fit_transform."""

    def fit_transform(self, x):
        raise ValueError("synthetic preprocessing failure")

    def transform(self, x):
        return np.asarray(x, dtype=np.float64)


class IGTDIntensityScalingPhaseITests(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tintolib_igtd_phase_i_")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()

    # ------------------------------------------------------------------
    # F1: Selectors, formats, signatures, and non-IGTD defaults
    # ------------------------------------------------------------------
    def test_f1_selectors_formats_signatures_and_non_igtd_defaults(self):
        sentinel = getattr(igtd_module, "_DEFAULT_PNG_CLIP", None)
        self.assertIsNotNone(sentinel)
        self.assertIs(type(sentinel), object)

        sig = inspect.signature(IGTD.__init__)
        self.assertIn("png_clip", sig.parameters)
        self.assertEqual(sig.parameters["png_clip"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(sig.parameters["png_clip"].default, sentinel)

        # No new public parameters or legacy switches
        for forbidden in ("intensity_scaling", "batch_rescale", "legacy", "png_range"):
            self.assertNotIn(forbidden, sig.parameters)
            with self.assertRaises(TypeError):
                IGTD(**{forbidden: True})

        # Omitted png_clip resolves by format and never leaks sentinel into state/pickle
        m_png = IGTD(format="png")
        m_both = IGTD(format="both")
        m_npy = IGTD(format="npy")
        self.assertEqual(m_png.png_clip, "auto")
        self.assertEqual(m_both.png_clip, "auto")
        self.assertIsNone(m_npy.png_clip)
        self.assertEqual(m_png._resolve_png_bounds(), (0.0, 255.0))
        self.assertEqual(m_both._resolve_png_bounds(), (0.0, 255.0))
        self.assertIsNone(m_npy._resolve_png_bounds())
        for m in (m_png, m_both, m_npy):
            self.assertFalse(any(v is sentinel for v in vars(m).values()))

        # Sentinel must not leak into saved pickle
        pkl_path = self.root / "f1_unfitted.pkl"
        m_png.saveHyperparameters(str(pkl_path))
        with open(pkl_path, "rb") as fh:
            raw_state = pickle.load(fh)
        self.assertEqual(raw_state["png_clip"], "auto")
        self.assertFalse(any(type(v) is object for v in raw_state.values()))

        # Explicit None, explicit 'auto', explicit tuple, and invalid combinations
        self.assertIsNone(IGTD(format="png", png_clip=None).png_clip)
        self.assertIsNone(IGTD(format="both", png_clip=None).png_clip)
        self.assertEqual(IGTD(format="png", png_clip=(10, 240)).png_clip, (10.0, 240.0))
        with self.assertRaises(ValueError):
            IGTD(format="npy", png_clip="auto")
        with self.assertRaises(ValueError):
            IGTD(format="npy", png_clip=(0, 255))
        with self.assertRaises(TypeError):
            IGTD(format="png", png_clip=True)
        with self.assertRaises(ValueError):
            IGTD(format="bmp")
        with self.assertRaises(TypeError):
            IGTD(format=123)

        # Other MappingMethod encoders retain png_clip default None unchanged
        for cls, kwargs in (
            (TINTO, {}),
            (REFINED, {}),
            (DeepInsight, {"image_dim": 4}),
            (Fotomics, {"image_dim": 4}),
        ):
            self.assertIsNone(inspect.signature(cls.__init__).parameters["png_clip"].default, cls.__name__)
            self.assertIsNone(cls(**kwargs).png_clip, cls.__name__)
        self.assertIsNone(inspect.signature(MappingMethod.__init__).parameters["png_clip"].default)

        # NPY bytes are identical across png_clip selectors in format='both'
        train_df = _make_train_df("unsupervised", n_samples=8, n_features=4)
        probe_df = pd.DataFrame(
            [[2.0, 4.0, 6.0, 8.0], [20.0, -5.0, 3.0, 7.0]],
            columns=list(train_df.columns),
        )
        base = IGTD(problem="unsupervised", scale=[2, 2], max_step=10, val_step=5, format="both", random_seed=1)
        base.fit(train_df)
        npy_by_selector = {}
        for tag, sel in (("auto", "auto"), ("none", None), ("tuple", (64.0, 192.0))):
            m = copy.deepcopy(base)
            m.png_clip = sel
            out_dir = self.root / f"f1_both_{tag}"
            m.transform(probe_df, str(out_dir))
            man = pd.read_csv(out_dir / "image_exports.csv")
            npy_by_selector[tag] = [(out_dir / p).read_bytes() for p in man["npy"]]
        self.assertEqual(npy_by_selector["auto"], npy_by_selector["none"])
        self.assertEqual(npy_by_selector["auto"], npy_by_selector["tuple"])

    # ------------------------------------------------------------------
    # F2: Inductive invariance across contexts, orderings, duplicates, transformers
    # ------------------------------------------------------------------
    def test_f2_inductive_invariance_isolation_permuted_duplicates_and_transformers(self):
        train_unsup = _make_train_df("unsupervised", n_samples=10, n_features=4, seed=SEED_MAIN)
        cols = list(train_unsup.columns)
        # Target observation with distinctive values inside TRAIN
        obs_a = [2.5, 5.0, 7.5, 1.5]
        obs_b = [8.0, 1.0, 3.0, 9.0]
        obs_extreme_hi = [250.0, 300.0, 400.0, 500.0]
        obs_extreme_lo = [-250.0, -300.0, -400.0, -500.0]

        for label, tr_factory in (
            ("none", lambda: None),
            ("default_minmax", lambda: MinMaxScaler()),
            ("standard_scaler", lambda: StandardScaler()),
            ("custom_fit_only", lambda: _FitOnlyAffineTransformer(scale=3.0)),
        ):
            with self.subTest(transformer=label):
                tr = tr_factory()
                model = IGTD(
                    problem="unsupervised",
                    transformer=tr,
                    scale=[2, 2],
                    fea_dist_method="Euclidean",
                    max_step=15,
                    val_step=5,
                    format="both",
                    random_seed=1,
                )
                model.fit(train_unsup)
                bounds_after_fit = model.intensity_bounds_
                self.assertIsNotNone(bounds_after_fit)

                # Four inference contexts containing obs_a at different positions
                contexts = {
                    "isolated": (pd.DataFrame([obs_a], columns=cols, index=[77]), 0),
                    "with_extremes": (
                        pd.DataFrame([obs_extreme_hi, obs_a, obs_extreme_lo], columns=cols, index=[10, 20, 30]),
                        1,
                    ),
                    "permuted": (
                        pd.DataFrame([obs_b, obs_extreme_lo, obs_a], columns=cols, index=[5, 3, 9]),
                        2,
                    ),
                    "duplicated": (
                        pd.DataFrame([obs_a, obs_a, obs_extreme_hi], columns=cols, index=[1, 2, 3]),
                        0,
                    ),
                }
                captured_npy = {}
                captured_png = {}
                for ctx_name, (df_ctx, pos_a) in contexts.items():
                    out_dir = self.root / f"f2_{label}_{ctx_name}"
                    model.transform(df_ctx, str(out_dir))
                    man = pd.read_csv(out_dir / "image_exports.csv")
                    routes = pd.read_csv(out_dir / "unsupervised.csv")
                    # Align by sample identity (feature row values), not blindly by path index
                    matched_rows = [
                        i for i in range(len(routes))
                        if np.allclose(routes.loc[i, cols].to_numpy(dtype=np.float64), obs_a, atol=0.0, rtol=0.0)
                    ]
                    self.assertIn(pos_a, matched_rows)
                    captured_npy[ctx_name] = np.load(out_dir / man.loc[pos_a, "npy"], allow_pickle=False)
                    captured_png[ctx_name] = _decode_png(out_dir / man.loc[pos_a, "png"])
                    if ctx_name == "duplicated":
                        # Duplicate rows produce identical rasters and PNGs
                        npy_dup = np.load(out_dir / man.loc[1, "npy"], allow_pickle=False)
                        png_dup = _decode_png(out_dir / man.loc[1, "png"])
                        np.testing.assert_array_equal(captured_npy[ctx_name], npy_dup)
                        np.testing.assert_array_equal(captured_png[ctx_name], png_dup)

                # Bounds never drift across transforms; custom transformer never refits
                self.assertEqual(model.intensity_bounds_, bounds_after_fit)
                if isinstance(tr, _FitOnlyAffineTransformer):
                    self.assertEqual(tr.fit_calls, 1)
                    self.assertEqual(tr.transform_calls, len(contexts))

                ref_npy = captured_npy["isolated"]
                ref_png = captured_png["isolated"]
                oracle_png = _png_oracle_fixed(ref_npy, (0.0, 255.0), cmap="gray")
                np.testing.assert_array_equal(ref_png, oracle_png)
                for ctx_name in ("with_extremes", "permuted", "duplicated"):
                    np.testing.assert_array_equal(captured_npy[ctx_name], ref_npy)
                    np.testing.assert_array_equal(captured_png[ctx_name], ref_png)

                # Constant inference row & constant inference batch are VALID
                const_df = pd.DataFrame([[4.0, 4.0, 4.0, 4.0], [4.0, 4.0, 4.0, 4.0]], columns=cols)
                out_const = self.root / f"f2_{label}_const"
                model.transform(const_df, str(out_const))
                man_c = pd.read_csv(out_const / "image_exports.csv")
                self.assertEqual(len(man_c), 2)
                c0 = np.load(out_const / man_c.loc[0, "npy"], allow_pickle=False)
                c1 = np.load(out_const / man_c.loc[1, "npy"], allow_pickle=False)
                self.assertTrue(np.isfinite(c0).all())
                np.testing.assert_array_equal(c0, c1)

        # Supervised (classification & regression) inductive check
        for prob in ("classification", "regression"):
            with self.subTest(problem=prob):
                df_tr = _make_train_df(prob, n_samples=8, n_features=4, seed=SEED_ALT)
                m = IGTD(problem=prob, scale=[2, 2], max_step=10, val_step=5, format="both", random_seed=1)
                m.fit(df_tr)
                single_row = df_tr.iloc[[2]].copy()
                batch_rows = df_tr.iloc[[0, 2, 5]].copy()
                out_single = self.root / f"f2_{prob}_single"
                out_batch = self.root / f"f2_{prob}_batch"
                m.transform(single_row, str(out_single))
                m.transform(batch_rows, str(out_batch))
                man_s = pd.read_csv(out_single / "image_exports.csv")
                man_b = pd.read_csv(out_batch / "image_exports.csv")
                np.testing.assert_array_equal(
                    np.load(out_single / man_s.loc[0, "npy"], allow_pickle=False),
                    np.load(out_batch / man_b.loc[1, "npy"], allow_pickle=False),
                )

    # ------------------------------------------------------------------
    # F3: Independent TRAIN formula, extrema, PNG modes, padding/COORD, full grid, zoom
    # ------------------------------------------------------------------
    def test_f3_formula_extrema_png_clip_modes_padding_coord_and_zoom(self):
        # Rectangular grid [2, 3] with 5 features -> 1 unoccupied padding cell at (1, 2)
        train_df = pd.DataFrame(
            [
                [0.0, 2.0, 4.0, 6.0, 8.0],
                [2.0, 4.0, 6.0, 8.0, 10.0],
                [4.0, 6.0, 8.0, 10.0, 0.0],
                [6.0, 8.0, 10.0, 0.0, 2.0],
                [8.0, 10.0, 0.0, 2.0, 4.0],
                [10.0, 0.0, 2.0, 4.0, 6.0],
            ],
            columns=["a", "b", "c", "d", "e"],
        )
        # Sample 0: hits exact TRAIN min (0.0 -> 255.0 on anchor 'a'!) and mid values
        # Sample 1: exceeds TRAIN bounds on BOTH sides (-5.0 -> 382.5 > 255; 15.0 -> -127.5 < 0)
        probe_df = pd.DataFrame(
            [
                [0.0, 2.5, 5.0, 7.5, 10.0],
                [-5.0, 2.0, 5.0, 8.0, 15.0],
            ],
            columns=["a", "b", "c", "d", "e"],
        )

        m = IGTD(
            problem="unsupervised",
            transformer=None,
            scale=[2, 3],
            fea_dist_method="Euclidean",
            max_step=15,
            val_step=5,
            zoom=2,
            format="both",
            random_seed=1,
        )
        m.fit(train_df)
        self.assertEqual(m.intensity_bounds_, (0.0, 10.0))
        self.assertEqual(m.png_clip, "auto")

        out_auto = self.root / "f3_rect_auto"
        m.transform(probe_df, str(out_auto))
        man_auto = pd.read_csv(out_auto / "image_exports.csv")
        coords = m.coordinates_

        # Independent TRAIN formula oracle per anchor & padding check
        npy0 = np.load(out_auto / man_auto.loc[0, "npy"], allow_pickle=False)
        npy1 = np.load(out_auto / man_auto.loc[1, "npy"], allow_pickle=False)
        self.assertEqual(npy0.dtype, np.float64)
        self.assertEqual(npy0.shape, (4, 6))
        self.assertEqual(npy1.shape, (4, 6))

        for sample_idx, npy in ((0, npy0), (1, npy1)):
            for _, rec in coords.iterrows():
                fname = rec["feature"]
                x_val = float(probe_df.loc[sample_idx, fname])
                expected_val = 255.0 - (x_val - 0.0) / (10.0 - 0.0) * 255.0
                block = npy[rec["row_start"]:rec["row_end"], rec["col_start"]:rec["col_end"]]
                np.testing.assert_allclose(block, expected_val, rtol=0.0, atol=1e-12)
            # Padding cell (1, 2) -> exported rows [2:4], cols [4:6] is exactly 255.0
            np.testing.assert_allclose(npy[2:4, 4:6], 255.0, rtol=0.0, atol=0.0)

        # Sample 1 exceeds [0, 255] on BOTH sides in NPY
        self.assertLess(float(npy1.min()), 0.0)
        self.assertGreater(float(npy1.max()), 255.0)

        # Sample 0 anchor 'a' has value 255.0 (same scalar as unoccupied padding (1, 2)),
        # distinguishable via COORD get_image_mapping (n_anchors / correspondence)
        img_map_exp = m.get_image_mapping(
            npy0, representation="native_scalar", space="exported", max_rows=50
        )
        pixels_tbl = img_map_exp["pixels"]
        # Anchor block for 'a' has correspondence == 'anchor' and n_anchors == 1
        rec_a = coords.loc[coords["feature"] == "a"].iloc[0]
        anchor_row = pixels_tbl.loc[
            (pixels_tbl["row"] == rec_a["row_start"]) & (pixels_tbl["column"] == rec_a["col_start"])
        ].iloc[0]
        pad_row = pixels_tbl.loc[
            (pixels_tbl["row"] == 2) & (pixels_tbl["column"] == 4)
        ].iloc[0]
        self.assertAlmostEqual(float(anchor_row["raster_value"]), 255.0, places=12)
        self.assertAlmostEqual(float(pad_row["raster_value"]), 255.0, places=12)
        self.assertEqual(int(anchor_row["n_anchors"]), 1)
        self.assertEqual(int(pad_row["n_anchors"]), 0)
        self.assertEqual(anchor_row["correspondence"], "anchor")
        self.assertEqual(pad_row["correspondence"], "no_anchor")

        # Also check logical space with unzoomed 2x3 raster
        npy0_logical = np.ascontiguousarray(npy0[::2, ::2])
        img_map_log = m.get_image_mapping(
            npy0_logical, representation="native_scalar", space="logical", max_rows=20
        )
        self.assertEqual(len(img_map_log["anchors"]), 5)
        self.assertEqual(int((img_map_log["pixels"]["correspondence"] == "no_anchor").sum()), 1)

        # Compare PNG modes: 'auto' (0, 255) vs explicit None (per-image autoscale) vs custom (64, 192)
        m_none = copy.deepcopy(m)
        m_none.png_clip = None
        out_none = self.root / "f3_rect_none"
        m_none.transform(probe_df, str(out_none))

        m_custom = copy.deepcopy(m)
        m_custom.png_clip = (64.0, 192.0)
        out_custom = self.root / "f3_rect_custom"
        m_custom.transform(probe_df, str(out_custom))

        for sample_idx, npy in ((0, npy0), (1, npy1)):
            # NPY identical across all three PNG modes
            np.testing.assert_array_equal(
                np.load(out_none / man_auto.loc[sample_idx, "npy"], allow_pickle=False), npy
            )
            np.testing.assert_array_equal(
                np.load(out_custom / man_auto.loc[sample_idx, "npy"], allow_pickle=False), npy
            )
            # PNG exact oracles
            np.testing.assert_array_equal(
                _decode_png(out_auto / man_auto.loc[sample_idx, "png"]),
                _png_oracle_fixed(npy, (0.0, 255.0), cmap="gray"),
            )
            np.testing.assert_array_equal(
                _decode_png(out_none / man_auto.loc[sample_idx, "png"]),
                _png_oracle_autoscale(npy, self.root / f"f3_oracle_none_{sample_idx}.png", cmap="gray"),
            )
            np.testing.assert_array_equal(
                _decode_png(out_custom / man_auto.loc[sample_idx, "png"]),
                _png_oracle_fixed(npy, (64.0, 192.0), cmap="gray"),
            )

        # On sample 1 (values in [-127.5, 382.5]), explicit png_clip=None autoscales per-image
        # differently from fixed (0.0, 255.0) saturation
        self.assertFalse(
            np.array_equal(
                _decode_png(out_auto / man_auto.loc[1, "png"]),
                _decode_png(out_none / man_auto.loc[1, "png"]),
            )
        )

        # Full grid [2, 2] with 4 features -> 0 non-anchor pixels
        full_df = train_df.iloc[:, :4]
        m_full = IGTD(
            problem="unsupervised", transformer=None, scale=[2, 2],
            fea_dist_method="Euclidean", max_step=10, val_step=5, format="both", random_seed=1,
        )
        m_full.fit_transform(full_df, str(self.root / "f3_full_grid"))
        self.assertEqual(m_full.spatial_metadata_["n_non_anchor_pixels"], 0)
        self.assertEqual(m_full.spatial_metadata_["n_anchor_pixels"], 4)

    # ------------------------------------------------------------------
    # F4: Invalid domains, overflow, dtypes (float32/64/int/uint), no partial writes
    # ------------------------------------------------------------------
    def test_f4_invalid_domains_dtypes_overflow_and_no_partial_writes(self):
        cols = ["f0", "f1", "f2", "f3"]

        # 1. Globally constant TRAIN rejected (both transformer=None and MinMaxScaler)
        const_train = pd.DataFrame(np.full((4, 4), 7.0), columns=cols)
        for tr in (None, MinMaxScaler()):
            m_const = IGTD(problem="unsupervised", transformer=tr, scale=[2, 2], max_step=5, val_step=2)
            with self.assertRaises(ValueError):
                m_const.fit(const_train)
            self.assertFalse(m_const._fitted)

        # 2. Empty rows and empty features rejected descriptively (before bar_transform_step / IndexError)
        empty_rows_unsup = pd.DataFrame(columns=cols, dtype=np.float64)
        empty_rows_cls = pd.DataFrame(columns=cols + ["target"], dtype=np.float64)
        empty_cols = pd.DataFrame(index=range(4))
        one_col_cls = pd.DataFrame({"target": [0, 1, 0, 1]})
        for prob, bad_df in (
            ("unsupervised", empty_rows_unsup),
            ("classification", empty_rows_cls),
            ("unsupervised", empty_cols),
            ("classification", one_col_cls),
        ):
            m_e = IGTD(problem=prob, scale=[2, 2], max_step=5, val_step=2, format="both")
            with self.assertRaises(ValueError):
                m_e.fit(bad_df)
            ft_dir = self.root / f"f4_empty_{prob}_{bad_df.shape[0]}_{bad_df.shape[1]}"
            with self.assertRaises(ValueError):
                m_e.fit_transform(bad_df, str(ft_dir))
            self.assertFalse(ft_dir.exists())

        # 3. Non-finite TRAIN (Inf and transformer-injected NaN) and TRAIN range overflow (-1e308..1e308)
        inf_train = _make_train_df("unsupervised", n_samples=4, n_features=4)
        inf_train.iloc[0, 0] = np.inf
        with self.assertRaises(ValueError):
            IGTD(problem="unsupervised", transformer=None, scale=[2, 2], max_step=5, val_step=2).fit(inf_train)

        overflow_train = pd.DataFrame(
            [[-1e308, 0.0, 1.0, 1e308], [0.0, 1.0, -1.0, 2.0], [1.0, -1.0, 2.0, 0.0], [2.0, 0.0, 1.0, -1.0]],
            columns=cols,
        )
        with self.assertRaises(ValueError):
            IGTD(problem="unsupervised", transformer=None, scale=[2, 2], fea_dist_method="Euclidean", max_step=5, val_step=2).fit(overflow_train)

        # 4. Unsupported dtypes (float16, bool/complex from rogue transformer) & large 64-bit integers (> 2**53)
        df_f16 = pd.DataFrame(
            np.array([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0], [1.0, 3.0, 0.0, 2.0], [2.0, 0.0, 3.0, 1.0]], dtype=np.float16),
            columns=cols,
        )
        with self.assertRaises(ValueError):
            IGTD(problem="unsupervised", transformer=None, scale=[2, 2], fea_dist_method="Euclidean", max_step=5, val_step=2).fit(df_f16)

        base_tr = _make_train_df("unsupervised", n_samples=4, n_features=4)
        for bad_dtype, exc in ((np.bool_, TypeError), (np.complex128, TypeError), (np.float16, ValueError)):
            m_dt = IGTD(
                problem="unsupervised",
                transformer=_InjectDtypeTransformer(bad_dtype, on_fit=True, on_transform=True),
                scale=[2, 2], fea_dist_method="Euclidean", max_step=5, val_step=2,
            )
            with self.assertRaises(exc):
                m_dt.fit(base_tr)

        big_i64 = pd.DataFrame(
            np.array(
                [
                    [0, 1, 2, (1 << 53) + 1],
                    [1, 2, 3, 4],
                    [2, 3, 4, 5],
                    [3, 4, 5, 6],
                ],
                dtype=np.int64,
            ),
            columns=cols,
        )
        with self.assertRaises(ValueError):
            IGTD(problem="unsupervised", transformer=None, scale=[2, 2], fea_dist_method="Euclidean", max_step=5, val_step=2).fit(big_i64)

        big_u64 = pd.DataFrame(
            np.array(
                [
                    [0, 1, 2, (1 << 60)],
                    [1, 2, 3, 4],
                    [2, 3, 4, 5],
                    [3, 4, 5, 6],
                ],
                dtype=np.uint64,
            ),
            columns=cols,
        )
        with self.assertRaises(ValueError):
            IGTD(problem="unsupervised", transformer=None, scale=[2, 2], fea_dist_method="Euclidean", max_step=5, val_step=2).fit(big_u64)

        # Mixed DataFrame (int64 > 2**53 alongside float64) must be rejected before silent cast
        mixed_big = pd.DataFrame(
            {
                "f0": np.array([0, 1, 2, (1 << 53) + 1], dtype=np.int64),
                "f1": np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
                "f2": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
                "f3": np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64),
            }
        )
        with self.assertRaises(ValueError):
            IGTD(problem="unsupervised", transformer=None, scale=[2, 2], fea_dist_method="Euclidean", max_step=5, val_step=2).fit(mixed_big)

        # 5. Fitted inference errors: NaN/Inf from transformer, scaling overflow, empty rows, big int64 ->
        #    ZERO partial files written, clean rollback in format='both', fitted state preserved
        m_valid = IGTD(
            problem="unsupervised",
            transformer=_InjectNonFiniteOnTransform(bad_value=np.nan, row_index=1),
            scale=[2, 2], fea_dist_method="Euclidean", max_step=10, val_step=5, format="both", random_seed=1,
        )
        m_valid.fit(base_tr)
        bad_tr_dir = self.root / "f4_nan_on_row1"
        with self.assertRaises(ValueError):
            m_valid.transform(base_tr, str(bad_tr_dir))
        self.assertFalse(bad_tr_dir.exists())
        self.assertTrue(m_valid._fitted)

        m_raw = IGTD(
            problem="unsupervised", transformer=None, scale=[2, 2],
            fea_dist_method="Euclidean", max_step=10, val_step=5, format="both", random_seed=1,
        )
        m_raw.fit(base_tr)
        bounds_before = m_raw.intensity_bounds_

        # Overflow during scaling (1e307 * 255 -> inf)
        ovf_probe = base_tr.iloc[:2].copy()
        ovf_probe.iloc[1, 0] = 1e307
        ovf_dir = self.root / "f4_scale_overflow"
        with self.assertRaises(ValueError):
            m_raw.transform(ovf_probe, str(ovf_dir))
        self.assertFalse(ovf_dir.exists())

        # Empty transform rows
        empty_tr_dir = self.root / "f4_empty_transform"
        with self.assertRaises(ValueError):
            m_raw.transform(empty_rows_unsup, str(empty_tr_dir))
        self.assertFalse(empty_tr_dir.exists())

        # Large int64 in transform
        big_tr_dir = self.root / "f4_big_int64_transform"
        with self.assertRaises(ValueError):
            m_raw.transform(big_i64, str(big_tr_dir))
        self.assertFalse(big_tr_dir.exists())
        self.assertEqual(m_raw.intensity_bounds_, bounds_before)

        # 6. Valid dtypes: float32 exact native arithmetic + overflow promotion to float64
        arr_f32 = np.array(
            [
                [0.1, 0.3, 0.7, 0.9],
                [0.2, 0.8, 0.4, 0.6],
                [0.9, 0.1, 0.6, 0.2],
                [0.4, 0.5, 0.2, 0.8],
            ],
            dtype=np.float32,
        )
        df_f32 = pd.DataFrame(arr_f32, columns=cols)
        m_f32 = IGTD(
            problem="unsupervised", transformer=None, scale=[2, 2],
            fea_dist_method="Euclidean", max_step=10, val_step=5, format="npy", random_seed=1,
        )
        out_f32 = self.root / "f4_f32_train"
        m_f32.fit_transform(df_f32, str(out_f32))
        perm = m_f32.index[m_f32.min_id, :].astype(int)
        d2_f32 = arr_f32[:, perm]
        expected_f32 = (
            np.float32(255.0)
            - (d2_f32 - np.min(d2_f32)) / (np.max(d2_f32) - np.min(d2_f32)) * np.float32(255.0)
        )
        for i in range(len(df_f32)):
            actual = np.load(out_f32 / "images" / f"{i:06d}.npy", allow_pickle=False)
            exp = np.full((2, 2), 255.0, dtype=np.float64)
            exp[m_f32.coordinate] = expected_f32[i, :]
            np.testing.assert_array_equal(actual, exp)

        # float32 inference extreme (1e37 * 255 overflows float32 -> promotes cleanly to finite float64)
        df_f32_big = pd.DataFrame(np.array([[1e37, 0.5, 0.2, 0.8]], dtype=np.float32), columns=cols)
        out_f32_big = self.root / "f4_f32_promote"
        m_f32.transform(df_f32_big, str(out_f32_big))
        promoted = np.load(out_f32_big / "images" / "000000.npy", allow_pickle=False)
        self.assertTrue(np.isfinite(promoted).all())
        self.assertLess(float(promoted.min()), -1e38)

        # 7. Unsigned uint8 out-of-range below TRAIN min MUST NOT wrap around!
        df_u8_train = pd.DataFrame(
            np.array([[10, 20, 30, 40], [40, 30, 20, 10], [20, 40, 10, 30], [30, 10, 40, 20]], dtype=np.uint8),
            columns=cols,
        )
        m_u8 = IGTD(
            problem="unsupervised", transformer=None, scale=[2, 2],
            fea_dist_method="Euclidean", max_step=10, val_step=5, format="npy", random_seed=1,
        )
        m_u8.fit(df_u8_train)
        self.assertEqual(m_u8.intensity_bounds_, (10.0, 40.0))
        df_u8_probe = pd.DataFrame(np.array([[5, 10, 40, 250]], dtype=np.uint8), columns=cols)
        out_u8 = self.root / "f4_u8_probe"
        m_u8.transform(df_u8_probe, str(out_u8))
        u8_img = np.load(out_u8 / "images" / "000000.npy", allow_pickle=False)
        # x=5 < lo=10 -> 255 - (-5)/30 * 255 = 297.5 (NOT uint8 wrap 251!)
        # x=250 > hi=40 -> 255 - 240/30 * 255 = -1785.0
        np.testing.assert_allclose(float(u8_img.max()), 297.5, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(float(u8_img.min()), -1785.0, rtol=0.0, atol=1e-12)

        # 8. Signed int8 wide span (-100..100 -> span 200 > 127) MUST NOT wrap around!
        df_i8 = pd.DataFrame(
            np.array([[-100, 100, 0, 50], [100, -100, 50, 0], [0, 50, -100, 100], [50, 0, 100, -100]], dtype=np.int8),
            columns=cols,
        )
        m_i8 = IGTD(
            problem="unsupervised", transformer=None, scale=[2, 2],
            fea_dist_method="Euclidean", max_step=10, val_step=5, format="npy", random_seed=1,
        )
        out_i8 = self.root / "f4_i8"
        m_i8.fit_transform(df_i8, str(out_i8))
        self.assertEqual(m_i8.intensity_bounds_, (-100.0, 100.0))
        i8_img = np.load(out_i8 / "images" / "000000.npy", allow_pickle=False)
        np.testing.assert_allclose(float(i8_img.min()), 0.0, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(float(i8_img.max()), 255.0, rtol=0.0, atol=1e-12)

    # ------------------------------------------------------------------
    # F4 (P1-I-01): Per-element float32 promotion invariance across batches and reload
    # ------------------------------------------------------------------
    def test_f4_float32_elementwise_promotion_batch_invariance_and_reload(self):
        """Verify P1-I-01: an extreme float32 sample overflowing float32 must NEVER alter
        the native float32 precision of another sample (or of finite cells in the same sample)."""
        cols = ["f0", "f1", "f2", "f3", "f4"]
        # Rectangular scale=[2, 3] with 5 features -> 1 unoccupied padding cell (1, 2) = 255.0
        train_arr = np.array(
            [
                [0.1, 0.3, 0.5, 0.7, 0.9],
                [0.2, 0.8, 0.4, 0.6, 0.1],
                [0.9, 0.1, 0.7, 0.2, 0.5],
                [0.4, 0.5, 0.1, 0.9, 0.3],
                [0.6, 0.2, 0.9, 0.4, 0.7],
                [0.8, 0.6, 0.2, 0.3, 0.4],
            ],
            dtype=np.float32,
        )
        train_df = pd.DataFrame(train_arr, columns=cols)

        lo32 = np.float32(np.min(train_arr))
        hi32 = np.float32(np.max(train_arr))
        span32 = np.float32(hi32 - lo32)
        lo64 = float(lo32)
        hi64 = float(hi32)
        span64 = hi64 - lo64

        # Controlled float32 observations:
        # Row A: ordinary finite float32 values
        # Row B: cell 0 (1e37) overflows float32 on * 255 but stays finite in float64;
        #        cells 1..4 are ordinary finite float32 values to prove elementwise-only promotion.
        row_a = np.array([0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float32)
        row_b = np.array([1e37, 0.3, 0.5, 0.7, 0.2], dtype=np.float32)

        # Independent mathematical precondition checks (do NOT call _apply_intensity_bounds)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            a_f32 = np.float32(255.0) - (row_a - lo32) / span32 * np.float32(255.0)
            a_f64 = 255.0 - (row_a.astype(np.float64) - lo64) / span64 * 255.0
            b_f32 = np.float32(255.0) - (row_b - lo32) / span32 * np.float32(255.0)
            b_f64 = 255.0 - (row_b.astype(np.float64) - lo64) / span64 * 255.0

        self.assertTrue(np.isfinite(a_f32).all())
        # Guarantee A has at least one native float32 cell whose float64 conversion != direct float64
        self.assertTrue(np.any(a_f32.astype(np.float64) != a_f64))
        # Guarantee B[0] truly overflows float32 while remaining finite in float64,
        # and B[1] is a finite native float32 cell distinct from direct float64
        self.assertFalse(np.isfinite(b_f32[0]))
        self.assertTrue(np.isfinite(b_f64[0]))
        self.assertTrue(np.isfinite(b_f32[1:]).all())
        self.assertNotEqual(float(b_f32[1]), float(b_f64[1]))

        model = IGTD(
            problem="unsupervised",
            transformer=None,
            scale=[2, 3],
            fea_dist_method="Euclidean",
            max_step=15,
            val_step=5,
            zoom=2,
            format="both",
            random_seed=1,
        )
        # Valid TRAIN fit_transform matches exact historical float32 oracle
        out_train = self.root / "f4_p1_train"
        model.fit_transform(train_df, str(out_train))
        self.assertEqual(model.intensity_bounds_, (lo64, hi64))
        self.assertEqual(model.png_clip, "auto")
        coords = model.coordinates_
        man_tr = pd.read_csv(out_train / "image_exports.csv")
        for i in range(len(train_df)):
            tr_npy = np.load(out_train / man_tr.loc[i, "npy"], allow_pickle=False)
            exp_tr = np.full((2, 3), 255.0, dtype=np.float64)
            with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                row_vals = np.float32(255.0) - (train_arr[i] - lo32) / span32 * np.float32(255.0)
            for _, rec in coords.iterrows():
                exp_tr[int(rec["row"]), int(rec["column"])] = float(row_vals[int(rec["feature_index"])])
            exp_tr_z = np.repeat(np.repeat(exp_tr, 2, axis=0), 2, axis=1)
            np.testing.assert_array_equal(tr_npy, exp_tr_z)

        # Build independent elementwise expected zoomed rasters for Row A and Row B
        def _expected_raster(row_f32_vals, row_f64_vals):
            logical = np.full((2, 3), 255.0, dtype=np.float64)
            for _, rec in coords.iterrows():
                fidx = int(rec["feature_index"])
                val = float(row_f32_vals[fidx]) if np.isfinite(row_f32_vals[fidx]) else float(row_f64_vals[fidx])
                logical[int(rec["row"]), int(rec["column"])] = val
            return np.repeat(np.repeat(logical, 2, axis=0), 2, axis=1)

        expected_a = _expected_raster(a_f32, a_f64)
        expected_b = _expected_raster(b_f32, b_f64)
        oracle_png_a = _png_oracle_fixed(expected_a, (0.0, 255.0), cmap="gray")
        oracle_png_b = _png_oracle_fixed(expected_b, (0.0, 255.0), cmap="gray")

        # Persist and reload into fresh IGTD to verify invariance survives save/load
        pkl_path = self.root / "f4_p1_f32.pkl"
        model.saveHyperparameters(str(pkl_path))
        reloaded = IGTD(problem="unsupervised", scale=[2, 2], format="npy")
        reloaded.loadHyperparameters(str(pkl_path))
        self.assertEqual(reloaded.intensity_bounds_, (lo64, hi64))

        # Transform in 5 contexts: A alone, B alone, [A, B], [B, A, A, B] (permuted+duplicated), reloaded [A, B]
        df_a_only = pd.DataFrame(row_a.reshape(1, -1), columns=cols, index=[11])
        df_b_only = pd.DataFrame(row_b.reshape(1, -1), columns=cols, index=[22])
        df_ab = pd.DataFrame(np.vstack([row_a, row_b]), columns=cols, index=[33, 44])
        df_ba_dup = pd.DataFrame(np.vstack([row_b, row_a, row_a, row_b]), columns=cols, index=[55, 66, 77, 88])

        def _extract_by_identity(enc, df_in, tag):
            out_d = self.root / f"f4_p1_{tag}"
            with patch.object(enc, "_fitAlg", side_effect=AssertionError("unexpected refit")):
                enc.transform(df_in, str(out_d))
            man = pd.read_csv(out_d / "image_exports.csv")
            routes = pd.read_csv(out_d / "unsupervised.csv")
            found_a = []
            found_b = []
            for idx in range(len(routes)):
                exported_row = routes.loc[idx, cols].to_numpy(dtype=np.float32)
                npy_p = out_d / man.loc[idx, "npy"]
                png_p = out_d / man.loc[idx, "png"]
                entry = (np.load(npy_p, allow_pickle=False), npy_p.read_bytes(), _decode_png(png_p))
                if np.array_equal(exported_row, row_a):
                    found_a.append(entry)
                elif np.array_equal(exported_row, row_b):
                    found_b.append(entry)
                else:
                    self.fail(f"Unexpected exported row in {tag}: {exported_row!r}")
            return found_a, found_b

        a_alone, _ = _extract_by_identity(model, df_a_only, "a_alone")
        _, b_alone = _extract_by_identity(model, df_b_only, "b_alone")
        a_ab, b_ab = _extract_by_identity(model, df_ab, "ab")
        a_dup, b_dup = _extract_by_identity(model, df_ba_dup, "ba_dup")
        a_rel, b_rel = _extract_by_identity(reloaded, df_ab, "reloaded_ab")

        self.assertEqual(len(a_alone), 1)
        self.assertEqual(len(b_alone), 1)
        self.assertEqual(len(a_ab), 1)
        self.assertEqual(len(b_ab), 1)
        self.assertEqual(len(a_dup), 2)
        self.assertEqual(len(b_dup), 2)
        self.assertEqual(len(a_rel), 1)
        self.assertEqual(len(b_rel), 1)

        ref_a_bytes = a_alone[0][1]
        ref_b_bytes = b_alone[0][1]

        for label, entries, exp_arr, exp_png, ref_bytes in (
            ("A", a_alone + a_ab + a_dup + a_rel, expected_a, oracle_png_a, ref_a_bytes),
            ("B", b_alone + b_ab + b_dup + b_rel, expected_b, oracle_png_b, ref_b_bytes),
        ):
            for k, (arr, raw_bytes, png_arr) in enumerate(entries):
                self.assertEqual(arr.dtype, np.float64, (label, k))
                self.assertEqual(arr.shape, (4, 6), (label, k))
                np.testing.assert_array_equal(arr, exp_arr, err_msg=f"{label}[{k}] raster drift")
                self.assertEqual(raw_bytes, ref_bytes, f"{label}[{k}] NPY bytes drift")
                np.testing.assert_array_equal(png_arr, exp_png, err_msg=f"{label}[{k}] PNG drift")
                # Padding cell (1, 2) -> rows [2:4], cols [4:6] stays 255.0
                np.testing.assert_array_equal(arr[2:4, 4:6], np.full((2, 2), 255.0, dtype=np.float64))

        # Confirm B's unclipped NPY retains the negative float64 extreme (< 0.0),
        # while B's PNG saturates visually to [0, 255]
        self.assertLess(float(b_alone[0][0].min()), -1e38)

    # ------------------------------------------------------------------
    # F5: Persistence (save/load), refit invalidation, legacy & corrupt states
    # ------------------------------------------------------------------
    def test_f5_persistence_save_load_legacy_corrupt_and_refit_lifecycle(self):
        train_a = _make_train_df("classification", n_samples=8, n_features=4, seed=SEED_MAIN)
        train_b = _make_train_df("classification", n_samples=8, n_features=4, seed=SEED_ALT)
        train_b.iloc[:, :-1] = train_b.iloc[:, :-1] * 5.0 + 100.0
        probe = train_a.iloc[:3].copy()

        # Pre-fit guards
        fresh = IGTD(problem="classification", scale=[2, 2])
        with self.assertRaises(RuntimeError):
            _ = fresh.intensity_bounds_
        with self.assertRaises(RuntimeError):
            _ = fresh.fitted_state_

        # Fit A and save
        m_a = IGTD(
            problem="classification", transformer=None, scale=[2, 2],
            fea_dist_method="Euclidean", max_step=15, val_step=5, format="both", random_seed=1,
        )
        m_a.fit(train_a)
        state_a = m_a.fitted_state_
        pkl_a = self.root / "f5_a.pkl"
        m_a.saveHyperparameters(str(pkl_a))

        out_a = self.root / "f5_out_a"
        m_a.transform(probe, str(out_a))

        # Load A into fresh receiver AND into a previously fitted distinct receiver (m_b)
        m_b = IGTD(
            problem="classification", transformer=None, scale=[2, 2],
            fea_dist_method="Euclidean", max_step=15, val_step=5, format="both", random_seed=2,
        )
        m_b.fit(train_b)
        self.assertNotEqual(m_b.intensity_bounds_, m_a.intensity_bounds_)

        for tag, recv in (("fresh", IGTD(problem="classification", scale=[2, 2], format="npy")), ("prefitted", m_b)):
            recv.loadHyperparameters(str(pkl_a))
            self.assertEqual(recv.intensity_bounds_, state_a["intensity_bounds"])
            self.assertEqual(recv.fitted_state_["objective_value"], state_a["objective_value"])
            self.assertEqual(recv.fitted_state_["selected_permutation"], state_a["selected_permutation"])
            pd.testing.assert_frame_equal(recv.coordinates_, m_a.coordinates_)
            out_r = self.root / f"f5_out_{tag}"
            with patch.object(recv, "_fitAlg", side_effect=AssertionError("unexpected refit")):
                recv.transform(probe, str(out_r))
            man_a = pd.read_csv(out_a / "image_exports.csv")
            man_r = pd.read_csv(out_r / "image_exports.csv")
            for i in range(len(probe)):
                np.testing.assert_array_equal(
                    np.load(out_a / man_a.loc[i, "npy"], allow_pickle=False),
                    np.load(out_r / man_r.loc[i, "npy"], allow_pickle=False),
                )
                np.testing.assert_array_equal(
                    _decode_png(out_a / man_a.loc[i, "png"]),
                    _decode_png(out_r / man_r.loc[i, "png"]),
                )

        # Failed refit invalidates prior fitted state (including during preprocessing!) and valid refit recovers
        m_fail_pre = copy.deepcopy(m_a)
        m_fail_pre.transformer = _FailOnFitTransformer()
        with self.assertRaisesRegex(ValueError, "synthetic preprocessing failure"):
            m_fail_pre.fit(train_a)
        self.assertFalse(m_fail_pre._fitted)
        self.assertIsNone(m_fail_pre._intensity_bounds)
        self.assertIsNone(m_fail_pre._fit_objective_value)
        with self.assertRaises(RuntimeError):
            _ = m_fail_pre.intensity_bounds_
        with self.assertRaises(RuntimeError):
            _ = m_fail_pre.fitted_state_
        with self.assertRaises(RuntimeError):
            _ = m_fail_pre.coordinates_
        with self.assertRaises(RuntimeError):
            m_fail_pre.transform(probe, str(self.root / "f5_after_fail"))

        # Recovery via valid refit on train_b
        m_fail_pre.transformer = None
        m_fail_pre.fit(train_b)
        self.assertTrue(m_fail_pre._fitted)
        self.assertEqual(
            m_fail_pre.intensity_bounds_,
            (float(train_b.iloc[:, :-1].to_numpy().min()), float(train_b.iloc[:, :-1].to_numpy().max())),
        )

        # Legacy fitted pickle (no _intensity_bounds, no _fit_objective_value, no png_clip)
        with open(pkl_a, "rb") as fh:
            raw_a = pickle.load(fh)
        legacy_no_clip = {
            k: v for k, v in raw_a.items()
            if k not in ("_intensity_bounds", "_fit_objective_value", "png_clip", "_coord_layout_available")
        }
        pkl_legacy_no_clip = self.root / "f5_legacy_no_clip.pkl"
        with open(pkl_legacy_no_clip, "wb") as fh:
            pickle.dump(legacy_no_clip, fh)

        legacy_with_clip = dict(legacy_no_clip, png_clip="auto")
        pkl_legacy_with_clip = self.root / "f5_legacy_with_clip.pkl"
        with open(pkl_legacy_with_clip, "wb") as fh:
            pickle.dump(legacy_with_clip, fh)

        for tag, recv, pkl_leg, exp_clip in (
            ("fresh_no_clip", IGTD(format="both", png_clip=(0, 255)), pkl_legacy_no_clip, None),
            ("prefitted_no_clip", copy.deepcopy(m_a), pkl_legacy_no_clip, None),
            ("prefitted_with_clip", copy.deepcopy(m_a), pkl_legacy_with_clip, "auto"),
        ):
            recv.loadHyperparameters(str(pkl_leg))
            self.assertTrue(recv._fitted)
            self.assertEqual(recv.png_clip, exp_clip, tag)
            self.assertIsNone(recv.intensity_bounds_, tag)
            fs_leg = recv.fitted_state_
            self.assertEqual(fs_leg["intensity_bounds_status"], "unavailable")
            self.assertIsNone(fs_leg["intensity_bounds"])
            self.assertIsNone(fs_leg["objective_value"])
            self.assertEqual(fs_leg["layout_status"], "available")
            pd.testing.assert_frame_equal(fs_leg["coordinates"], m_a.coordinates_)
            # Transform MUST fail descriptively and write ZERO files (no [0, 1] or batch fallback)
            leg_dir = self.root / f"f5_leg_tr_{tag}"
            with self.assertRaisesRegex(RuntimeError, "intensity bounds"):
                recv.transform(probe, str(leg_dir))
            self.assertFalse(leg_dir.exists())

        # Incomplete legacy pickle (missing _features_mapping) -> layout_status='unavailable', coordinates_ fails
        incomplete_leg = {k: v for k, v in legacy_no_clip.items() if k != "_features_mapping"}
        pkl_inc = self.root / "f5_legacy_incomplete.pkl"
        with open(pkl_inc, "wb") as fh:
            pickle.dump(incomplete_leg, fh)
        recv_inc = copy.deepcopy(m_a)
        recv_inc.loadHyperparameters(str(pkl_inc))
        with self.assertRaises(RuntimeError):
            _ = recv_inc.coordinates_
        fs_inc = recv_inc.fitted_state_
        self.assertEqual(fs_inc["layout_status"], "unavailable")
        self.assertEqual(fs_inc["layout_unavailable_reason"], "coord_layout_unavailable")
        self.assertIsNone(fs_inc["coordinates"])
        self.assertIsNone(fs_inc["grid_shape"])
        self.assertIsNone(fs_inc["selected_permutation"])
        self.assertIsNone(fs_inc["best_record_index"])
        self.assertIsNone(fs_inc["intensity_bounds"])
        self.assertEqual(fs_inc["intensity_bounds_status"], "unavailable")

        # Pickle missing _fitted flag must NOT inherit _fitted=True from fitted receiver
        no_fitted_flag = {k: v for k, v in raw_a.items() if k != "_fitted"}
        pkl_no_flag = self.root / "f5_no_fitted_flag.pkl"
        with open(pkl_no_flag, "wb") as fh:
            pickle.dump(no_fitted_flag, fh)
        recv_nf = copy.deepcopy(m_a)
        recv_nf.loadHyperparameters(str(pkl_no_flag))
        self.assertFalse(recv_nf._fitted)
        with self.assertRaises(RuntimeError):
            _ = recv_nf.intensity_bounds_

        # Corrupt/partial pickles fail BEFORE mutating fitted receiver
        corrupt_cases = (
            ({"_intensity_bounds": [0.0, 1.0]}, TypeError),
            ({"_intensity_bounds": (0.0,)}, ValueError),
            ({"_intensity_bounds": (0.0, None)}, TypeError),
            ({"_intensity_bounds": (True, 1.0)}, TypeError),
            ({"_intensity_bounds": (1.0, 1.0)}, ValueError),
            ({"_intensity_bounds": (2.0, 1.0)}, ValueError),
            ({"_intensity_bounds": (float("nan"), 1.0)}, ValueError),
            ({"_intensity_bounds": (0.0, float("inf"))}, ValueError),
            ({"_intensity_bounds": (-1e308, 1e308)}, ValueError),
            ({"_fit_objective_value": float("nan")}, ValueError),
            ({"_fit_objective_value": float("inf")}, ValueError),
            ({"_fit_objective_value": True}, TypeError),
            ({"_fit_objective_value": "12.5"}, TypeError),
            ({"_fitted": "yes"}, TypeError),
        )
        for idx, (patch_fields, exc_cls) in enumerate(corrupt_cases):
            bad_state = dict(raw_a)
            bad_state.update(patch_fields)
            bad_pkl = self.root / f"f5_corrupt_{idx}.pkl"
            with open(bad_pkl, "wb") as fh:
                pickle.dump(bad_state, fh)
            guarded = copy.deepcopy(m_a)
            guarded._sentinel_guard = "untouched"
            before_keys = set(guarded.__dict__)
            before_bounds = guarded.intensity_bounds_
            with self.assertRaises(exc_cls, msg=f"corrupt case {idx}: {patch_fields}"):
                guarded.loadHyperparameters(str(bad_pkl))
            self.assertEqual(set(guarded.__dict__), before_keys)
            self.assertEqual(guarded._sentinel_guard, "untouched")
            self.assertEqual(guarded.intensity_bounds_, before_bounds)

    # ------------------------------------------------------------------
    # F5 (P1-I-02): Partial persisted states, receiver non-contamination & transform preflight
    # ------------------------------------------------------------------
    def test_f5_partial_state_rejection_and_receiver_non_contamination(self):
        """Verify P1-I-02: partial or layout-incoherent fitted pickles with valid bounds
        are rejected strictly BEFORE mutating a fresh or previously fitted receiver,
        complete loads overwrite without mixing, and transform preflight blocks invalid
        bounds/layout before invoking transformer or creating directories."""
        # Model A: classification, scale=[2, 3] (5 features), zoom=2, gray, StandardScaler
        train_a = _make_train_df("classification", n_samples=10, n_features=5, seed=SEED_MAIN)
        probe_a = train_a.iloc[:2].copy()
        model_a = IGTD(
            problem="classification",
            transformer=StandardScaler(),
            scale=[2, 3],
            fea_dist_method="Euclidean",
            max_step=15,
            val_step=5,
            zoom=2,
            format="both",
            cmap="gray",
            random_seed=1,
        )
        model_a.fit(train_a)
        pkl_a = self.root / "f5_p2_a.pkl"
        model_a.saveHyperparameters(str(pkl_a))
        out_a_ref = self.root / "f5_p2_a_ref"
        model_a.transform(probe_a, str(out_a_ref))
        man_a = pd.read_csv(out_a_ref / "image_exports.csv")
        ref_a_npy = [np.load(out_a_ref / p, allow_pickle=False) for p in man_a["npy"]]
        ref_a_png = [_decode_png(out_a_ref / p) for p in man_a["png"]]

        # Model B (previously fitted distinct receiver): unsupervised, scale=[2, 2] (4 features),
        # zoom=1, viridis, MinMaxScaler(feature_range=(-2, 3)) on [100, 200]
        train_b = _make_train_df("unsupervised", n_samples=8, n_features=4, seed=SEED_ALT) * 10.0 + 100.0
        probe_b = train_b.iloc[:2].copy()
        model_b = IGTD(
            problem="unsupervised",
            transformer=MinMaxScaler(feature_range=(-2, 3)),
            scale=[2, 2],
            fea_dist_method="Euclidean",
            max_step=15,
            val_step=5,
            zoom=1,
            format="both",
            cmap="viridis",
            random_seed=7,
        )
        model_b.fit(train_b)
        b_snap_before = model_b.fitted_state_
        b_bounds_before = model_b.intensity_bounds_
        b_tr_min = model_b.transformer.data_min_.copy()
        b_tr_max = model_b.transformer.data_max_.copy()
        out_b_before = self.root / "f5_p2_b_before"
        model_b.transform(probe_b, str(out_b_before))
        man_b0 = pd.read_csv(out_b_before / "image_exports.csv")
        ref_b_npy = [np.load(out_b_before / p, allow_pickle=False) for p in man_b0["npy"]]
        ref_b_png = [_decode_png(out_b_before / p) for p in man_b0["png"]]

        # Verify A and B are genuinely distinct in bounds, layout, and transformer
        self.assertNotEqual(model_a.intensity_bounds_, b_bounds_before)
        self.assertNotEqual(model_a.fitted_state_["grid_shape"], b_snap_before["grid_shape"])
        self.assertNotEqual(model_a.fitted_state_["transformer_type"], b_snap_before["transformer_type"])

        with open(pkl_a, "rb") as fh:
            raw_a = pickle.load(fh)

        # 1. Remove each essential key individually from raw_a
        essential_keys = (
            "transformer",
            "scale",
            "coordinate",
            "index",
            "min_id",
            "_features_mapping",
            "zoom",
            "problem",
            "format",
            "cmap",
        )
        invalid_cases = []
        for missing_key in essential_keys:
            d = dict(raw_a)
            d.pop(missing_key, None)
            invalid_cases.append((f"missing_{missing_key}", d, (ValueError, TypeError)))

        # 2. Layout / flag / config incoherences with valid _intensity_bounds
        bad_map = raw_a["_features_mapping"].copy()
        bad_map.iloc[0, bad_map.columns.get_loc("row")], bad_map.iloc[1, bad_map.columns.get_loc("row")] = (
            bad_map.iloc[1, bad_map.columns.get_loc("row")],
            bad_map.iloc[0, bad_map.columns.get_loc("row")],
        )
        bad_map.iloc[0, bad_map.columns.get_loc("column")], bad_map.iloc[1, bad_map.columns.get_loc("column")] = (
            bad_map.iloc[1, bad_map.columns.get_loc("column")],
            bad_map.iloc[0, bad_map.columns.get_loc("column")],
        )
        bad_perm = np.array(raw_a["index"], copy=True)
        bad_perm[raw_a["min_id"], 0] = bad_perm[raw_a["min_id"], 1]

        invalid_cases.extend(
            [
                ("coord_flag_false", dict(raw_a, _coord_layout_available=False), (ValueError,)),
                ("coord_flag_nonbool", dict(raw_a, _coord_layout_available="true"), (TypeError,)),
                ("discordant_features_mapping", dict(raw_a, _features_mapping=bad_map), (ValueError,)),
                ("coordinate_list_container", dict(raw_a, coordinate=list(raw_a["coordinate"])), (ValueError,)),
                (
                    "coordinate_oob",
                    dict(raw_a, coordinate=(np.array([0, 0, 0, 1, 9]), raw_a["coordinate"][1].copy())),
                    (ValueError,),
                ),
                ("invalid_permutation", dict(raw_a, index=bad_perm), (ValueError,)),
                ("index_list_2d", dict(raw_a, index=raw_a["index"].tolist()), (ValueError,)),
                ("index_float64", dict(raw_a, index=raw_a["index"].astype(np.float64)), (ValueError,)),
                ("index_object_dtype", dict(raw_a, index=raw_a["index"].astype(object)), (ValueError,)),
                ("min_id_oob", dict(raw_a, min_id=999), (ValueError,)),
                ("zoom_zero", dict(raw_a, zoom=0), (ValueError,)),
                ("noncallable_transformer", dict(raw_a, transformer="not_a_transformer"), (TypeError,)),
                ("invalid_cmap", dict(raw_a, cmap="nonexistent_cmap_xyz"), (ValueError,)),
                ("invalid_problem", dict(raw_a, problem="unknown_problem"), (ValueError,)),
            ]
        )

        for name, payload, exc_types in invalid_cases:
            p = self.root / f"f5_p2_bad_{name}.pkl"
            with open(p, "wb") as fh:
                pickle.dump(payload, fh)

            # Fresh receiver: must fail and stay unfitted
            fresh = IGTD()
            with self.assertRaises(exc_types, msg=f"fresh/{name}"):
                fresh.loadHyperparameters(str(p))
            self.assertFalse(fresh._fitted, name)
            with self.assertRaises(RuntimeError):
                _ = fresh.intensity_bounds_
            with self.assertRaises(RuntimeError):
                _ = fresh.fitted_state_

            # Previously fitted receiver B: must fail BEFORE mutation and preserve observable state
            recv_b = copy.deepcopy(model_b)
            with self.assertRaises(exc_types, msg=f"prefitted/{name}"):
                recv_b.loadHyperparameters(str(p))
            self.assertTrue(recv_b._fitted, name)
            self.assertEqual(recv_b.intensity_bounds_, b_bounds_before, name)
            snap_after = recv_b.fitted_state_
            self.assertEqual(snap_after["grid_shape"], b_snap_before["grid_shape"], name)
            self.assertEqual(snap_after["transformer_type"], b_snap_before["transformer_type"], name)
            self.assertEqual(snap_after["selected_permutation"], b_snap_before["selected_permutation"], name)
            self.assertEqual(snap_after["objective_value"], b_snap_before["objective_value"], name)
            pd.testing.assert_frame_equal(snap_after["coordinates"], b_snap_before["coordinates"])
            np.testing.assert_array_equal(recv_b.transformer.data_min_, b_tr_min)
            np.testing.assert_array_equal(recv_b.transformer.data_max_, b_tr_max)

        # Verify B's transform output is still identical after a rejected load attempt
        recv_b_post = copy.deepcopy(model_b)
        with self.assertRaises(ValueError):
            recv_b_post.loadHyperparameters(str(self.root / "f5_p2_bad_missing_transformer.pkl"))
        out_b_after = self.root / "f5_p2_b_after"
        recv_b_post.transform(probe_b, str(out_b_after))
        man_b1 = pd.read_csv(out_b_after / "image_exports.csv")
        for i in range(len(probe_b)):
            np.testing.assert_array_equal(
                np.load(out_b_after / man_b1.loc[i, "npy"], allow_pickle=False), ref_b_npy[i]
            )
            np.testing.assert_array_equal(_decode_png(out_b_after / man_b1.loc[i, "png"]), ref_b_png[i])

        # 3. Complete load of A onto previously fitted B overwrites cleanly with zero mixing
        recv_a_on_b = copy.deepcopy(model_b)
        recv_a_on_b.loadHyperparameters(str(pkl_a))
        self.assertEqual(recv_a_on_b.problem, "classification")
        self.assertEqual(recv_a_on_b.cmap, "gray")
        self.assertEqual(recv_a_on_b.zoom, 2)
        self.assertEqual(recv_a_on_b.intensity_bounds_, model_a.intensity_bounds_)
        self.assertEqual(recv_a_on_b.fitted_state_["transformer_type"], "sklearn.preprocessing._data.StandardScaler")
        out_a_on_b = self.root / "f5_p2_a_on_b"
        with patch.object(recv_a_on_b, "_fitAlg", side_effect=AssertionError("unexpected refit")):
            recv_a_on_b.transform(probe_a, str(out_a_on_b))
        man_ab = pd.read_csv(out_a_on_b / "image_exports.csv")
        for i in range(len(probe_a)):
            np.testing.assert_array_equal(
                np.load(out_a_on_b / man_ab.loc[i, "npy"], allow_pickle=False), ref_a_npy[i]
            )
            np.testing.assert_array_equal(_decode_png(out_a_on_b / man_ab.loc[i, "png"]), ref_a_png[i])

        # 4. Complete load with explicit transformer=None onto fitted B (must NOT inherit B's scaler)
        model_a_none = IGTD(
            problem="classification",
            transformer=None,
            scale=[2, 3],
            fea_dist_method="Euclidean",
            max_step=15,
            val_step=5,
            zoom=1,
            format="both",
            random_seed=1,
        )
        model_a_none.fit(train_a)
        pkl_a_none = self.root / "f5_p2_a_none.pkl"
        model_a_none.saveHyperparameters(str(pkl_a_none))
        out_a_none_ref = self.root / "f5_p2_a_none_ref"
        model_a_none.transform(probe_a, str(out_a_none_ref))
        man_an = pd.read_csv(out_a_none_ref / "image_exports.csv")

        recv_none_on_b = copy.deepcopy(model_b)
        recv_none_on_b.loadHyperparameters(str(pkl_a_none))
        self.assertIsNone(recv_none_on_b.transformer)
        self.assertIsNone(recv_none_on_b.fitted_state_["transformer_type"])
        out_none_on_b = self.root / "f5_p2_none_on_b"
        recv_none_on_b.transform(probe_a, str(out_none_on_b))
        man_nb = pd.read_csv(out_none_on_b / "image_exports.csv")
        for i in range(len(probe_a)):
            np.testing.assert_array_equal(
                np.load(out_none_on_b / man_nb.loc[i, "npy"], allow_pickle=False),
                np.load(out_a_none_ref / man_an.loc[i, "npy"], allow_pickle=False),
            )

        # 5. Transform preflight guard: blocks BEFORE calling transformer.transform or creating folder
        #    (a) Legacy fitted pickle without bounds
        legacy_no_bounds = {
            k: v for k, v in raw_a.items()
            if k not in ("_intensity_bounds", "_fit_objective_value", "png_clip")
        }
        pkl_leg = self.root / "f5_p2_leg_preflight.pkl"
        with open(pkl_leg, "wb") as fh:
            pickle.dump(legacy_no_bounds, fh)
        recv_leg = copy.deepcopy(model_b)
        recv_leg.loadHyperparameters(str(pkl_leg))
        out_leg_blocked = self.root / "f5_p2_leg_blocked"
        with patch.object(recv_leg.transformer, "transform", side_effect=AssertionError("transformer invoked")):
            with self.assertRaisesRegex(RuntimeError, "intensity bounds"):
                recv_leg.transform(probe_a, str(out_leg_blocked))
        self.assertFalse(out_leg_blocked.exists())

        #    (b) Fitted model with valid bounds but unavailable/corrupted layout or non-renderer index
        bad_layout_model = copy.deepcopy(model_a)
        bad_layout_model._coord_layout_available = False
        out_lay_blocked = self.root / "f5_p2_layout_blocked"
        with patch.object(bad_layout_model.transformer, "transform", side_effect=AssertionError("transformer invoked")):
            with self.assertRaisesRegex(RuntimeError, "layout"):
                bad_layout_model.transform(probe_a, str(out_lay_blocked))
        self.assertFalse(out_lay_blocked.exists())

        for idx_tag, mutated_index in (
            ("list_2d", model_a.index.tolist()),
            ("float64", model_a.index.astype(np.float64)),
            ("object", model_a.index.astype(object)),
        ):
            bad_idx_model = copy.deepcopy(model_a)
            bad_idx_model.index = mutated_index
            out_idx_blocked = self.root / f"f5_p2_bad_idx_{idx_tag}"
            with patch.object(bad_idx_model.transformer, "transform", side_effect=AssertionError("transformer invoked")):
                with self.assertRaisesRegex(RuntimeError, "index"):
                    bad_idx_model.transform(probe_a, str(out_idx_blocked))
            self.assertFalse(out_idx_blocked.exists())

        #    (c) Authentic legacy pickle: neither a transformer nor its fit-time descriptor -> unknown provenance.
        #    (d) Twin that keeps only the donor's descriptor: it, never receiver B, is the provenance datum.
        #    Both are loaded onto fitted B, then resaved and loaded onto another copy of B.
        scaler_type = "sklearn.preprocessing._data.StandardScaler"
        self.assertEqual(raw_a["_fit_transformer_type"], scaler_type)
        self.assertNotEqual(b_snap_before["transformer_type"], scaler_type)
        dropped = ("scale", "transformer", "_coord_layout_available")
        inc_described = {k: v for k, v in legacy_no_bounds.items() if k not in dropped}
        inc_legacy = {k: v for k, v in inc_described.items() if k != "_fit_transformer_type"}
        self.assertEqual(set(inc_described) - set(inc_legacy), {"_fit_transformer_type"})
        for tag, payload, expected_type in (
            ("legacy", inc_legacy, None),
            ("described", inc_described, scaler_type),
        ):
            pkl_inc = self.root / f"f5_p2_inc_{tag}.pkl"
            with open(pkl_inc, "wb") as fh:
                pickle.dump(payload, fh)
            recv_inc = copy.deepcopy(model_b)
            recv_inc.loadHyperparameters(str(pkl_inc))
            pkl_resaved = self.root / f"f5_p2_inc_{tag}_resaved.pkl"
            recv_inc.saveHyperparameters(str(pkl_resaved))
            recv_again = copy.deepcopy(model_b)
            recv_again.loadHyperparameters(str(pkl_resaved))
            for stage, recv in (("load", recv_inc), ("resave", recv_again)):
                with self.subTest(incomplete_state=tag, stage=stage):
                    self.assertIsNone(recv.transformer)
                    fs_inc = recv.fitted_state_
                    self.assertEqual(fs_inc["transformer_type"], expected_type)
                    self.assertEqual(fs_inc["layout_status"], "unavailable")
                    self.assertIsNone(fs_inc["grid_shape"])
                    self.assertIsNone(fs_inc["coordinates"])
                    with self.assertRaises(RuntimeError):
                        _ = recv.coordinates_
                    out_inc_blocked = self.root / f"f5_p2_inc_{tag}_{stage}_blocked"
                    with self.assertRaisesRegex(RuntimeError, "intensity bounds"):
                        recv.transform(probe_a, str(out_inc_blocked))
                    self.assertFalse(out_inc_blocked.exists())

    # ------------------------------------------------------------------
    # F6: fitted_state_ schema, controlled optimizer semantics, defensive copies, zero side effects
    # ------------------------------------------------------------------
    def test_f6_fitted_state_schema_semantics_defensive_copies_and_no_side_effects(self):
        train_df = _make_train_df("unsupervised", n_samples=8, n_features=4, seed=SEED_MAIN)

        # 1. Controlled optimizer-return test: verify exact min_id, selected_permutation (NOT inverted),
        #    and objective_value from the SAME fit without re-running optimizer
        controlled_index = np.array(
            [
                [0, 1, 2, 3],
                [1, 0, 2, 3],
                [2, 0, 3, 1],  # min_id = 2 -> slot 0<-feat2, slot 1<-feat0, slot 2<-feat3, slot 3<-feat1
                [3, 2, 1, 0],
            ],
            dtype=int,
        )
        controlled_err = [42.0, 25.5, 17.25, 30.0]
        controlled_time = [0.0, 0.1, 0.2, 0.3]

        m_ctrl = IGTD(
            problem="unsupervised", transformer=None, scale=[2, 2],
            fea_dist_method="Euclidean", format="both", random_seed=1,
        )
        with patch.object(
            m_ctrl,
            "_IGTD__training",
            return_value=(controlled_index, controlled_err, controlled_time),
        ) as train_spy:
            m_ctrl.fit(train_df)
            self.assertEqual(train_spy.call_count, 1)

        snap = m_ctrl.fitted_state_
        expected_keys = {
            "method",
            "transformer_type",
            "feature_names",
            "coordinates",
            "spatial_metadata",
            "grid_shape",
            "layout_statistics",
            "layout_status",
            "layout_unavailable_reason",
            "intensity_bounds",
            "intensity_bounds_status",
            "selected_permutation",
            "best_record_index",
            "objective_value",
        }
        self.assertEqual(set(snap.keys()), expected_keys)
        self.assertEqual(snap["method"], "IGTD")
        self.assertIsNone(snap["transformer_type"])
        self.assertEqual(snap["feature_names"], ("f0", "f1", "f2", "f3"))
        self.assertEqual(snap["grid_shape"], (2, 2))
        self.assertEqual(snap["layout_status"], "available")
        self.assertIsNone(snap["layout_unavailable_reason"])
        self.assertEqual(snap["intensity_bounds_status"], "available")
        self.assertEqual(snap["intensity_bounds"], (0.0, 10.0))
        self.assertEqual(snap["best_record_index"], 2)
        self.assertIs(type(snap["best_record_index"]), int)
        self.assertEqual(snap["selected_permutation"], (2, 0, 3, 1))
        self.assertEqual(snap["objective_value"], 17.25)
        self.assertIs(type(snap["objective_value"]), float)

        # Verify pixel-slot -> feature correspondence (NOT inverted!) against coordinates_
        # slot 0=(0,0)<-f2, slot 1=(0,1)<-f0, slot 2=(1,0)<-f3, slot 3=(1,1)<-f1
        coords_ctrl = snap["coordinates"]
        pos_by_feat = {
            r["feature"]: (int(r["row"]), int(r["column"]))
            for _, r in coords_ctrl.iterrows()
        }
        self.assertEqual(pos_by_feat, {"f2": (0, 0), "f0": (0, 1), "f3": (1, 0), "f1": (1, 1)})

        # 2. Real fit with default MinMaxScaler
        m_real = IGTD(
            problem="unsupervised", scale=[2, 3], fea_dist_method="Euclidean",
            max_step=15, val_step=5, format="both", random_seed=1,
        )
        m_real.fit(train_df)
        fs1 = m_real.fitted_state_
        self.assertEqual(fs1["transformer_type"], "sklearn.preprocessing._data.MinMaxScaler")
        self.assertEqual(fs1["grid_shape"], (2, 3))
        self.assertEqual(fs1["layout_statistics"], m_real.layout_statistics_)
        self.assertEqual(fs1["spatial_metadata"], m_real.spatial_metadata_)
        pd.testing.assert_frame_equal(fs1["coordinates"], m_real.coordinates_)
        self.assertIsInstance(fs1["objective_value"], float)
        self.assertTrue(np.isfinite(fs1["objective_value"]))

        # No forbidden objects (no transformer instance, no raw arrays, no __dict__ dump)
        for val in fs1.values():
            self.assertNotIsInstance(val, MinMaxScaler)
        for forbidden_key in ("__dict__", "corr", "ranking_feature", "ranking_image", "index", "err", "run_time", "transformer"):
            self.assertNotIn(forbidden_key, fs1)

        # 3. Defensive copies: mutating snapshot never affects model or second snapshot
        fs1["method"] = "MUTATED"
        fs1["coordinates"].loc[0, "row"] = 999
        fs1["coordinates"]["injected"] = 1
        fs1["spatial_metadata"]["logical_shape"] = (999, 999)
        fs1["layout_statistics"]["n_features"] = 999

        fs2 = m_real.fitted_state_
        self.assertEqual(fs2["method"], "IGTD")
        self.assertNotEqual(int(fs2["coordinates"].loc[0, "row"]), 999)
        self.assertNotIn("injected", fs2["coordinates"].columns)
        self.assertEqual(fs2["spatial_metadata"]["logical_shape"], (2, 3))
        self.assertEqual(fs2["layout_statistics"]["n_features"], 4)

        # 4. Read-only properties reject assignment
        with self.assertRaises(AttributeError):
            m_real.intensity_bounds_ = (0.0, 1.0)
        with self.assertRaises(AttributeError):
            m_real.fitted_state_ = {}

        # 5. Zero side effects on global RNG, fit/transform, and filesystem
        np.random.seed(12345)
        rng_before = np.random.get_state()
        files_before = set(self.root.rglob("*"))
        with patch.object(m_real, "_fitAlg", side_effect=AssertionError("fit called")), patch.object(
            m_real, "_transformAlg", side_effect=AssertionError("transform called")
        ):
            _ = m_real.intensity_bounds_
            _ = m_real.fitted_state_
        rng_after = np.random.get_state()
        self.assertEqual(rng_before[0], rng_after[0])
        np.testing.assert_array_equal(rng_before[1], rng_after[1])
        self.assertEqual(rng_before[2:], rng_after[2:])
        self.assertEqual(set(self.root.rglob("*")), files_before)

        # 6. Stability across transforms
        out_t1 = self.root / "f6_t1"
        out_t2 = self.root / "f6_t2"
        m_real.transform(train_df.iloc[:2], str(out_t1))
        m_real.transform(train_df.iloc[2:5] * 3.0, str(out_t2))
        fs3 = m_real.fitted_state_
        self.assertEqual(fs3["intensity_bounds"], fs2["intensity_bounds"])
        self.assertEqual(fs3["selected_permutation"], fs2["selected_permutation"])
        self.assertEqual(fs3["best_record_index"], fs2["best_record_index"])
        self.assertEqual(fs3["objective_value"], fs2["objective_value"])
        pd.testing.assert_frame_equal(fs3["coordinates"], fs2["coordinates"])

        # 7. In-memory corruption raises RuntimeError (never masked)
        m_corrupt = copy.deepcopy(m_real)
        m_corrupt._intensity_bounds = (1.0, 1.0)
        with self.assertRaises(RuntimeError):
            _ = m_corrupt.intensity_bounds_
        with self.assertRaises(RuntimeError):
            _ = m_corrupt.fitted_state_

        m_corrupt2 = copy.deepcopy(m_real)
        m_corrupt2._fit_objective_value = float("nan")
        with self.assertRaises(RuntimeError):
            _ = m_corrupt2.fitted_state_


if __name__ == "__main__":
    unittest.main()
