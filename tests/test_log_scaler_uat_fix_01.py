"""Focused unit tests for TINTOlib 1.4.1 UAT-FIX-01 (LogScaler lower saturation)."""

from __future__ import annotations

import pathlib
import pickle
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

from TINTOlib.fotomics import Fotomics
from TINTOlib.utils.LogScaler import LogScaler


def _historical_log_scaler_transform(X, min_by_feature, max_norm):
    """Independent reference of pre-fix LogScaler.transform formula on strictly positive z."""
    x_norm_clipped = np.log(X + np.abs(min_by_feature) + 1).clip(0, None)
    return (x_norm_clipped / max_norm).clip(0, 1)


class TestLogScalerUatFix01(unittest.TestCase):
    """Six targeted regression & contract tests for LogScaler lower saturation."""

    def test_dataframe_and_ndarray_lower_saturation_across_z_regions(self):
        # Train matrix with negative, zero, and positive per-feature minima
        train_arr = np.array(
            [
                [-0.5, 0.0, 2.0],
                [0.25, 1.5, 4.0],
                [1.5, 3.0, 6.0],
            ],
            dtype=np.float64,
        )
        cols = ["feat_neg", "feat_zero", "feat_pos"]
        train_df = pd.DataFrame(train_arr, columns=cols, index=["tr0", "tr1", "tr2"])

        # Minima: [-0.5, 0.0, 2.0] => abs(min)+1 = [1.5, 1.0, 3.0]
        # Construct holdout spanning z < 0, z == 0, 0 < z < 1, z == 1, z > 1, and upper-clip (> max_train)
        holdout_arr = np.array(
            [
                [-2.0, -0.5, -4.0],   # z = [-0.5, 0.5, -1.0]   (<0, in (0,1), <0)
                [-1.5, -1.0, -3.0],   # z = [0.0, 0.0, 0.0]     (exact z == 0)
                [-1.0, -0.25, -2.5],  # z = [0.5, 0.75, 0.5]    (0 < z < 1)
                [-0.5, 0.0, -2.0],    # z = [1.0, 1.0, 1.0]     (exact z == 1)
                [0.5, 1.0, 2.0],      # z = [2.0, 2.0, 5.0]     (z > 1, in-range)
                [100.0, 100.0, 100.0],  # upper-clipped to 1.0
            ],
            dtype=np.float64,
        )
        ho_index = ["h0", "h1", "h2", "h3", "h4", "h5"]
        holdout_df = pd.DataFrame(holdout_arr, columns=cols, index=ho_index)

        # 1. DataFrame path
        ho_df_orig = holdout_df.copy(deep=True)
        sc_df = LogScaler().fit(train_df)
        with warnings.catch_warnings(record=True) as caught_df:
            warnings.simplefilter("always", RuntimeWarning)
            out_df = sc_df.transform(holdout_df)

        self.assertEqual(len(caught_df), 0, f"Unexpected RuntimeWarning on finite DataFrame: {caught_df}")
        self.assertIsInstance(out_df, pd.DataFrame)
        self.assertEqual(list(out_df.columns), cols)
        self.assertEqual(list(out_df.index), ho_index)
        self.assertEqual(out_df.shape, holdout_df.shape)
        self.assertTrue(np.all(np.isfinite(out_df.to_numpy())), "DataFrame output must be strictly finite")
        self.assertTrue(np.all((out_df.to_numpy() >= 0.0) & (out_df.to_numpy() <= 1.0)))
        # First 4 rows all have z <= 1 => exact 0.0 saturation
        np.testing.assert_array_equal(out_df.iloc[:4].to_numpy(), np.zeros((4, 3), dtype=np.float64))
        # Row 4 strictly in (0, 1)
        self.assertTrue(np.all((out_df.iloc[4].to_numpy() > 0.0) & (out_df.iloc[4].to_numpy() <= 1.0)))
        # Row 5 upper-clipped to exact 1.0
        np.testing.assert_array_equal(out_df.iloc[5].to_numpy(), np.ones(3, dtype=np.float64))
        # Input DataFrame must not be mutated
        pd.testing.assert_frame_equal(holdout_df, ho_df_orig)

        # 2. ndarray float64 and float32 paths
        for dt in (np.float64, np.float32):
            tr_a = train_arr.astype(dt)
            ho_a = holdout_arr.astype(dt)
            ho_a_copy = ho_a.copy()
            sc_a = LogScaler().fit(tr_a)
            with warnings.catch_warnings(record=True) as caught_a:
                warnings.simplefilter("always", RuntimeWarning)
                out_a = sc_a.transform(ho_a)

            self.assertEqual(len(caught_a), 0, f"Unexpected RuntimeWarning on finite {dt}: {caught_a}")
            self.assertIsInstance(out_a, np.ndarray)
            self.assertEqual(out_a.shape, ho_a.shape)
            self.assertEqual(out_a.dtype, dt)
            self.assertTrue(np.all(np.isfinite(out_a)))
            self.assertTrue(np.all((out_a >= 0.0) & (out_a <= 1.0)))
            np.testing.assert_array_equal(out_a[:4], np.zeros((4, 3), dtype=dt))
            np.testing.assert_array_equal(out_a[5], np.ones(3, dtype=dt))
            np.testing.assert_array_equal(ho_a, ho_a_copy)

    def test_exact_equivalence_vs_historical_formula_on_positive_domain(self):
        rng = np.random.default_rng(14101)
        train_arr = rng.uniform(-0.8, 3.5, size=(24, 5))
        cols = [f"f{i}" for i in range(5)]
        train_df = pd.DataFrame(train_arr, columns=cols)

        min_tr = train_arr.min(axis=0)
        max_norm = float(np.max(np.log(train_arr + np.abs(min_tr) + 1)))
        self.assertGreater(max_norm, 0.0, "Reference denominator must be strictly positive")

        # Build holdout strictly in z > 0 covering 0 < z < 1, z == 1, z > 1, and upper clip
        shift = np.abs(min_tr) + 1.0
        z_targets = np.vstack(
            [
                np.full(5, 0.05),   # 0 < z < 1
                np.full(5, 0.75),   # 0 < z < 1
                np.full(5, 1.0),    # exact z == 1
                np.linspace(1.2, 4.5, 5),   # z > 1 in-range
                np.full(5, 500.0),  # upper-clipped > max_norm
            ]
        )
        holdout_arr = z_targets - shift
        self.assertTrue(np.all(holdout_arr + np.abs(min_tr) + 1 > 0.0))
        holdout_df = pd.DataFrame(holdout_arr, columns=cols, index=range(10, 15))

        # Verify bit-for-bit equality on ndarray
        sc_arr = LogScaler().fit(train_arr)
        min_before = sc_arr._LogScaler__min_by_feature.copy()
        max_before = sc_arr._LogScaler__max_by_feature_normalized
        ho_arr_before = holdout_arr.copy()

        got_arr = sc_arr.transform(holdout_arr)
        ref_arr = _historical_log_scaler_transform(holdout_arr, min_tr, max_norm)
        self.assertTrue(
            np.array_equal(got_arr, ref_arr),
            f"Expected bit-exact parity vs historical formula on z>0; max_diff={np.max(np.abs(got_arr - ref_arr))}",
        )
        np.testing.assert_array_equal(sc_arr._LogScaler__min_by_feature, min_before)
        self.assertEqual(sc_arr._LogScaler__max_by_feature_normalized, max_before)
        np.testing.assert_array_equal(holdout_arr, ho_arr_before)

        # Verify bit-for-bit equality on DataFrame
        sc_df = LogScaler().fit(train_df)
        got_df = sc_df.transform(holdout_df)
        ref_df = _historical_log_scaler_transform(
            holdout_df, train_df.min(axis=0), sc_df._LogScaler__max_by_feature_normalized
        )
        self.assertTrue(
            np.array_equal(got_df.to_numpy(), ref_df.to_numpy()),
            "Expected bit-exact DataFrame parity vs historical formula on z>0",
        )
        self.assertEqual(list(got_df.index), list(holdout_df.index))
        self.assertEqual(list(got_df.columns), list(holdout_df.columns))

    def test_pickle_persistence_preserves_private_state_and_fix(self):
        # Unfitted & feature-count mismatch contracts
        unfitted = LogScaler()
        with self.assertRaises(ValueError):
            unfitted.transform(np.zeros((2, 3)))

        train_df = pd.DataFrame({"a": [-0.4, 0.6, 2.0], "b": [0.1, 1.1, 3.0]})
        scaler = LogScaler().fit(train_df)
        expected_attrs = {
            "_LogScaler__min_by_feature",
            "_LogScaler__max_by_feature_normalized",
            "_LogScaler__fitted",
        }
        self.assertEqual(set(scaler.__dict__.keys()), expected_attrs)

        with self.assertRaises(ValueError):
            scaler.transform(pd.DataFrame({"a": [0.0], "b": [0.0], "c": [0.0]}))

        # Local synthetic pickle round-trip (only locally generated object)
        payload = pickle.dumps(scaler)
        restored = pickle.loads(payload)
        self.assertEqual(set(restored.__dict__.keys()), expected_attrs)

        valid_ho = pd.DataFrame({"a": [-0.2, 1.0], "b": [0.2, 2.5]})
        below_ho = pd.DataFrame({"a": [-5.0, -1.4], "b": [-2.0, -1.1]})

        pd.testing.assert_frame_equal(restored.transform(valid_ho), scaler.transform(valid_ho))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            out_below = restored.transform(below_ho)
        self.assertEqual(len(caught), 0)
        np.testing.assert_array_equal(out_below.to_numpy(), np.zeros((2, 2), dtype=np.float64))

    def test_nonfinite_inputs_not_silently_masked_at_lower_bound(self):
        train_arr = np.array([[-0.5, 0.0], [1.0, 2.0], [2.5, 4.0]], dtype=np.float64)
        cols = ["c0", "c1"]
        train_df = pd.DataFrame(train_arr, columns=cols)

        # Row 0: NaN and -inf; Row 1: finite z<0 and +inf
        ho_arr = np.array(
            [
                [np.nan, -np.inf],
                [-10.0, np.inf],
            ],
            dtype=np.float64,
        )

        # DataFrame
        out_df = LogScaler().fit(train_df).transform(pd.DataFrame(ho_arr, columns=cols, index=["r0", "r1"]))
        self.assertTrue(np.isnan(out_df.loc["r0", "c0"]), "NaN input must remain NaN")
        self.assertTrue(np.isnan(out_df.loc["r0", "c1"]), "-inf input must NOT be masked to 0.0")
        self.assertEqual(out_df.loc["r1", "c0"], 0.0, "Finite z<=0 must saturate to 0.0")
        # Preexisting upper .clip(0, 1) maps +inf -> 1.0 (preserved intentionally)
        self.assertEqual(out_df.loc["r1", "c1"], 1.0)

        # ndarray float64 and float32
        for dt in (np.float64, np.float32):
            out_a = LogScaler().fit(train_arr.astype(dt)).transform(ho_arr.astype(dt))
            self.assertEqual(out_a.dtype, dt)
            self.assertTrue(np.isnan(out_a[0, 0]), f"NaN input must remain NaN for {dt}")
            self.assertTrue(np.isnan(out_a[0, 1]), f"-inf input must NOT be masked to 0.0 for {dt}")
            self.assertEqual(float(out_a[1, 0]), 0.0)
            self.assertEqual(float(out_a[1, 1]), 1.0)

    def test_fotomics_multiclass_seed206_negative_log_arg_regression(self):
        # 1. Exact numerical witness from UAT02-314-FOTOMICS multiclass seed 206 (f11)
        min_train_f11 = -0.3258615020617306
        x_ho_f11 = -1.3562019996348331
        z_val = x_ho_f11 + abs(min_train_f11) + 1.0
        self.assertLess(z_val, 0.0)

        tr_witness = pd.DataFrame({"f11": [min_train_f11, 0.5, 2.5], "f0": [0.0, 1.0, 2.0]})
        ho_witness = pd.DataFrame({"f11": [x_ho_f11], "f0": [0.5]})
        sc = LogScaler().fit(tr_witness)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            res_w = sc.transform(ho_witness)
        self.assertEqual(len(caught), 0)
        self.assertTrue(np.all(np.isfinite(res_w.to_numpy())))
        self.assertEqual(float(res_w["f11"].iloc[0]), 0.0)

        # 2. End-to-end Fotomics format='both' with out-of-range negative holdout triggering z < 0
        rng = np.random.default_rng(20601)
        x_tr = rng.uniform(-0.3, 1.5, size=(24, 12))
        y_tr = np.arange(24) % 3
        df_tr = pd.DataFrame(x_tr, columns=[f"f{i}" for i in range(12)])
        df_tr["target"] = y_tr

        x_ho = rng.uniform(-0.2, 1.2, size=(6, 12))
        x_ho[2, 11] = -2.5  # guarantees z = -2.5 + abs(min_tr) + 1 < 0
        df_ho = pd.DataFrame(x_ho, columns=[f"f{i}" for i in range(12)])
        df_ho["target"] = np.arange(6) % 3

        with tempfile.TemporaryDirectory(prefix="tinto_logscaler_fix01_") as tmp:
            out_dir = pathlib.Path(tmp) / "fotomics_both"
            model = Fotomics(image_dim=6, problem="classification", random_seed=205, format="both")
            model.fit(df_tr)
            with warnings.catch_warnings(record=True) as caught_f:
                warnings.simplefilter("always", RuntimeWarning)
                model.transform(df_ho, str(out_dir))

            log_warnings = [w for w in caught_f if "log" in str(w.message).lower()]
            self.assertEqual(len(log_warnings), 0, f"Unexpected log RuntimeWarning in Fotomics: {log_warnings}")
            manifest = pd.read_csv(out_dir / "image_exports.csv")
            self.assertEqual(len(manifest), 6)
            for rel_npy in manifest["npy"]:
                arr = np.load(out_dir / rel_npy, allow_pickle=False)
                self.assertEqual(arr.dtype, np.float64)
                self.assertTrue(np.all(np.isfinite(arr)), f"Non-finite value in {rel_npy}")

    def test_fit_does_not_mutate_and_holdout_does_not_refit_min(self):
        train_df = pd.DataFrame({"x0": [-0.2, 0.5, 1.8], "x1": [0.1, 0.9, 2.4]})
        train_copy = train_df.copy(deep=True)
        sc = LogScaler().fit(train_df)
        pd.testing.assert_frame_equal(train_df, train_copy)

        min_orig = sc._LogScaler__min_by_feature.copy()
        max_orig = sc._LogScaler__max_by_feature_normalized
        baseline = sc.transform(train_df)

        extreme_ho = pd.DataFrame({"x0": [-1e4, -50.0], "x1": [-1e4, -25.0]})
        out_ext = sc.transform(extreme_ho)
        np.testing.assert_array_equal(out_ext.to_numpy(), np.zeros((2, 2), dtype=np.float64))

        # Fitted state must remain identical to TRAIN-only fit
        pd.testing.assert_series_equal(sc._LogScaler__min_by_feature, min_orig)
        self.assertEqual(sc._LogScaler__max_by_feature_normalized, max_orig)
        pd.testing.assert_frame_equal(sc.transform(train_df), baseline)


if __name__ == "__main__":
    unittest.main()
