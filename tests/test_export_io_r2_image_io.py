"""EXPORT-IO-R2 synthetic tests for TINTOlib.utils.image_io.

Prepared statically; NOT executed during static preparation.
Uses strictly synthetic in-memory/temporary fixtures (no real datasets,
no historical experiments, no network access, no MPI).
"""

from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from TINTOlib.utils import image_io as io
from TINTOlib.utils.image_io import (
    RasterScale,
    convert_images,
    load_image,
    load_images,
    npy_to_png,
    png_to_npy,
    save_raster,
)


class DiscreteConversionAndBatchTests(unittest.TestCase):
    """Exact discrete roundtrips (PNG uint8 <-> NPY uint8) and batch conversion."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib r2 image io ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def path(self, name):
        return self.root / name

    def test_png_to_npy_to_png_exact_roundtrip_l_rgb_rgba(self):
        for shape, expected_mode in (
            ((4, 6), "L"),
            ((4, 6, 3), "RGB"),
            ((4, 6, 4), "RGBA"),
        ):
            with self.subTest(shape=shape, mode=expected_mode):
                original = (
                    np.arange(int(np.prod(shape)), dtype=np.uint16) % 256
                ).astype(np.uint8).reshape(shape)
                src = self.path(f"src_{expected_mode}.png")
                mid = self.path(f"mid_{expected_mode}.npy")
                dst = self.path(f"dst {expected_mode}.png")
                with Image.fromarray(original) as im:
                    im.save(src, format="PNG")

                png_to_npy(src, mid, metadata=True)
                loaded = np.load(mid, allow_pickle=False)
                self.assertEqual(loaded.dtype, np.uint8)
                self.assertEqual(loaded.shape, shape)
                np.testing.assert_array_equal(loaded, original)

                layout = "HW" if original.ndim == 2 else "HWC"
                npy_to_png(mid, dst, layout=layout, mode="pixels", exact=True)
                with Image.open(dst) as im:
                    self.assertEqual(im.mode, expected_mode)
                    np.testing.assert_array_equal(np.array(im), original)

                meta = json.loads(Path(str(mid) + ".json").read_text(encoding="utf-8"))
                self.assertEqual(meta["representation"], "decoded_pixels")
                self.assertEqual(meta["source_png_mode"], expected_mode)
                self.assertEqual(meta["shape"], list(shape))

    def test_npy_to_png_to_npy_exact_roundtrip_hw_hwc_chw(self):
        cases = [
            ("HW", np.array([[0, 64, 255], [128, 1, 254]], dtype=np.uint8)),
            ("HWC", np.arange(36, dtype=np.uint8).reshape(3, 4, 3)),
            ("HWC_RGBA", np.arange(48, dtype=np.uint8).reshape(3, 4, 4)),
            ("CHW", np.arange(36, dtype=np.uint8).reshape(3, 3, 4)),
        ]
        for label, arr in cases:
            with self.subTest(case=label):
                layout = "HWC" if label == "HWC_RGBA" else label
                src = save_raster(arr, self.path(f"rt_{label}.npy"), layout=layout)
                mid = npy_to_png(src, self.path(f"rt_{label}.png"), layout=layout)
                dst = png_to_npy(
                    mid,
                    self.path(f"rt_{label}_back.npy"),
                    output_layout=layout,
                )
                back = np.load(dst, allow_pickle=False)
                self.assertEqual(back.dtype, np.uint8)
                np.testing.assert_array_equal(back, arr)

    def test_convert_images_recursive_preserves_hierarchy_and_ignores_other_files(self):
        src_dir = self.path("batch_src")
        (src_dir / "00").mkdir(parents=True)
        (src_dir / "01").mkdir(parents=True)

        img0 = np.array([[0, 255], [10, 200]], dtype=np.uint8)
        img1 = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        save_raster(img0, src_dir / "00" / "000000.png")
        save_raster(img1, src_dir / "01" / "000001.png", layout="HWC")
        # Non-PNG files must be ignored and untouched.
        csv_file = src_dir / "classification.csv"
        csv_file.write_text("images,values\n00/000000.png,0\n", encoding="utf-8")
        txt_file = src_dir / "00" / "notes.txt"
        txt_file.write_text("ignore me", encoding="utf-8")

        dst_npy = self.path("batch_npy")
        report = convert_images(
            src_dir,
            dst_npy,
            target_format="npy",
            recursive=True,
            manifest=True,
        )
        self.assertEqual(report["total_discovered"], 2)
        self.assertEqual(report["converted_count"], 2)
        self.assertEqual(report["error_count"], 0)
        self.assertEqual(report["ignored_count"], 2)
        self.assertEqual(
            [r["relative_destination"] for r in report["records"]],
            ["00/000000.npy", "01/000001.npy"],
        )
        # Originals remain intact and non-PNGs were not converted.
        self.assertTrue((src_dir / "00" / "000000.png").is_file())
        self.assertTrue((src_dir / "01" / "000001.png").is_file())
        self.assertFalse((dst_npy / "classification.csv").exists())
        self.assertFalse((dst_npy / "00" / "notes.txt").exists())
        self.assertTrue((dst_npy / "conversion_report.json").is_file())

        np.testing.assert_array_equal(
            np.load(dst_npy / "00" / "000000.npy", allow_pickle=False), img0
        )
        np.testing.assert_array_equal(
            np.load(dst_npy / "01" / "000001.npy", allow_pickle=False), img1
        )

        # Flat mode (recursive=False) ignores subdirectories.
        flat_dst = self.path("batch_flat")
        flat_report = convert_images(
            src_dir, flat_dst, target_format="npy", recursive=False
        )
        self.assertEqual(flat_report["total_discovered"], 0)
        self.assertEqual(flat_report["converted_count"], 0)

    def test_convert_images_overwrite_protection_and_error_reporting(self):
        src_dir = self.path("err_src")
        src_dir.mkdir()
        save_raster(np.array([[0, 128], [255, 64]], dtype=np.uint8), src_dir / "good.png")
        (src_dir / "corrupt.png").write_bytes(b"not-a-valid-png")

        dst_dir = self.path("err_dst")
        report = convert_images(
            src_dir, dst_dir, target_format="npy", stop_on_error=False
        )
        self.assertEqual(report["total_discovered"], 2)
        self.assertEqual(report["converted_count"], 1)
        self.assertEqual(report["error_count"], 1)
        self.assertEqual(report["errors"][0]["relative_source"], "corrupt.png")
        self.assertEqual(report["errors"][0]["error_type"], "ValueError")
        self.assertTrue((dst_dir / "good.npy").is_file())
        self.assertFalse((dst_dir / "corrupt.npy").exists())

        # Overwrite protection blocks re-running into populated dst_dir by default.
        with self.assertRaises(FileExistsError):
            convert_images(src_dir, dst_dir, target_format="npy", overwrite=False)

        # stop_on_error=True raises on first invalid file when writing to a fresh dir.
        with self.assertRaises(ValueError):
            convert_images(
                src_dir, self.path("err_stop"), target_format="npy", stop_on_error=True
            )

        # max_files guard triggers before writing anything.
        with self.assertRaises(ValueError):
            convert_images(
                src_dir, self.path("err_limit"), target_format="npy", max_files=1
            )
        self.assertFalse(self.path("err_limit").exists())

        # Nested destination inside source with recursive=True is rejected.
        with self.assertRaises(ValueError):
            convert_images(
                src_dir, src_dir / "nested", target_format="npy", recursive=True
            )

    def test_convert_images_batch_npy_to_png_linear_and_bounds(self):
        src_dir = self.path("float_batch_src")
        src_dir.mkdir()
        a = np.array([[0.0, 0.5], [0.25, 1.0]], dtype=np.float64)
        b = np.array([[-0.2, 0.5], [0.75, 1.3]], dtype=np.float64)
        save_raster(a, src_dir / "000000.npy")
        save_raster(b, src_dir / "000001.npy")

        dst_err = self.path("float_batch_err")
        rep_err = convert_images(
            src_dir,
            dst_err,
            target_format="png",
            mode="linear",
            bounds=(0.0, 1.0),
            out_of_range="error",
        )
        self.assertEqual(rep_err["converted_count"], 1)
        self.assertEqual(rep_err["error_count"], 1)
        self.assertEqual(rep_err["errors"][0]["relative_source"], "000001.npy")

        dst_clip = self.path("float_batch_clip")
        rep_clip = convert_images(
            src_dir,
            dst_clip,
            target_format="png",
            mode="linear",
            bounds=(0.0, 1.0),
            out_of_range="clip",
            metadata=True,
        )
        self.assertEqual(rep_clip["converted_count"], 2)
        self.assertEqual(rep_clip["error_count"], 0)
        self.assertTrue((dst_clip / "000001.png.json").is_file())


class FloatQuantizationClippingAndScaleTests(unittest.TestCase):
    """Float quantization, approximate reconstruction, exact mode, clipping, and RasterScale."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib r2 scale ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def path(self, name):
        return self.root / name

    def test_float_linear_quantization_reconstruction_and_error_bound(self):
        a, b = -2.0, 6.0
        z = np.linspace(a, b, 25, dtype=np.float64).reshape(5, 5)
        src = save_raster(z, self.path("in_range.npy"))

        # Without explicit mode='linear' and bounds, float -> PNG is rejected.
        with self.assertRaises(ValueError):
            npy_to_png(src)

        png_path = npy_to_png(
            src,
            self.path("quantized.png"),
            mode="linear",
            bounds=(a, b),
            out_of_range="error",
            metadata=True,
        )
        rec_path = png_to_npy(
            png_path,
            self.path("reconstructed.npy"),
            bounds=(a, b),
            dtype=np.float64,
            metadata=True,
        )
        rec = np.load(rec_path, allow_pickle=False)
        self.assertEqual(rec.dtype, np.float64)
        max_err = float(np.max(np.abs(rec - z)))
        self.assertLessEqual(max_err, (b - a) / 510.0 + 1e-12)

        meta = json.loads(Path(str(rec_path) + ".json").read_text(encoding="utf-8"))
        self.assertEqual(meta["representation"], "reconstructed_linear")
        self.assertTrue(meta["approximate"])
        self.assertAlmostEqual(
            meta["max_in_range_quantization_error"], (b - a) / 510.0, places=12
        )

    def test_strict_exact_mode_rejects_lossy_floats_and_accepts_grid_values(self):
        # exact_tol has been retired from the unpublished API in favor of strict
        # numerical round-trip equality in the source dtype.
        self.assertNotIn("exact_tol", inspect.signature(npy_to_png).parameters)

        # All 256 grid levels in [0, 1] represented in both float64 and float32
        # must pass exact=True and round-trip identically via png_to_npy.
        levels = np.arange(256, dtype=np.uint8).reshape(16, 16)
        grid_f64 = levels.astype(np.float64) / 255.0
        grid_f32 = grid_f64.astype(np.float32)
        for label, arr in (("f64", grid_f64), ("f32", grid_f32)):
            with self.subTest(dtype=label):
                src = save_raster(arr, self.path(f"grid_{label}.npy"))
                out_png = npy_to_png(
                    src,
                    self.path(f"grid_{label}.png"),
                    mode="linear",
                    bounds=(0.0, 1.0),
                    exact=True,
                    metadata=True,
                )
                np.testing.assert_array_equal(load_image(out_png), levels)
                rec_path = png_to_npy(
                    out_png,
                    self.path(f"grid_{label}_rec.npy"),
                    bounds=(0.0, 1.0),
                    dtype=arr.dtype,
                )
                rec = np.load(rec_path, allow_pickle=False)
                self.assertEqual(rec.dtype, arr.dtype)
                np.testing.assert_array_equal(rec, arr)
                meta = json.loads(Path(str(out_png) + ".json").read_text(encoding="utf-8"))
                self.assertTrue(meta["exact"])
                self.assertEqual(
                    meta["exactness_criterion"], "roundtrip_equal_in_source_dtype"
                )

        # Midpoint 0.5/255 cannot be reconstructed identically in either dtype.
        lossy = save_raster(
            np.array([[0.0, 0.5 / 255.0, 1.0]], dtype=np.float64),
            self.path("lossy.npy"),
        )
        lossy_dst = self.path("lossy_exact.png")
        with self.assertRaisesRegex(ValueError, "not exactly reconstructible"):
            npy_to_png(
                lossy,
                lossy_dst,
                mode="linear",
                bounds=(0.0, 1.0),
                exact=True,
                metadata=True,
            )
        # No partial PNG, metadata JSON, or temporary file on rejection.
        self.assertFalse(lossy_dst.exists())
        self.assertFalse(Path(str(lossy_dst) + ".json").exists())
        self.assertEqual(list(self.root.glob(".tintolib-*.tmp")), [])

        # Adjacent representable floats (1 ULP away via np.nextafter) MUST be rejected
        # in both float32 and float64.
        for label, dt in (("f32", np.float32), ("f64", np.float64)):
            base_val = dt(128.0 / 255.0)
            for direction, target in (("up", dt(1.0)), ("down", dt(0.0))):
                with self.subTest(adjacent=label, direction=direction):
                    adj = np.array([[dt(0.0), np.nextafter(base_val, target), dt(1.0)]], dtype=dt)
                    src_adj = save_raster(adj, self.path(f"adj_{label}_{direction}.npy"))
                    dst_adj = self.path(f"adj_{label}_{direction}.png")
                    with self.assertRaisesRegex(ValueError, "not exactly reconstructible"):
                        npy_to_png(
                            src_adj,
                            dst_adj,
                            mode="linear",
                            bounds=(0.0, 1.0),
                            exact=True,
                            metadata=True,
                        )
                    self.assertFalse(dst_adj.exists())
                    self.assertFalse(Path(str(dst_adj) + ".json").exists())

        # exact=True cannot be combined with out_of_range='clip' (in-range or out-of-range).
        clip_dst = self.path("lossy_clip_exact.png")
        with self.assertRaises(ValueError):
            npy_to_png(
                lossy,
                clip_dst,
                mode="linear",
                bounds=(0.0, 1.0),
                out_of_range="clip",
                exact=True,
            )
        self.assertFalse(clip_dst.exists())

        # Out-of-range values with exact=True and out_of_range='error' are rejected cleanly.
        oor_src = save_raster(
            np.array([[-1.0 / 255.0, 0.0, 1.0]], dtype=np.float64),
            self.path("oor_exact.npy"),
        )
        oor_dst = self.path("oor_exact.png")
        with self.assertRaisesRegex(ValueError, "outside declared bounds"):
            npy_to_png(
                oor_src,
                oor_dst,
                mode="linear",
                bounds=(0.0, 1.0),
                out_of_range="error",
                exact=True,
                metadata=True,
            )
        self.assertFalse(oor_dst.exists())
        self.assertFalse(Path(str(oor_dst) + ".json").exists())

    def test_strict_exact_mode_non_unit_bounds_and_integer_no_truncation(self):
        levels = np.arange(256, dtype=np.uint8).reshape(16, 16)
        for tag, bounds in (("neg_to_pos", (-2.5, 5.75)), ("shifted", (10.0, 110.0))):
            lo, hi = bounds
            for label, dt in (("f32", np.float32), ("f64", np.float64)):
                with self.subTest(bounds=tag, dtype=label):
                    arr = (lo + (levels.astype(np.float64) / 255.0) * (hi - lo)).astype(dt)
                    src = save_raster(arr, self.path(f"nu_{tag}_{label}.npy"))
                    out_png = npy_to_png(
                        src,
                        self.path(f"nu_{tag}_{label}.png"),
                        mode="linear",
                        bounds=bounds,
                        exact=True,
                    )
                    np.testing.assert_array_equal(load_image(out_png), levels)
                    rec_path = png_to_npy(
                        out_png,
                        self.path(f"nu_{tag}_{label}_rec.npy"),
                        bounds=bounds,
                        dtype=dt,
                    )
                    rec = np.load(rec_path, allow_pickle=False)
                    self.assertEqual(rec.dtype, dt)
                    np.testing.assert_array_equal(rec, arr)

                    # Perturbing one cell by 1 ULP must fail exact=True with no partial output.
                    perturbed = arr.copy()
                    perturbed[4, 4] = np.nextafter(perturbed[4, 4], dt(hi))
                    p_src = save_raster(perturbed, self.path(f"nu_bad_{tag}_{label}.npy"))
                    p_dst = self.path(f"nu_bad_{tag}_{label}.png")
                    with self.assertRaisesRegex(ValueError, "not exactly reconstructible"):
                        npy_to_png(
                            p_src,
                            p_dst,
                            mode="linear",
                            bounds=bounds,
                            exact=True,
                        )
                    self.assertFalse(p_dst.exists())

        # Integer (uint8) inputs under mode='linear', exact=True must NEVER hide
        # fractional quantization error via integer truncation.
        u8_exact_src = save_raster(
            np.array([[0, 1, 128, 255]], dtype=np.uint8),
            self.path("u8_lin_exact.npy"),
        )
        u8_exact_png = npy_to_png(
            u8_exact_src,
            self.path("u8_lin_exact.png"),
            mode="linear",
            bounds=(0.0, 255.0),
            exact=True,
        )
        np.testing.assert_array_equal(
            load_image(u8_exact_png), np.array([[0, 1, 128, 255]], dtype=np.uint8)
        )

        # uint8 [0, 1, 2] with bounds (0, 1000) or (0, 256) cannot be reconstructed
        # identically without fractional error; must be rejected with no output written.
        u8_lossy_src = save_raster(
            np.array([[0, 1, 2]], dtype=np.uint8),
            self.path("u8_lin_lossy.npy"),
        )
        for bad_hi in (256.0, 1000.0):
            with self.subTest(uint8_bounds_hi=bad_hi):
                bad_dst = self.path(f"u8_lin_bad_{int(bad_hi)}.png")
                with self.assertRaisesRegex(ValueError, "not exactly reconstructible"):
                    npy_to_png(
                        u8_lossy_src,
                        bad_dst,
                        mode="linear",
                        bounds=(0.0, bad_hi),
                        exact=True,
                        metadata=True,
                    )
                self.assertFalse(bad_dst.exists())
                self.assertFalse(Path(str(bad_dst) + ".json").exists())

    def test_clipping_opt_in_and_out_of_range_diagnostics(self):
        z = np.array([[-0.5, 0.0, 0.5, 1.0, 1.8]], dtype=np.float64)
        src = save_raster(z, self.path("oor.npy"))
        with self.assertRaises(ValueError):
            npy_to_png(src, self.path("oor_err.png"), mode="linear", bounds=(0.0, 1.0))

        out = npy_to_png(
            src,
            self.path("oor_clip.png"),
            mode="linear",
            bounds=(0.0, 1.0),
            out_of_range="clip",
            metadata=True,
        )
        np.testing.assert_array_equal(
            load_image(out), np.rint(np.clip(z, 0.0, 1.0) * 255.0).astype(np.uint8)
        )
        meta = json.loads(Path(str(out) + ".json").read_text(encoding="utf-8"))
        self.assertEqual(meta["diagnostics"]["below_zero"], 1)
        self.assertEqual(meta["diagnostics"]["above_one"], 1)
        self.assertEqual(meta["diagnostics"]["clipped_count"], 2)
        self.assertAlmostEqual(meta["diagnostics"]["clipped_fraction"], 0.4, places=12)

    def test_raster_scale_train_only_no_refit_f0_f1_p8_and_float64_precision(self):
        train = np.array(
            [[[0.0, 0.5], [0.25, 1.0]], [[0.1, 0.2], [0.7, 0.9]]], dtype=np.float64
        )
        scale = RasterScale().fit(train, layout="NHW")
        state = json.loads(json.dumps(scale.to_dict()))
        restored = RasterScale.from_dict(state)
        self.assertEqual(restored.bounds, (0.0, 1.0))

        # Transform unseen out-of-range test raster; bounds must NEVER change.
        unseen = np.array([[-0.2, 0.0, 0.5 / 255.0], [0.5, 1.0, 1.4]], dtype=np.float64)
        f0_32, diag = restored.transform(
            unseen, representation="normalized", dtype=np.float32, return_diagnostics=True
        )
        f0_64 = restored.transform(
            unseen, representation="normalized", dtype=np.float64
        )
        f1_32 = restored.transform(unseen, representation="clipped", dtype=np.float32)
        f1_64 = restored.transform(unseen, representation="clipped", dtype=np.float64)
        p8 = restored.transform(unseen, representation="quantized")
        raw_64 = restored.transform(unseen, representation="raw", dtype=np.float64)

        self.assertEqual(f0_32.dtype, np.float32)
        self.assertEqual(f0_64.dtype, np.float64)
        self.assertEqual(f1_32.dtype, np.float32)
        self.assertEqual(f1_64.dtype, np.float64)
        self.assertEqual(p8.dtype, np.uint8)
        np.testing.assert_array_equal(raw_64, unseen)
        np.testing.assert_array_equal(f0_64, unseen)
        np.testing.assert_array_equal(f1_64, np.clip(unseen, 0.0, 1.0))
        np.testing.assert_array_equal(
            p8, np.rint(np.clip(unseen, 0.0, 1.0) * 255.0).astype(np.uint8)
        )
        self.assertEqual(diag["below_zero"], 1)
        self.assertEqual(diag["above_one"], 1)
        # No refit on transform.
        self.assertEqual(restored.to_dict(), state)

        # fit_files streams TRAIN files without stacking.
        paths = [save_raster(x, self.path(f"tr_{i}.npy")) for i, x in enumerate(train)]
        self.assertEqual(RasterScale().fit_files(paths).to_dict(), state)

        # inverse_transform reverses scale on unclipped values.
        rec = restored.inverse_transform(f0_64, representation="normalized", dtype=np.float64)
        np.testing.assert_allclose(rec, unseen, rtol=0, atol=1e-14)

    def test_legacy_viridis_cannot_be_inverted_via_bounds(self):
        z = np.array([[-0.2, 0.4, 0.7], [0.2, 1.0, 1.2]], dtype=np.float64)
        src = save_raster(z, self.path("scalar.npy"))
        with self.assertWarns(UserWarning):
            vis = npy_to_png(src, self.path("viridis.png"), mode="legacy", cmap="viridis")
        # Legacy matplotlib imsave produces RGBA; linear scalar reconstruction MUST reject it.
        with self.assertRaisesRegex(ValueError, "grayscale 'L'"):
            png_to_npy(vis, self.path("bad_rec.npy"), bounds=(-0.2, 1.2))

    def test_nan_inf_invalid_bounds_and_unsupported_dtypes_rejected(self):
        for bad_bounds in ((1.0, 1.0), (2.0, 1.0), (0.0, float("nan")), (-1e308, 1e308), (False, 1)):
            with self.subTest(bounds=bad_bounds), self.assertRaises((ValueError, TypeError)):
                RasterScale.from_bounds(bad_bounds)
        scale = RasterScale.from_bounds((0.0, 1.0))
        for bad_arr in (
            np.array([[np.nan]], dtype=np.float64),
            np.array([[np.inf]], dtype=np.float64),
            np.array([[1, 2]], dtype=np.int32),
            np.empty((0, 2), dtype=np.float64),
        ):
            with self.subTest(dtype=bad_arr.dtype, shape=bad_arr.shape), self.assertRaises(ValueError):
                scale.transform(bad_arr, representation="quantized")


class ChannelsLayoutSafetyAndCodecTests(unittest.TestCase):
    """Channels, layouts, alpha, unsafe headers, codec control, and atomic rollback."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib r2 safety ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def path(self, name):
        return self.root / name

    def test_codec_control_and_explicit_channel_layout_rules(self):
        z = np.array([[-0.1, 0.25, 0.5], [0.0, 0.75, 1.2]], dtype=np.float64)
        q = RasterScale.from_bounds((0.0, 1.0)).transform(z, representation="quantized")
        png = save_raster(q, self.path("codec.png"))
        npy = save_raster(q, self.path("codec.npy"))
        np.testing.assert_array_equal(load_image(png), load_image(npy))

        kw = dict(
            output_layout="CHW",
            channels=3,
            divisor=255,
            dtype=np.float32,
            padding=(1, 2),
            value_range=(0.0, 1.0),
        )
        a = load_image(png, **kw)
        b = load_image(npy, **kw)
        self.assertEqual(a.shape, (3, 3, 5))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(load_images([png, npy], **kw), np.stack([a, b]))

        # Explicit 1->3 replication without output_layout yields HWC.
        rep_hwc = load_image(png, channels=3)
        self.assertEqual(rep_hwc.shape, (2, 3, 3))

        # Implicit RGB -> HW grayscale conversion is forbidden.
        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        rgb_png = save_raster(rgb, self.path("rgb.png"), layout="HWC")
        with self.assertRaises(ValueError):
            load_image(rgb_png, output_layout="HW")

        # Alpha channel: preserved by default; drop requires explicit opt-in and full opacity.
        rgba = np.zeros((2, 3, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        opaque = save_raster(rgba, self.path("opaque.png"), layout="HWC")
        self.assertEqual(load_image(opaque).shape, (2, 3, 4))
        with self.assertRaises(ValueError):
            load_image(opaque, channels=3)
        self.assertEqual(load_image(opaque, drop_opaque_alpha=True).shape, (2, 3, 3))

        rgba[0, 0, 3] = 120
        translucent = save_raster(rgba, self.path("translucent.png"), layout="HWC")
        with self.assertRaises(ValueError):
            load_image(translucent, drop_opaque_alpha=True)

    def test_unsupported_png_and_unsafe_npy_headers_rejected(self):
        for mode, arr in (
            ("P", np.zeros((2, 3), dtype=np.uint8)),
            ("LA", np.zeros((2, 3, 2), dtype=np.uint8)),
            ("I;16", np.zeros((2, 3), dtype=np.uint16)),
            ("1", np.zeros((2, 3), dtype=bool)),
        ):
            p = self.path(f"bad_{mode.replace(';', '_')}.png")
            with Image.fromarray(arr) as im:
                if mode in ("P", "LA"):
                    im = im.convert(mode)
                im.save(p, format="PNG")
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                png_to_npy(p)

        trns = self.path("trns.png")
        with Image.new("RGB", (3, 2)) as im:
            im.save(trns, format="PNG", transparency=(0, 0, 0))
        with self.assertRaises(ValueError):
            png_to_npy(trns)

        for name, descr, shape in (
            ("obj", "|O", (1, 1)),
            ("huge", "<f8", (10**9, 1)),
            ("complex", "<c16", (1, 1)),
            ("empty", "|u1", (0, 2)),
        ):
            p = self.path(f"{name}.npy")
            with p.open("wb") as f:
                np.lib.format.write_array_header_1_0(
                    f, {"descr": descr, "shape": shape, "fortran_order": False}
                )
            with self.subTest(npy=name), self.assertRaises(ValueError):
                load_image(p)

    def test_overwrite_protection_and_atomic_group_rollback(self):
        p = save_raster(np.zeros((2, 2), dtype=np.uint8), self.path("keep.npy"))
        raw = p.read_bytes()
        with self.assertRaises(FileExistsError):
            save_raster(np.ones((2, 2), dtype=np.uint8), p, overwrite=False)
        self.assertEqual(p.read_bytes(), raw)

        save_raster(np.ones((2, 2), dtype=np.uint8), p, overwrite=True)
        np.testing.assert_array_equal(load_image(p), np.ones((2, 2), dtype=np.uint8))

        first, second = self.path("a.bin"), self.path("b.bin")
        real_link = io.os.link

        def fail_second(src, dst):
            if Path(dst) == second:
                raise OSError("synthetic second-link failure")
            return real_link(src, dst)

        with patch.object(io.os, "link", side_effect=fail_second), self.assertRaises(OSError):
            io._atomic_group(
                [
                    (first, lambda x: x.write_bytes(b"1")),
                    (second, lambda x: x.write_bytes(b"2")),
                ],
                overwrite=False,
            )
        self.assertFalse(first.exists())
        self.assertFalse(second.exists())
        self.assertEqual(list(self.root.glob(".tintolib-*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
