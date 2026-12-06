"""Focused tests for TINTOlib 1.4.1 PR33-F3-R2 (convert_images directory target conflicts).

Prepared statically; executed by the maintainer from Terminal macOS.
Declares exactly 4 unittest methods (matching EXPECTED_TEST_METHODS in
RUN_PR33_F3_R2_MAC.sh), covering:
1. Ordinary directory conflict at raster target (PNG->NPY and NPY->PNG, stop_on_error False/True).
2. Ordinary directory conflict at sidecar target with metadata=True (pre-existing & new raster).
3. Preserved pre-flight FileExistsError (overwrite=False) and global implicit/explicit manifest checks.
4. Security rejection remaining fatal in pre-flight even when combined with an ordinary directory conflict.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from TINTOlib.utils.image_io import (
    _DestinationSecurityError,
    convert_images,
    load_image,
)


def _write_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.fromarray(arr) as im:
        im.save(path, format="PNG")


def _write_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.save(f, arr, allow_pickle=False)


class PR33F3R2ConvertImagesTests(unittest.TestCase):
    """Targeted regression tests for PR #33 Copilot finding r4818287075."""

    def test_directory_raster_target_continues_or_stops(self):
        arr_a = np.arange(16, dtype=np.uint8).reshape(4, 4)
        arr_b = (np.arange(16, dtype=np.uint8).reshape(4, 4) * 5)

        configs = (
            ("png_to_npy", "png", "npy", _write_png),
            ("npy_to_png", "npy", "png", _write_npy),
        )
        for label, src_ext, dst_ext, writer in configs:
            with self.subTest(direction=label, stop_on_error=False):
                with tempfile.TemporaryDirectory(prefix=f"tinto_r2_dir_{label}_cont_") as tmp:
                    root = Path(tmp)
                    src = root / "src"
                    dst = root / "dst"
                    writer(src / f"00_conflict.{src_ext}", arr_a)
                    writer(src / f"01_valid.{src_ext}", arr_b)

                    conflict_dir = dst / f"00_conflict.{dst_ext}"
                    conflict_dir.mkdir(parents=True)
                    sentinel = conflict_dir / "sentinel.txt"
                    sentinel.write_bytes(b"RASTER_DIR_SENTINEL")

                    report = convert_images(
                        src,
                        dst,
                        target_format=dst_ext,
                        overwrite=True,
                        stop_on_error=False,
                    )

                    self.assertEqual(report["total_discovered"], 2)
                    self.assertEqual(report["converted_count"], 1)
                    self.assertEqual(report["error_count"], 1)
                    self.assertEqual(len(report["errors"]), 1)
                    self.assertEqual(report["errors"][0]["relative_source"], f"00_conflict.{src_ext}")
                    self.assertEqual(report["errors"][0]["error_type"], "ValueError")
                    self.assertEqual(report["records"][0]["status"], "error")
                    self.assertEqual(report["records"][1]["status"], "ok")

                    self.assertTrue(conflict_dir.is_dir())
                    self.assertEqual(sentinel.read_bytes(), b"RASTER_DIR_SENTINEL")

                    valid_out = dst / f"01_valid.{dst_ext}"
                    self.assertTrue(valid_out.is_file())
                    loaded = load_image(valid_out)
                    self.assertEqual(loaded.dtype, np.uint8)
                    self.assertTrue(np.array_equal(loaded, arr_b))

                    leftovers = [p.name for p in dst.iterdir() if ".tintolib-" in p.name]
                    self.assertEqual(leftovers, [])

            with self.subTest(direction=label, stop_on_error=True):
                with tempfile.TemporaryDirectory(prefix=f"tinto_r2_dir_{label}_stop_") as tmp:
                    root = Path(tmp)
                    src = root / "src"
                    dst = root / "dst"
                    writer(src / f"00_conflict.{src_ext}", arr_a)
                    writer(src / f"01_valid.{src_ext}", arr_b)

                    conflict_dir = dst / f"00_conflict.{dst_ext}"
                    conflict_dir.mkdir(parents=True)
                    sentinel = conflict_dir / "sentinel.txt"
                    sentinel.write_bytes(b"RASTER_DIR_SENTINEL")

                    with self.assertRaises(ValueError) as ctx:
                        convert_images(
                            src,
                            dst,
                            target_format=dst_ext,
                            overwrite=True,
                            stop_on_error=True,
                        )
                    self.assertNotIsInstance(ctx.exception, _DestinationSecurityError)
                    self.assertTrue(conflict_dir.is_dir())
                    self.assertEqual(sentinel.read_bytes(), b"RASTER_DIR_SENTINEL")
                    self.assertFalse((dst / f"01_valid.{dst_ext}").exists())

                    leftovers = [p.name for p in dst.iterdir() if ".tintolib-" in p.name]
                    self.assertEqual(leftovers, [])

    def test_directory_sidecar_target_preserves_raster_and_continues(self):
        arr_a = np.arange(16, dtype=np.uint8).reshape(4, 4)
        arr_b = np.full((4, 4), 77, dtype=np.uint8)
        arr_prior = np.full((4, 4), 222, dtype=np.uint8)

        for raster_preexists in (False, True):
            with self.subTest(raster_preexists=raster_preexists, stop_on_error=False):
                with tempfile.TemporaryDirectory(prefix="tinto_r2_sidecar_cont_") as tmp:
                    root = Path(tmp)
                    src = root / "src"
                    dst = root / "dst"
                    _write_png(src / "00_conflict.png", arr_a)
                    _write_png(src / "01_valid.png", arr_b)

                    sidecar_dir = dst / "00_conflict.npy.json"
                    sidecar_dir.mkdir(parents=True)
                    sentinel = sidecar_dir / "sentinel.txt"
                    sentinel.write_bytes(b"SIDECAR_DIR_SENTINEL")

                    first_raster = dst / "00_conflict.npy"
                    prior_bytes = None
                    if raster_preexists:
                        _write_npy(first_raster, arr_prior)
                        prior_bytes = first_raster.read_bytes()

                    report = convert_images(
                        src,
                        dst,
                        target_format="npy",
                        metadata=True,
                        overwrite=True,
                        stop_on_error=False,
                    )

                    self.assertEqual(report["total_discovered"], 2)
                    self.assertEqual(report["converted_count"], 1)
                    self.assertEqual(report["error_count"], 1)
                    self.assertEqual(report["errors"][0]["relative_source"], "00_conflict.png")
                    self.assertEqual(report["errors"][0]["error_type"], "ValueError")

                    if raster_preexists:
                        self.assertTrue(first_raster.is_file())
                        self.assertEqual(first_raster.read_bytes(), prior_bytes)
                    else:
                        self.assertFalse(first_raster.exists())

                    self.assertTrue(sidecar_dir.is_dir())
                    self.assertEqual(sentinel.read_bytes(), b"SIDECAR_DIR_SENTINEL")

                    second_raster = dst / "01_valid.npy"
                    second_sidecar = dst / "01_valid.npy.json"
                    self.assertTrue(second_raster.is_file())
                    self.assertTrue(second_sidecar.is_file())
                    self.assertTrue(np.array_equal(load_image(second_raster), arr_b))
                    meta_obj = json.loads(second_sidecar.read_text(encoding="utf-8"))
                    self.assertIn("schema_version", meta_obj)

                    leftovers = [p.name for p in dst.iterdir() if ".tintolib-" in p.name]
                    self.assertEqual(leftovers, [])

            with self.subTest(raster_preexists=raster_preexists, stop_on_error=True):
                with tempfile.TemporaryDirectory(prefix="tinto_r2_sidecar_stop_") as tmp:
                    root = Path(tmp)
                    src = root / "src"
                    dst = root / "dst"
                    _write_png(src / "00_conflict.png", arr_a)
                    _write_png(src / "01_valid.png", arr_b)

                    sidecar_dir = dst / "00_conflict.npy.json"
                    sidecar_dir.mkdir(parents=True)
                    sentinel = sidecar_dir / "sentinel.txt"
                    sentinel.write_bytes(b"SIDECAR_DIR_SENTINEL")

                    first_raster = dst / "00_conflict.npy"
                    prior_bytes = None
                    if raster_preexists:
                        _write_npy(first_raster, arr_prior)
                        prior_bytes = first_raster.read_bytes()

                    with self.assertRaises(ValueError) as ctx:
                        convert_images(
                            src,
                            dst,
                            target_format="npy",
                            metadata=True,
                            overwrite=True,
                            stop_on_error=True,
                        )
                    self.assertNotIsInstance(ctx.exception, _DestinationSecurityError)

                    if raster_preexists:
                        self.assertTrue(first_raster.is_file())
                        self.assertEqual(first_raster.read_bytes(), prior_bytes)
                    else:
                        self.assertFalse(first_raster.exists())

                    self.assertTrue(sidecar_dir.is_dir())
                    self.assertEqual(sentinel.read_bytes(), b"SIDECAR_DIR_SENTINEL")
                    self.assertFalse((dst / "01_valid.npy").exists())
                    self.assertFalse((dst / "01_valid.npy.json").exists())

                    leftovers = [p.name for p in dst.iterdir() if ".tintolib-" in p.name]
                    self.assertEqual(leftovers, [])

    def test_no_overwrite_and_global_manifest_type_remain_preflight_failures(self):
        arr_a = np.arange(16, dtype=np.uint8).reshape(4, 4)
        arr_b = np.full((4, 4), 42, dtype=np.uint8)

        with self.subTest(case="overwrite_false_directory_at_raster"):
            with tempfile.TemporaryDirectory(prefix="tinto_r2_noow_r_") as tmp:
                root = Path(tmp)
                src = root / "src"
                dst = root / "dst"
                _write_png(src / "00_conflict.png", arr_a)
                _write_png(src / "01_valid.png", arr_b)
                src_a_bytes = (src / "00_conflict.png").read_bytes()
                src_b_bytes = (src / "01_valid.png").read_bytes()

                conflict_dir = dst / "00_conflict.npy"
                conflict_dir.mkdir(parents=True)
                sentinel = conflict_dir / "sentinel.txt"
                sentinel.write_bytes(b"NOOW_RASTER_SENTINEL")

                with self.assertRaises(FileExistsError):
                    convert_images(
                        src,
                        dst,
                        target_format="npy",
                        overwrite=False,
                        stop_on_error=False,
                    )
                self.assertTrue(conflict_dir.is_dir())
                self.assertEqual(sentinel.read_bytes(), b"NOOW_RASTER_SENTINEL")
                self.assertFalse((dst / "01_valid.npy").exists())
                self.assertEqual((src / "00_conflict.png").read_bytes(), src_a_bytes)
                self.assertEqual((src / "01_valid.png").read_bytes(), src_b_bytes)

        with self.subTest(case="overwrite_false_directory_at_sidecar"):
            with tempfile.TemporaryDirectory(prefix="tinto_r2_noow_s_") as tmp:
                root = Path(tmp)
                src = root / "src"
                dst = root / "dst"
                _write_png(src / "00_conflict.png", arr_a)
                _write_png(src / "01_valid.png", arr_b)
                src_a_bytes = (src / "00_conflict.png").read_bytes()
                src_b_bytes = (src / "01_valid.png").read_bytes()

                sidecar_dir = dst / "00_conflict.npy.json"
                sidecar_dir.mkdir(parents=True)
                sentinel = sidecar_dir / "sentinel.txt"
                sentinel.write_bytes(b"NOOW_SIDECAR_SENTINEL")

                with self.assertRaises(FileExistsError):
                    convert_images(
                        src,
                        dst,
                        target_format="npy",
                        metadata=True,
                        overwrite=False,
                        stop_on_error=False,
                    )
                self.assertTrue(sidecar_dir.is_dir())
                self.assertEqual(sentinel.read_bytes(), b"NOOW_SIDECAR_SENTINEL")
                self.assertFalse((dst / "00_conflict.npy").exists())
                self.assertFalse((dst / "01_valid.npy").exists())
                self.assertEqual((src / "00_conflict.png").read_bytes(), src_a_bytes)
                self.assertEqual((src / "01_valid.png").read_bytes(), src_b_bytes)

        with self.subTest(case="implicit_manifest_directory_fails_preflight"):
            with tempfile.TemporaryDirectory(prefix="tinto_r2_imp_man_") as tmp:
                root = Path(tmp)
                src = root / "src"
                dst = root / "dst"
                _write_png(src / "00_ok.png", arr_a)
                _write_png(src / "01_ok.png", arr_b)
                src_a_bytes = (src / "00_ok.png").read_bytes()

                manifest_dir = dst / "conversion_report.json"
                manifest_dir.mkdir(parents=True)
                sentinel = manifest_dir / "sentinel.txt"
                sentinel.write_bytes(b"IMPLICIT_MAN_SENTINEL")

                with self.assertRaises(_DestinationSecurityError):
                    convert_images(
                        src,
                        dst,
                        target_format="npy",
                        manifest=True,
                        overwrite=True,
                        stop_on_error=False,
                    )
                self.assertTrue(manifest_dir.is_dir())
                self.assertEqual(sentinel.read_bytes(), b"IMPLICIT_MAN_SENTINEL")
                self.assertFalse((dst / "00_ok.npy").exists())
                self.assertFalse((dst / "01_ok.npy").exists())
                self.assertEqual((src / "00_ok.png").read_bytes(), src_a_bytes)

        with self.subTest(case="explicit_manifest_directory_fails_preflight"):
            with tempfile.TemporaryDirectory(prefix="tinto_r2_exp_man_") as tmp:
                root = Path(tmp)
                src = root / "src"
                dst = root / "dst"
                _write_png(src / "00_ok.png", arr_a)
                _write_png(src / "01_ok.png", arr_b)
                src_a_bytes = (src / "00_ok.png").read_bytes()

                ext_manifest_dir = root / "reports" / "custom_report.json"
                ext_manifest_dir.mkdir(parents=True)
                sentinel = ext_manifest_dir / "sentinel.txt"
                sentinel.write_bytes(b"EXPLICIT_MAN_SENTINEL")

                with self.assertRaises(_DestinationSecurityError):
                    convert_images(
                        src,
                        dst,
                        target_format="npy",
                        manifest=ext_manifest_dir,
                        overwrite=True,
                        stop_on_error=False,
                    )
                self.assertTrue(ext_manifest_dir.is_dir())
                self.assertEqual(sentinel.read_bytes(), b"EXPLICIT_MAN_SENTINEL")
                self.assertFalse(dst.exists())
                self.assertEqual((src / "00_ok.png").read_bytes(), src_a_bytes)

    def test_security_rejection_remains_fatal_despite_ordinary_conflict(self):
        arr_a = np.arange(16, dtype=np.uint8).reshape(4, 4)
        arr_b = np.full((4, 4), 19, dtype=np.uint8)
        arr_c = np.full((4, 4), 123, dtype=np.uint8)

        for sym_kind in ("raster_symlink", "sidecar_symlink"):
            with self.subTest(symlink_kind=sym_kind):
                with tempfile.TemporaryDirectory(prefix=f"tinto_r2_sec_{sym_kind}_") as tmp:
                    root = Path(tmp)
                    src = root / "src"
                    dst = root / "dst"
                    ext = root / "external"
                    ext.mkdir()

                    _write_png(src / "00_dir_conflict.png", arr_a)
                    _write_png(src / "01_sym_target.png", arr_b)
                    _write_png(src / "02_valid.png", arr_c)

                    # Ordinary directory conflict on the first entry
                    dir_conflict = dst / "00_dir_conflict.npy"
                    dir_conflict.mkdir(parents=True)
                    dir_sentinel = dir_conflict / "sentinel.txt"
                    dir_sentinel.write_bytes(b"ORDINARY_DIR_SENTINEL")

                    # Dangerous symlink on the second entry pointing outside dst
                    if sym_kind == "raster_symlink":
                        ext_sentinel = ext / "outside.npy"
                        ext_sentinel.write_bytes(b"OUTSIDE_RASTER_SENTINEL")
                        (dst / "01_sym_target.npy").symlink_to(ext_sentinel)
                        use_metadata = False
                    else:
                        ext_sentinel = ext / "outside.json"
                        ext_sentinel.write_bytes(b'{"outside": true}')
                        (dst / "01_sym_target.npy.json").symlink_to(ext_sentinel)
                        use_metadata = True

                    with self.assertRaises(_DestinationSecurityError):
                        convert_images(
                            src,
                            dst,
                            target_format="npy",
                            metadata=use_metadata,
                            overwrite=True,
                            stop_on_error=False,
                        )

                    self.assertTrue(dir_conflict.is_dir())
                    self.assertEqual(dir_sentinel.read_bytes(), b"ORDINARY_DIR_SENTINEL")
                    if sym_kind == "raster_symlink":
                        self.assertEqual(ext_sentinel.read_bytes(), b"OUTSIDE_RASTER_SENTINEL")
                    else:
                        self.assertEqual(ext_sentinel.read_bytes(), b'{"outside": true}')
                    self.assertFalse((dst / "02_valid.npy").exists())
                    self.assertFalse((dst / "02_valid.npy.json").exists())

                    leftovers = [p.name for p in dst.iterdir() if ".tintolib-" in p.name]
                    self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
