"""Focused tests for TINTOlib 1.4.1 POSTMERGE-FIX-01-R1 (F1-F5).

Prepared statically; executed by the maintainer from Terminal macOS.
Declares exactly 8 unittest methods (matching EXPECTED_TEST_METHODS in
RUN_POSTMERGE_FIX_01_MAC.sh), using subTest cases for granular coverage:
- F1: Full ancestor-chain symlink/confinement & explicit/implicit manifest checks.
- F2: Best-effort rollback on ordinary exceptions in _atomic_group(..., overwrite=True).
- F3: Per-file mkdir error handling inside convert_images try block.
- F4: Legacy Clusters pickle fallback resolving missing npy_dtype to 'uint8'.
- F5: Clusters mixMethod channel-wise uint8 stacking, layout='HWC' reads, and rounding/clipping.
"""

from __future__ import annotations

import os
import pickle
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image

from TINTOlib.clusters import Clusters
from TINTOlib.utils.image_io import (
    _atomic_group,
    convert_images,
    load_image,
    save_raster,
)


def _write_sample_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.fromarray(arr) as im:
        im.save(path, format="PNG")


class PostMergeFix01Tests(unittest.TestCase):
    """Targeted regression tests for F1-F5."""

    # ------------------------------------------------------------------
    # F1: Symlinks, traversal & confinement in convert_images
    # ------------------------------------------------------------------
    def test_f1_convert_images_rejects_symlink_subdir_and_preserves_sentinel(self):
        arr = np.arange(16, dtype=np.uint8).reshape(4, 4)
        with tempfile.TemporaryDirectory(prefix="tinto_f1_") as tmp:
            root = Path(tmp)
            src = root / "src"
            ext = root / "external"
            ext.mkdir()
            ext_nested = root / "external_nested"
            ext_nested.mkdir()
            sentinel = ext / "a.npy"
            sentinel.write_bytes(b"ORIGINAL_SENTINEL")
            sentinel_nested = ext_nested / "a.npy"
            sentinel_nested.write_bytes(b"NESTED_SENTINEL")
            sentinel_json = ext / "a.npy.json"
            sentinel_json.write_bytes(b'{"sentinel": true}')

            _write_sample_png(src / "sub" / "a.png", arr)
            _write_sample_png(src / "ok" / "b.png", arr)

            for overwrite in (False, True):
                with self.subTest(case="symlink_subdir", overwrite=overwrite):
                    dst = root / f"dst_sub_{overwrite}"
                    dst.mkdir()
                    (dst / "sub").symlink_to(ext, target_is_directory=True)
                    with self.assertRaises(ValueError):
                        convert_images(
                            src,
                            dst,
                            target_format="npy",
                            recursive=True,
                            overwrite=overwrite,
                        )
                    self.assertEqual(sentinel.read_bytes(), b"ORIGINAL_SENTINEL")
                    self.assertFalse((dst / "ok").exists())

                with self.subTest(case="symlink_root_dst", overwrite=overwrite):
                    dst_sym = root / f"dst_root_sym_{overwrite}"
                    dst_sym.symlink_to(ext, target_is_directory=True)
                    with self.assertRaises(ValueError):
                        convert_images(
                            src,
                            dst_sym,
                            target_format="npy",
                            recursive=True,
                            overwrite=overwrite,
                        )
                    self.assertEqual(sentinel.read_bytes(), b"ORIGINAL_SENTINEL")
                    self.assertFalse((ext / "ok").exists())

            with self.subTest(case="symlink_nested_target_subdir"):
                src_n = root / "src_nested"
                _write_sample_png(src_n / "a" / "b" / "a.png", arr)
                _write_sample_png(src_n / "ok" / "b.png", arr)
                dst_n = root / "dst_nested"
                (dst_n / "a").mkdir(parents=True)
                (dst_n / "a" / "b").symlink_to(ext_nested, target_is_directory=True)
                with self.assertRaises(ValueError):
                    convert_images(
                        src_n,
                        dst_n,
                        target_format="npy",
                        recursive=True,
                        overwrite=True,
                    )
                self.assertEqual(sentinel_nested.read_bytes(), b"NESTED_SENTINEL")
                self.assertFalse((dst_n / "ok").exists())

            with self.subTest(case="symlink_target_file_and_sidecar"):
                dst_file_sym = root / "dst_file_sym"
                (dst_file_sym / "sub").mkdir(parents=True)
                (dst_file_sym / "sub" / "a.npy").symlink_to(sentinel)
                with self.assertRaises(ValueError):
                    convert_images(
                        src,
                        dst_file_sym,
                        target_format="npy",
                        recursive=True,
                        overwrite=True,
                    )
                self.assertEqual(sentinel.read_bytes(), b"ORIGINAL_SENTINEL")
                self.assertFalse((dst_file_sym / "ok").exists())

                dst_side_sym = root / "dst_side_sym"
                (dst_side_sym / "sub").mkdir(parents=True)
                (dst_side_sym / "sub" / "a.npy.json").symlink_to(sentinel_json)
                with self.assertRaises(ValueError):
                    convert_images(
                        src,
                        dst_side_sym,
                        target_format="npy",
                        recursive=True,
                        metadata=True,
                        overwrite=True,
                    )
                self.assertEqual(sentinel_json.read_bytes(), b'{"sentinel": true}')
                self.assertFalse((dst_side_sym / "ok").exists())

            with self.subTest(case="mid_batch_symlink_injection_not_swallowed_by_stop_on_error_false"):
                src_mid = root / "src_mid"
                _write_sample_png(src_mid / "a_ok" / "0.png", arr)
                _write_sample_png(src_mid / "b_sym" / "1.png", arr)
                sentinel_mid = ext / "1.npy"
                sentinel_mid.write_bytes(b"MID_SENTINEL")
                dst_mid = root / "dst_mid"
                from TINTOlib.utils import image_io as _io

                real_png_to_npy = _io.png_to_npy

                def inject_after_first(src_p, dst_p, **kwargs):
                    res = real_png_to_npy(src_p, dst_p, **kwargs)
                    sym_dir = dst_mid / "b_sym"
                    if not os.path.lexists(sym_dir):
                        sym_dir.symlink_to(ext, target_is_directory=True)
                    return res

                with mock.patch("TINTOlib.utils.image_io.png_to_npy", side_effect=inject_after_first):
                    with self.assertRaises(ValueError):
                        convert_images(
                            src_mid,
                            dst_mid,
                            target_format="npy",
                            recursive=True,
                            stop_on_error=False,
                            overwrite=True,
                        )
                self.assertEqual(sentinel_mid.read_bytes(), b"MID_SENTINEL")

    def test_f1_convert_images_rejects_broken_symlink_and_symlink_ancestor(self):
        arr = np.arange(16, dtype=np.uint8).reshape(4, 4)
        with tempfile.TemporaryDirectory(prefix="tinto_f1_brk_") as tmp:
            root = Path(tmp)
            src = root / "src"
            _write_sample_png(src / "sub" / "a.png", arr)

            ext_dir = root / "ext_dir"
            (ext_dir / "existing_sub").mkdir(parents=True)
            sym_parent = root / "sym_parent"
            sym_parent.symlink_to(ext_dir, target_is_directory=True)

            with self.subTest(case="broken_symlink_subdir"):
                dst = root / "dst_brk_sub"
                dst.mkdir()
                (dst / "sub").symlink_to(root / "does_not_exist")
                with self.assertRaises(ValueError):
                    convert_images(src, dst, target_format="npy", recursive=True, overwrite=True)

            with self.subTest(case="broken_symlink_root_dst"):
                dst_brk = root / "dst_brk_root"
                dst_brk.symlink_to(root / "does_not_exist")
                with self.assertRaises(ValueError):
                    convert_images(src, dst_brk, target_format="npy", recursive=True, overwrite=True)

            with self.subTest(case="symlink_ancestor_above_nonexistent_dst"):
                with self.assertRaises(ValueError):
                    convert_images(
                        src,
                        sym_parent / "nested_dst",
                        target_format="npy",
                        recursive=True,
                    )
                self.assertFalse((ext_dir / "nested_dst").exists())

            with self.subTest(case="symlink_ancestor_above_existing_dst"):
                with self.assertRaises(ValueError):
                    convert_images(
                        src,
                        sym_parent / "existing_sub",
                        target_format="npy",
                        recursive=True,
                        overwrite=True,
                    )
                self.assertEqual(list((ext_dir / "existing_sub").iterdir()), [])

            with self.subTest(case="symlink_ancestor_above_existing_dir_of_partial_path"):
                with self.assertRaises(ValueError):
                    convert_images(
                        src,
                        sym_parent / "existing_sub" / "missing_leaf",
                        target_format="npy",
                        recursive=True,
                    )
                self.assertFalse((ext_dir / "existing_sub" / "missing_leaf").exists())

            with self.subTest(case="lexical_parent_traversal_rejected"):
                dst_real = root / "dst_real"
                dst_real.mkdir()
                with self.assertRaises(ValueError):
                    convert_images(
                        src,
                        dst_real / ".." / "escaped_dst",
                        target_format="npy",
                        recursive=True,
                    )
                self.assertFalse((root / "escaped_dst").exists())

            with self.subTest(case="implicit_manifest_symlink_rejected"):
                rep_sentinel = root / "ext_implicit_report.json"
                rep_sentinel.write_bytes(b'{"sentinel": "implicit"}')
                dst_imp = root / "dst_imp_sym"
                dst_imp.mkdir()
                (dst_imp / "conversion_report.json").symlink_to(rep_sentinel)
                with self.assertRaises(ValueError):
                    convert_images(
                        src,
                        dst_imp,
                        target_format="npy",
                        recursive=True,
                        manifest=True,
                        overwrite=True,
                    )
                self.assertEqual(rep_sentinel.read_bytes(), b'{"sentinel": "implicit"}')
                self.assertFalse((dst_imp / "sub").exists())

                dst_imp_brk = root / "dst_imp_brk"
                dst_imp_brk.mkdir()
                (dst_imp_brk / "conversion_report.json").symlink_to(root / "missing_report.json")
                with self.assertRaises(ValueError):
                    convert_images(
                        src,
                        dst_imp_brk,
                        target_format="npy",
                        recursive=True,
                        manifest=True,
                        overwrite=True,
                    )
                self.assertFalse((dst_imp_brk / "sub").exists())

            with self.subTest(case="explicit_manifest_symlink_and_ancestor_symlink_rejected"):
                man_sentinel = root / "ext_explicit_report.json"
                man_sentinel.write_bytes(b'{"sentinel": "explicit"}')
                man_sym = root / "man_sym.json"
                man_sym.symlink_to(man_sentinel)
                man_brk = root / "man_brk.json"
                man_brk.symlink_to(root / "missing_explicit.json")

                for bad_manifest in (man_sym, man_brk, sym_parent / "existing_sub" / "rep.json"):
                    dst_clean = root / "dst_man_clean"
                    with self.assertRaises(ValueError):
                        convert_images(
                            src,
                            dst_clean,
                            target_format="npy",
                            recursive=True,
                            manifest=bad_manifest,
                            overwrite=True,
                        )
                    self.assertFalse(dst_clean.exists())
                self.assertEqual(man_sentinel.read_bytes(), b'{"sentinel": "explicit"}')

    def test_f1_convert_images_valid_in_place_and_external_manifest(self):
        arr = np.arange(16, dtype=np.uint8).reshape(4, 4)
        with tempfile.TemporaryDirectory(prefix="tinto_f1_ok_") as tmp:
            root = Path(tmp)
            src = root / "in_place"
            _write_sample_png(src / "sub" / "a.png", arr)
            ext_manifest = root / "reports" / "custom_report.json"

            with self.subTest(case="valid_in_place_and_new_external_manifest"):
                report = convert_images(
                    src,
                    src,
                    target_format="npy",
                    recursive=True,
                    manifest=ext_manifest,
                )
                self.assertEqual(report["converted_count"], 1)
                self.assertEqual(report["error_count"], 0)
                self.assertTrue((src / "sub" / "a.npy").is_file())
                self.assertTrue(ext_manifest.is_file())
                self.assertTrue(np.array_equal(load_image(src / "sub" / "a.npy"), arr))

            with self.subTest(case="existing_regular_explicit_manifest_respects_overwrite"):
                existing_man = root / "reports" / "existing_report.json"
                existing_man.write_bytes(b'{"preserved": 1}')
                dst_no_ow = root / "dst_no_ow"
                with self.assertRaises(FileExistsError):
                    convert_images(
                        src,
                        dst_no_ow,
                        target_format="npy",
                        recursive=True,
                        manifest=existing_man,
                        overwrite=False,
                    )
                self.assertEqual(existing_man.read_bytes(), b'{"preserved": 1}')
                self.assertFalse(dst_no_ow.exists())

                dst_yes_ow = root / "dst_yes_ow"
                report2 = convert_images(
                    src,
                    dst_yes_ow,
                    target_format="npy",
                    recursive=True,
                    manifest=existing_man,
                    overwrite=True,
                )
                self.assertEqual(report2["converted_count"], 1)
                self.assertTrue((dst_yes_ow / "sub" / "a.npy").is_file())
                self.assertNotEqual(existing_man.read_bytes(), b'{"preserved": 1}')

    # ------------------------------------------------------------------
    # F2: Rollback of _atomic_group(..., overwrite=True)
    # ------------------------------------------------------------------
    def test_f2_atomic_group_overwrite_rollback_all_target_combinations(self):
        with tempfile.TemporaryDirectory(prefix="tinto_f2_") as tmp:
            root = Path(tmp)
            real_replace = os.replace

            cases = (
                "both_exist",
                "first_exists_second_new",
                "first_new_second_exists",
                "both_new",
                "readonly_0444_both_exist",
            )
            for case in cases:
                with self.subTest(case=case):
                    sub = root / case
                    sub.mkdir()
                    p1 = sub / "first.bin"
                    p2 = sub / "second.bin"
                    p1_preexists = case in (
                        "both_exist",
                        "first_exists_second_new",
                        "readonly_0444_both_exist",
                    )
                    p2_preexists = case in (
                        "both_exist",
                        "first_new_second_exists",
                        "readonly_0444_both_exist",
                    )
                    if p1_preexists:
                        p1.write_bytes(b"ORIG_1")
                    if p2_preexists:
                        p2.write_bytes(b"ORIG_2")
                    if case == "readonly_0444_both_exist":
                        os.chmod(p1, 0o444)
                        os.chmod(p2, 0o444)

                    p1_replaced = False
                    p2_failed_once = False
                    rollback_replaces = 0

                    def fail_second_replace(src_p, dst_p):
                        nonlocal p1_replaced, p2_failed_once, rollback_replaces
                        dst_res = Path(dst_p).resolve()
                        src_name = Path(src_p).name
                        if dst_res == p1.resolve():
                            if ".tintolib-bak-" in src_name:
                                rollback_replaces += 1
                            else:
                                p1_replaced = True
                            return real_replace(src_p, dst_p)
                        if dst_res == p2.resolve() and not p2_failed_once:
                            p2_failed_once = True
                            raise OSError("Simulated failure replacing second target")
                        return real_replace(src_p, dst_p)

                    with mock.patch("TINTOlib.utils.image_io.os.replace", side_effect=fail_second_replace):
                        with self.assertRaises(OSError):
                            _atomic_group(
                                [
                                    (p1, lambda p: Path(p).write_bytes(b"NEW_1")),
                                    (p2, lambda p: Path(p).write_bytes(b"NEW_2")),
                                ],
                                overwrite=True,
                            )

                    self.assertTrue(p1_replaced)
                    self.assertTrue(p2_failed_once)
                    self.assertEqual(rollback_replaces, 1 if p1_preexists else 0)

                    if p1_preexists:
                        self.assertEqual(p1.read_bytes(), b"ORIG_1")
                    else:
                        self.assertFalse(p1.exists())
                    if p2_preexists:
                        self.assertEqual(p2.read_bytes(), b"ORIG_2")
                    else:
                        self.assertFalse(p2.exists())
                    if case == "readonly_0444_both_exist":
                        self.assertEqual(stat.S_IMODE(p1.stat().st_mode), 0o444)
                        self.assertEqual(stat.S_IMODE(p2.stat().st_mode), 0o444)

                    leftovers = [f.name for f in sub.iterdir() if ".tintolib-" in f.name]
                    self.assertEqual(leftovers, [])

    def test_f2_atomic_group_overwrite_rollback_failure_preserves_backup_and_no_clobber(self):
        with tempfile.TemporaryDirectory(prefix="tinto_f2_rb_") as tmp:
            root = Path(tmp)
            p1 = root / "first.bin"
            p2 = root / "second.bin"
            p1.write_bytes(b"ORIG_1")
            p2.write_bytes(b"ORIG_2")
            real_replace = os.replace

            def fail_publish_and_rollback(src_p, dst_p):
                dst_res = Path(dst_p).resolve()
                # Succeed replacing p1 -> NEW_1, fail replacing p2, fail restoring p1
                if dst_res == p2.resolve():
                    raise OSError("Simulated failure on second replace")
                if dst_res == p1.resolve() and ".tintolib-bak-" in Path(src_p).name:
                    raise OSError("Simulated rollback failure on first target")
                return real_replace(src_p, dst_p)

            with mock.patch("TINTOlib.utils.image_io.os.replace", side_effect=fail_publish_and_rollback):
                with self.assertRaises(RuntimeError) as ctx:
                    _atomic_group(
                        [
                            (p1, lambda p: Path(p).write_bytes(b"NEW_1")),
                            (p2, lambda p: Path(p).write_bytes(b"NEW_2")),
                        ],
                        overwrite=True,
                    )
            self.assertIn("rollback failed", str(ctx.exception))
            backups = [f for f in root.iterdir() if f.name.startswith(".tintolib-bak-")]
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), b"ORIG_1")

            # Clean overwrite=True success + overwrite=False no-clobber preservation
            arr = np.arange(9, dtype=np.uint8).reshape(3, 3)
            out_png = root / "sample.png"
            save_raster(arr, out_png, metadata=True, overwrite=False)
            with self.assertRaises(FileExistsError):
                save_raster(arr + 1, out_png, metadata=True, overwrite=False)
            save_raster(arr + 2, out_png, metadata=True, overwrite=True)
            self.assertTrue(np.array_equal(load_image(out_png), arr + 2))
            self.assertTrue(Path(str(out_png) + ".json").is_file())

    # ------------------------------------------------------------------
    # F3: mkdir inside try block in convert_images
    # ------------------------------------------------------------------
    def test_f3_convert_images_mkdir_failure_respects_stop_on_error(self):
        arr = np.arange(16, dtype=np.uint8).reshape(4, 4)
        with tempfile.TemporaryDirectory(prefix="tinto_f3_") as tmp:
            root = Path(tmp)
            src = root / "src"
            _write_sample_png(src / "bad_sub" / "a.png", arr)
            _write_sample_png(src / "good_sub" / "b.png", arr)

            with self.subTest(stop_on_error=False):
                dst_cont = root / "dst_cont"
                dst_cont.mkdir()
                (dst_cont / "bad_sub").write_bytes(b"regular file blocking mkdir")
                rep = convert_images(
                    src,
                    dst_cont,
                    target_format="npy",
                    recursive=True,
                    stop_on_error=False,
                )
                self.assertEqual(rep["total_discovered"], 2)
                self.assertEqual(rep["converted_count"], 1)
                self.assertEqual(rep["error_count"], 1)
                self.assertEqual(rep["errors"][0]["relative_source"], "bad_sub/a.png")
                self.assertTrue((dst_cont / "good_sub" / "b.npy").is_file())

            with self.subTest(stop_on_error=True):
                dst_stop = root / "dst_stop"
                dst_stop.mkdir()
                (dst_stop / "bad_sub").write_bytes(b"regular file blocking mkdir")
                with self.assertRaises(OSError):
                    convert_images(
                        src,
                        dst_stop,
                        target_format="npy",
                        recursive=True,
                        stop_on_error=True,
                    )

    # ------------------------------------------------------------------
    # F4: Legacy Clusters pickle fallback for missing npy_dtype
    # ------------------------------------------------------------------
    def test_f4_clusters_legacy_pickle_resolves_missing_npy_dtype_to_uint8(self):
        rng = np.random.default_rng(141)
        df = pd.DataFrame(rng.normal(size=(24, 6)), columns=[f"c{i}" for i in range(6)])
        df["target"] = np.arange(24) % 2

        runtime_keys = {
            "bar",
            "_AbstractImageMethod__imgs_routes",
            "_AbstractImageMethod__dual_export_routes",
            "_AbstractImageMethod__dual_created_files",
            "_AbstractImageMethod__dual_folder_existed",
            "bar_transform_step",
            "_AbstractImageMethod__progress",
            "folder",
        }

        with tempfile.TemporaryDirectory(prefix="tinto_f4_") as tmp:
            root = Path(tmp)
            fitted = Clusters(problem="classification", algorithm="kmeans", n_clusters=4, random_seed=1)
            fitted.fit(df)

            # Build synthetic v1.4.0 state dict matching saveHyperparameters filtering and omitting 'npy_dtype'
            saved_ref = root / "saved_ref.pkl"
            fitted.saveHyperparameters(str(saved_ref))
            with saved_ref.open("rb") as f:
                saved_vars = pickle.load(f)
            legacy_vars = {
                k: v for k, v in saved_vars.items()
                if k != "npy_dtype" and k not in runtime_keys
            }
            legacy_pkl = root / "legacy_v140.pkl"
            with legacy_pkl.open("wb") as f:
                pickle.dump(legacy_vars, f)

            # Load into float64-configured receiver -> must resolve npy_dtype to 'uint8'
            recv_f64 = Clusters(
                problem="classification",
                algorithm="kmeans",
                n_clusters=4,
                format="both",
                npy_dtype="float64",
            )
            recv_default = Clusters(problem="classification", algorithm="kmeans", n_clusters=4)
            recv_f64.loadHyperparameters(str(legacy_pkl))
            recv_default.loadHyperparameters(str(legacy_pkl))

            self.assertEqual(recv_f64.npy_dtype, "uint8")
            self.assertEqual(recv_default.npy_dtype, "uint8")

            recv_f64.format = "both"
            recv_default.format = "both"
            out_a = root / "out_a"
            out_b = root / "out_b"
            recv_f64.transform(df.iloc[:4], str(out_a))
            recv_default.transform(df.iloc[:4], str(out_b))
            a_arr = load_image(out_a / "npy" / "00" / "000000.npy")
            b_arr = load_image(out_b / "npy" / "00" / "000000.npy")
            self.assertEqual(a_arr.dtype, np.uint8)
            self.assertTrue(np.array_equal(a_arr, b_arr))

            # New pickle with explicit 'float64' preserves 'float64'
            new_model = Clusters(
                problem="classification",
                algorithm="kmeans",
                n_clusters=4,
                format="both",
                npy_dtype="float64",
                random_seed=1,
            )
            new_model.fit(df)
            new_pkl = root / "new_f64.pkl"
            new_model.saveHyperparameters(str(new_pkl))
            recv_new = Clusters(problem="classification")
            recv_new.loadHyperparameters(str(new_pkl))
            self.assertEqual(recv_new.npy_dtype, "float64")

            # Invalid npy_dtype in pickle must fail BEFORE mutating receiver state
            bad_vars = dict(legacy_vars)
            bad_vars["npy_dtype"] = "float16"
            bad_pkl = root / "bad_dtype.pkl"
            with bad_pkl.open("wb") as f:
                pickle.dump(bad_vars, f)
            guard = Clusters(problem="regression", format="both", npy_dtype="float64")
            with self.assertRaises(ValueError):
                guard.loadHyperparameters(str(bad_pkl))
            self.assertFalse(guard._fitted)
            self.assertEqual(guard.npy_dtype, "float64")
            self.assertEqual(guard.problem, "regression")

    # ------------------------------------------------------------------
    # F5: Clusters mixMethod channel-wise uint8 stacking vs float64 opt-in
    # ------------------------------------------------------------------
    def test_f5_clusters_mixmethod_uint8_channelwise_stack_and_float64_optin(self):
        rng = np.random.default_rng(2026)
        train_df = pd.DataFrame(rng.uniform(0.0, 1.0, size=(20, 6)), columns=[f"f{i}" for i in range(6)])
        train_df["target"] = np.arange(20) % 2
        # Unseen test rows force out-of-range <0 and >255 intensities before clipping + padding (n_clusters=3 -> 2x2)
        test_df = pd.DataFrame(rng.uniform(-2.0, 3.0, size=(6, 6)), columns=[f"f{i}" for i in range(6)])
        test_df["target"] = np.arange(6) % 2

        with self.subTest(case="deterministic_to_uint8_safe_rounding_and_clipping"):
            synthetic = np.array(
                [-10.5, -0.1, 0.0, 0.4, 0.5, 1.5, 2.5, 3.5, 254.5, 255.0, 255.6, 300.0],
                dtype=np.float64,
            )
            expected = np.array([0, 0, 0, 0, 0, 2, 2, 4, 254, 255, 255, 255], dtype=np.uint8)
            actual = Clusters._to_uint8_safe(synthetic)
            self.assertEqual(actual.dtype, np.uint8)
            self.assertTrue(np.array_equal(actual, expected))
            with self.assertRaises(ValueError):
                Clusters._to_uint8_safe(np.array([0.0, np.nan], dtype=np.float64))
            with self.assertRaises(ValueError):
                Clusters._to_uint8_safe(np.array([0.0, np.inf], dtype=np.float64))

        with tempfile.TemporaryDirectory(prefix="tinto_f5_") as tmp:
            root = Path(tmp)
            stacked_dtypes = []
            real_stack = np.stack

            def spy_stack(arrays, axis=0, *args, **kwargs):
                res = real_stack(arrays, axis=axis, *args, **kwargs)
                if res.ndim == 4 and res.shape[-1] == 3:
                    stacked_dtypes.append(res.dtype)
                return res

            # Fit outside the spy so stack inspection tracks strictly transform() tensor stacking
            m_png = Clusters(
                problem="classification",
                algorithm="mixMethod",
                ensamMethod=["kmeans", "gaussianMix"],
                n_clusters=3,
                random_seed=7,
                format="png",
            )
            m_png.fit(train_df)

            m_u8_both = Clusters(
                problem="classification",
                algorithm="mixMethod",
                ensamMethod=["kmeans", "gaussianMix"],
                n_clusters=3,
                random_seed=7,
                format="both",
                npy_dtype="uint8",
            )
            m_u8_both.fit(train_df)

            m_f64_both = Clusters(
                problem="classification",
                algorithm="mixMethod",
                ensamMethod=["kmeans", "gaussianMix"],
                n_clusters=3,
                random_seed=7,
                format="both",
                npy_dtype="float64",
            )
            m_f64_both.fit(train_df)

            with mock.patch("TINTOlib.clusters.np.stack", side_effect=spy_stack):
                m_png.transform(test_df, str(root / "png_only"))
                m_u8_both.transform(test_df, str(root / "u8_both"))

            self.assertEqual(stacked_dtypes, [np.uint8, np.uint8])

            stacked_dtypes.clear()
            with mock.patch("TINTOlib.clusters.np.stack", side_effect=spy_stack):
                m_f64_both.transform(test_df, str(root / "f64_both"))

            self.assertEqual(stacked_dtypes, [np.float64])

            for i in range(len(test_df)):
                cls_sub = f"{int(test_df['target'].iloc[i]):02d}"
                stem = f"{i:06d}"
                png_leg = load_image(root / "png_only" / cls_sub / f"{stem}.png")
                png_u8 = load_image(root / "u8_both" / "png" / cls_sub / f"{stem}.png")
                npy_u8 = load_image(root / "u8_both" / "npy" / cls_sub / f"{stem}.npy", layout="HWC")
                png_f64 = load_image(root / "f64_both" / "png" / cls_sub / f"{stem}.png")
                npy_f64 = load_image(root / "f64_both" / "npy" / cls_sub / f"{stem}.npy", layout="HWC")

                self.assertEqual(npy_u8.dtype, np.uint8)
                self.assertEqual(npy_f64.dtype, np.float64)
                self.assertTrue(np.array_equal(png_leg, png_u8))
                self.assertTrue(np.array_equal(npy_u8, png_u8))
                self.assertTrue(np.array_equal(png_f64, png_leg))
                # Padding pixel (1,1) and unused channel 2 remain exact zero
                self.assertEqual(float(npy_f64[1, 1, 0]), 0.0)
                self.assertTrue(np.all(npy_f64[:, :, 2] == 0.0))
                self.assertTrue(np.array_equal(Clusters._to_uint8_safe(npy_f64), npy_u8))


if __name__ == "__main__":
    unittest.main()
