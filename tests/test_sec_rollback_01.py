"""SEC-ROLLBACK-01 (PREP R3): Focused security regression tests for dual-export rollback.

Validates full lexical ancestor authentication, canonical confinement,
positive (st_dev, st_ino) ownership for root, files, and subdirectories,
rejection of unowned appearing roots and registration lstat failures,
bounded own-directory cleanup, fail-closed root authentication, macOS
authenticated system-root symlink compatibility, runtime-key exclusion
from saveHyperparameters, and exact BarGraph PNG/NPY & persistence parity.
"""

from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from TINTOlib.barGraph import BarGraph
from TINTOlib.bie import BIE
from TINTOlib.clusters import Clusters
from TINTOlib.distanceMatrix import DistanceMatrix
from TINTOlib.tinto import TINTO
from TINTOlib.utils import image_io


_UNSUPERVISED_4X4_COLUMNS = ("f0", "f1", "f2", "f3")
_UNSUPERVISED_4X4_ROWS = (
    (0.10, 0.45, 0.80, 0.25),
    (0.35, 0.90, 0.20, 0.65),
    (0.75, 0.15, 0.55, 0.95),
    (0.60, 0.70, 0.10, 0.40),
)

_CLASSIFICATION_6X6_COLUMNS = ("f0", "f1", "f2", "f3", "f4", "f5", "target")
_CLASSIFICATION_6X6_ROWS = (
    (0.12, 0.84, 0.23, 0.67, 0.41, 0.91, 0),
    (0.78, 0.19, 0.88, 0.31, 0.74, 0.22, 1),
    (0.25, 0.72, 0.14, 0.82, 0.33, 0.79, 0),
    (0.89, 0.28, 0.76, 0.17, 0.92, 0.35, 1),
    (0.34, 0.63, 0.39, 0.71, 0.18, 0.85, 0),
    (0.67, 0.36, 0.93, 0.26, 0.81, 0.14, 1),
)

_RUNTIME_ROLLBACK_KEYS = (
    "_AbstractImageMethod__dual_created_files",
    "_AbstractImageMethod__dual_created_identities",
    "_AbstractImageMethod__dual_created_dirs",
    "_AbstractImageMethod__dual_created_dir_identities",
    "_AbstractImageMethod__dual_folder_existed",
    "_AbstractImageMethod__dual_folder_raw",
    "_AbstractImageMethod__dual_root",
    "_AbstractImageMethod__dual_root_created_by_op",
    "_AbstractImageMethod__dual_root_identity",
)


def _load_synthetic_fixture(name: str, columns: tuple[str, ...], rows: tuple[tuple, ...]) -> pd.DataFrame:
    """Return deterministic synthetic DataFrame, verifying frozen CSV when configured."""
    expected = pd.DataFrame(list(rows), columns=list(columns))
    fixtures_dir = os.environ.get("SEC_ROLLBACK_01_FIXTURES_DIR")
    if fixtures_dir:
        csv_path = Path(fixtures_dir) / name
        if not csv_path.is_file():
            raise FileNotFoundError(f"Configured fixture not found: {csv_path}")
        loaded = pd.read_csv(csv_path)
        pd.testing.assert_frame_equal(loaded, expected, check_dtype=False)
        return loaded
    return expected


def _write_sentinel(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


class SecRollback01Tests(unittest.TestCase):
    """Security regression suite for AbstractImageMethod dual-export rollback."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib_sec_rb01_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.df_unsup = _load_synthetic_fixture(
            "synthetic_unsupervised_4x4.csv",
            _UNSUPERVISED_4X4_COLUMNS,
            _UNSUPERVISED_4X4_ROWS,
        )
        self.df_cls = _load_synthetic_fixture(
            "synthetic_classification_6x6.csv",
            _CLASSIFICATION_6X6_COLUMNS,
            _CLASSIFICATION_6X6_ROWS,
        )

    def _assert_sentinel_intact(self, path: Path, expected_bytes: bytes, expected_sha: str):
        self.assertTrue(os.path.lexists(path), f"Sentinel missing: {path}")
        self.assertFalse(path.is_symlink(), f"Sentinel became symlink: {path}")
        self.assertTrue(path.is_file(), f"Sentinel is no longer a regular file: {path}")
        actual = path.read_bytes()
        self.assertEqual(actual, expected_bytes)
        self.assertEqual(hashlib.sha256(actual).hexdigest(), expected_sha)

    def test_01_copilot_internal_subdir_symlink_png_branch_transform(self):
        """Copilot #4826502282 (PNG branch, transform): internal subdir symlink must not delete foreign same-named file."""
        model = BarGraph(problem="unsupervised", format="both")
        model.fit(self.df_unsup)

        out_dir = self.root / "case01_bargraph_png_internal_link"
        backup_dir = self.root / "case01_moved_orig_png_images"
        sentinel_bytes = b"FOREIGN_INTERNAL_PNG_SENTINEL_SEC_ROLLBACK_01\x00\xff"
        foreign_dir = out_dir / "foreign_dir"
        foreign_file = foreign_dir / "000000.png"
        sentinel_sha = {"value": ""}
        injected_err = OSError("injected_primary_fail_case01_png")

        orig_write = model._img_to_files
        calls = {"n": 0}

        def hijack_after_first_pair(mat, png_p, npy_p):
            calls["n"] += 1
            if calls["n"] == 1:
                return orig_write(mat, png_p, npy_p)
            sentinel_sha["value"] = _write_sentinel(foreign_file, sentinel_bytes)
            shutil.move(str(out_dir / "png" / "images"), str(backup_dir))
            os.symlink(str(foreign_dir), str(out_dir / "png" / "images"))
            raise injected_err

        with patch.object(model, "_img_to_files", side_effect=hijack_after_first_pair):
            with self.assertRaises(RuntimeError) as ctx:
                model.transform(self.df_unsup, str(out_dir))

        self.assertIs(ctx.exception.__cause__, injected_err)
        self.assertIn("rollback failed", str(ctx.exception).lower())
        self.assertIn("000000.png", str(ctx.exception))
        self._assert_sentinel_intact(foreign_file, sentinel_bytes, sentinel_sha["value"])
        self.assertTrue((out_dir / "png" / "images").is_symlink())
        self.assertFalse(os.path.lexists(out_dir / "npy" / "images" / "000000.npy"))
        self.assertFalse(os.path.lexists(out_dir / "npy"))

    def test_02_copilot_internal_subdir_symlink_npy_branch_fit_transform(self):
        """Copilot #4826502282 (NPY branch, fit_transform): internal subdir symlink must not delete foreign same-named file."""
        model = DistanceMatrix(problem="classification", format="both")
        out_dir = self.root / "case02_dm_npy_internal_link"
        backup_dir = self.root / "case02_moved_orig_npy_00"
        sentinel_bytes = b"FOREIGN_INTERNAL_NPY_SENTINEL_SEC_ROLLBACK_01\x01\xfe"
        foreign_dir = out_dir / "foreign_npy_vault"
        foreign_file = foreign_dir / "000000.npy"
        sentinel_sha = {"value": ""}
        injected_err = OSError("injected_primary_fail_case02_npy")

        orig_write = model._img_to_files
        calls = {"n": 0}

        def hijack_after_first_pair(mat, png_p, npy_p):
            calls["n"] += 1
            if calls["n"] == 1:
                return orig_write(mat, png_p, npy_p)
            sentinel_sha["value"] = _write_sentinel(foreign_file, sentinel_bytes)
            shutil.move(str(out_dir / "npy" / "00"), str(backup_dir))
            os.symlink(str(foreign_dir), str(out_dir / "npy" / "00"))
            raise injected_err

        with patch.object(model, "_img_to_files", side_effect=hijack_after_first_pair):
            with self.assertRaises(RuntimeError) as ctx:
                model.fit_transform(self.df_cls, str(out_dir))

        self.assertFalse(model._fitted)
        self.assertIs(ctx.exception.__cause__, injected_err)
        self.assertIn("rollback failed", str(ctx.exception).lower())
        self.assertIn("000000.npy", str(ctx.exception))
        self._assert_sentinel_intact(foreign_file, sentinel_bytes, sentinel_sha["value"])
        self.assertTrue((out_dir / "npy" / "00").is_symlink())
        self.assertFalse(os.path.lexists(out_dir / "png" / "00" / "000000.png"))
        self.assertFalse(os.path.lexists(out_dir / "png"))
        self.assertFalse(os.path.lexists(out_dir / "npy" / "01"))

    def test_03_external_symlink_and_broken_or_nonregular_targets_rejected(self):
        """Reject external/broken/non-dir ancestors, non-regular targets, identity swaps, and missing/failed file accreditation."""
        model = BarGraph(problem="unsupervised", format="both")
        model.fit(self.df_unsup)

        scenarios = (
            "external_subdir_symlink",
            "broken_intermediate_symlink",
            "non_dir_intermediate_ancestor",
            "target_live_symlink",
            "target_broken_symlink",
            "target_directory",
            "target_foreign_regular_file_identity_swap",
            "missing_file_identity_before_rollback_refuses_unlink",
        )

        for mode in scenarios:
            with self.subTest(mode=mode):
                out_dir = self.root / f"case03_{mode}_out"
                aux_dir = self.root / f"case03_{mode}_aux"
                aux_dir.mkdir()
                injected_err = OSError(f"injected_primary_fail_{mode}")
                sentinel_bytes = f"SENTINEL_{mode}_BYTES".encode("utf-8")
                sentinel_path = None
                sentinel_sha = None

                orig_write = model._img_to_files
                calls = {"n": 0}

                def mutate_and_fail(mat, png_p, npy_p):
                    nonlocal sentinel_path, sentinel_sha
                    calls["n"] += 1
                    if calls["n"] == 1:
                        return orig_write(mat, png_p, npy_p)
                    png_sub = out_dir / "png" / "images"
                    png_file = png_sub / "000000.png"
                    if mode == "external_subdir_symlink":
                        ext_dir = aux_dir / "outside_dir"
                        sentinel_path = ext_dir / "000000.png"
                        sentinel_sha = _write_sentinel(sentinel_path, sentinel_bytes)
                        shutil.move(str(png_sub), str(aux_dir / "orig_png_sub"))
                        os.symlink(str(ext_dir), str(png_sub))
                    elif mode == "broken_intermediate_symlink":
                        shutil.move(str(png_sub), str(aux_dir / "orig_png_sub"))
                        os.symlink(str(aux_dir / "does_not_exist_target"), str(png_sub))
                    elif mode == "non_dir_intermediate_ancestor":
                        shutil.move(str(png_sub), str(aux_dir / "orig_png_sub"))
                        sentinel_path = png_sub
                        sentinel_sha = _write_sentinel(sentinel_path, sentinel_bytes)
                    elif mode == "target_live_symlink":
                        sentinel_path = aux_dir / "outside_target.png"
                        sentinel_sha = _write_sentinel(sentinel_path, sentinel_bytes)
                        shutil.move(str(png_file), str(aux_dir / "orig_png_file"))
                        os.symlink(str(sentinel_path), str(png_file))
                    elif mode == "target_broken_symlink":
                        shutil.move(str(png_file), str(aux_dir / "orig_png_file"))
                        os.symlink(str(aux_dir / "dangling_file_target"), str(png_file))
                    elif mode == "target_directory":
                        shutil.move(str(png_file), str(aux_dir / "orig_png_file"))
                        png_file.mkdir()
                        sentinel_path = png_file / "keep.txt"
                        sentinel_sha = _write_sentinel(sentinel_path, sentinel_bytes)
                    elif mode == "target_foreign_regular_file_identity_swap":
                        shutil.move(str(png_file), str(aux_dir / "orig_png_file_held"))
                        sentinel_path = png_file
                        sentinel_sha = _write_sentinel(sentinel_path, sentinel_bytes)
                    elif mode == "missing_file_identity_before_rollback_refuses_unlink":
                        # Replace 000000.png with foreign regular file AND remove its accredited identity
                        # entry before rollback; positive-ownership check must refuse unlink.
                        shutil.move(str(png_file), str(aux_dir / "orig_png_file_held"))
                        sentinel_path = png_file
                        sentinel_sha = _write_sentinel(sentinel_path, sentinel_bytes)
                        canon_png = str(png_file.resolve())
                        created_ids = getattr(model, "_AbstractImageMethod__dual_created_identities")
                        created_ids.pop(canon_png, None)
                    raise injected_err

                with patch.object(model, "_img_to_files", side_effect=mutate_and_fail):
                    with self.assertRaises(RuntimeError) as ctx:
                        model.transform(self.df_unsup, str(out_dir))

                self.assertIs(ctx.exception.__cause__, injected_err)
                self.assertIn("rollback failed", str(ctx.exception).lower())
                if sentinel_path is not None:
                    self._assert_sentinel_intact(sentinel_path, sentinel_bytes, sentinel_sha)
                if mode == "broken_intermediate_symlink":
                    self.assertTrue((out_dir / "png" / "images").is_symlink())
                if mode == "target_broken_symlink":
                    self.assertTrue((out_dir / "png" / "images" / "000000.png").is_symlink())
                if mode == "missing_file_identity_before_rollback_refuses_unlink":
                    self.assertIn("without accredited creation identity", str(ctx.exception))
                # Independent safe NPY branch is always cleaned up.
                self.assertFalse(os.path.lexists(out_dir / "npy" / "images" / "000000.npy"))
                self.assertFalse(os.path.lexists(out_dir / "npy"))

        # SR03 / R2-01 dedicated subcase: registration os.lstat fails on png_abs AFTER both
        # png_abs and npy_abs were published by _img_to_files. Replace ONLY the module-local
        # binding `aim.os` with a lightweight proxy (never mutating the shared `os` module so
        # `os.path.lexists`, `pathlib`, and `image_io` keep their real `os.lstat` untouched).
        # Arm strictly after `orig_write` publishes the pair and captures non-empty PNG bytes,
        # firing exactly once on the direct `os.lstat(p_obj)` accreditation call in
        # `_register_dual_artifact` (L383) for the exact canonical PNG path.
        with self.subTest(mode="registration_lstat_failure_preserves_unaccredited_file_and_cleans_sibling"):
            aim_mod = importlib.import_module("TINTOlib.abstractImageMethod")
            out_dir = self.root / "case03_reg_lstat_fail_out"
            injected_lstat_err = OSError("injected_lstat_fail_on_png_registration")
            real_os = aim_mod.os
            png_bytes_written = {"data": b"", "sha": ""}
            state = {
                "published": False,
                "armed": False,
                "target_path": None,
                "fired_count": 0,
            }
            orig_write = model._img_to_files

            class _AimOsLstatProxy:
                def __init__(self, wrapped):
                    self._wrapped = wrapped

                def lstat(self, path, *args, **kwargs):
                    if (
                        state["armed"]
                        and state["target_path"] is not None
                        and os.fspath(path) == state["target_path"]
                    ):
                        state["armed"] = False
                        state["fired_count"] += 1
                        raise injected_lstat_err
                    return self._wrapped.lstat(path, *args, **kwargs)

                def __getattr__(self, name):
                    return getattr(self._wrapped, name)

            def capture_written_png(mat, png_p, npy_p):
                orig_write(mat, png_p, npy_p)
                raw = Path(png_p).read_bytes()
                self.assertGreater(len(raw), 0)
                png_bytes_written["data"] = raw
                png_bytes_written["sha"] = hashlib.sha256(raw).hexdigest()
                state["target_path"] = os.fspath(Path(png_p).resolve(strict=True))
                state["published"] = True
                state["armed"] = True

            with patch.object(model, "_img_to_files", side_effect=capture_written_png):
                with patch.object(aim_mod, "os", _AimOsLstatProxy(real_os)):
                    with self.assertRaises(RuntimeError) as ctx:
                        model.transform(self.df_unsup, str(out_dir))

            self.assertTrue(state["published"])
            self.assertGreater(len(png_bytes_written["data"]), 0)
            self.assertEqual(state["fired_count"], 1)
            self.assertFalse(state["armed"])
            self.assertIs(ctx.exception.__cause__, injected_lstat_err)
            self.assertIn("without accredited creation identity", str(ctx.exception))
            self._assert_sentinel_intact(
                out_dir / "png" / "images" / "000000.png",
                png_bytes_written["data"],
                png_bytes_written["sha"],
            )
            # Sibling npy_abs was still accredited by _register_dual_artifacts and cleaned cleanly.
            self.assertFalse(os.path.lexists(out_dir / "npy" / "images" / "000000.npy"))
            self.assertFalse(os.path.lexists(out_dir / "npy"))

    def test_04_root_or_root_ancestor_replaced_and_missing_root_state_fail_closed(self):
        """Refuse ALL deletions if root, root ancestor, root identity, root state, or unowned appearing root is compromised."""
        model = BarGraph(problem="unsupervised", format="both")
        model.fit(self.df_unsup)

        for mode in (
            "root_replaced_by_symlink",
            "root_ancestor_replaced_by_symlink",
            "root_swapped_with_foreign_real_dir",
            "missing_root_state_fail_closed",
            "root_identity_lost_before_rollback",
        ):
            with self.subTest(mode=mode):
                stage = self.root / f"case04_{mode}"
                stage.mkdir()
                parent_dir = stage / "parent"
                parent_dir.mkdir()
                out_dir = parent_dir / "out"
                injected_err = OSError(f"injected_primary_fail_{mode}")
                png_sentinel_bytes = f"ROOT_PNG_{mode}".encode("utf-8")
                npy_sentinel_bytes = f"ROOT_NPY_{mode}".encode("utf-8")
                sentinels = []

                orig_write = model._img_to_files
                calls = {"n": 0}

                def sabotage_root(mat, png_p, npy_p):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        return orig_write(mat, png_p, npy_p)
                    if mode == "root_replaced_by_symlink":
                        foreign_root = stage / "foreign_root"
                        p_sent = foreign_root / "png" / "images" / "000000.png"
                        n_sent = foreign_root / "npy" / "images" / "000000.npy"
                        sentinels.append((p_sent, png_sentinel_bytes, _write_sentinel(p_sent, png_sentinel_bytes)))
                        sentinels.append((n_sent, npy_sentinel_bytes, _write_sentinel(n_sent, npy_sentinel_bytes)))
                        shutil.move(str(out_dir), str(stage / "orig_out"))
                        os.symlink(str(foreign_root), str(out_dir))
                    elif mode == "root_ancestor_replaced_by_symlink":
                        foreign_parent = stage / "foreign_parent"
                        p_sent = foreign_parent / "out" / "png" / "images" / "000000.png"
                        n_sent = foreign_parent / "out" / "npy" / "images" / "000000.npy"
                        sentinels.append((p_sent, png_sentinel_bytes, _write_sentinel(p_sent, png_sentinel_bytes)))
                        sentinels.append((n_sent, npy_sentinel_bytes, _write_sentinel(n_sent, npy_sentinel_bytes)))
                        shutil.move(str(parent_dir), str(stage / "orig_parent"))
                        os.symlink(str(foreign_parent), str(parent_dir))
                    elif mode == "root_swapped_with_foreign_real_dir":
                        shutil.move(str(out_dir), str(stage / "orig_out_held"))
                        p_sent = out_dir / "png" / "images" / "000000.png"
                        n_sent = out_dir / "npy" / "images" / "000000.npy"
                        sentinels.append((p_sent, png_sentinel_bytes, _write_sentinel(p_sent, png_sentinel_bytes)))
                        sentinels.append((n_sent, npy_sentinel_bytes, _write_sentinel(n_sent, npy_sentinel_bytes)))
                    elif mode == "missing_root_state_fail_closed":
                        delattr(model, "_AbstractImageMethod__dual_root")
                        delattr(model, "_AbstractImageMethod__dual_folder_raw")
                    elif mode == "root_identity_lost_before_rollback":
                        # Keep __dual_root and __dual_folder_raw intact, but drop accredited root identity.
                        setattr(model, "_AbstractImageMethod__dual_root_identity", None)
                    raise injected_err

                with patch.object(model, "_img_to_files", side_effect=sabotage_root):
                    with self.assertRaises(RuntimeError) as ctx:
                        model.transform(self.df_unsup, str(out_dir))

                self.assertIs(ctx.exception.__cause__, injected_err)
                self.assertIn("rollback failed", str(ctx.exception).lower())
                for s_path, s_bytes, s_sha in sentinels:
                    self._assert_sentinel_intact(s_path, s_bytes, s_sha)
                if mode in ("missing_root_state_fail_closed", "root_identity_lost_before_rollback"):
                    self.assertTrue((out_dir / "png" / "images" / "000000.png").is_file())
                    self.assertTrue((out_dir / "npy" / "images" / "000000.npy").is_file())
                if mode == "root_identity_lost_before_rollback":
                    self.assertIn("without accredited identity", str(ctx.exception))

        # SR02 dedicated subcases: initially absent root appears BEFORE creation (during fit_transform._fitAlg),
        # both as a foreign empty dir and with a foreign sentinel file. Must reject safely without writing or deleting it.
        for with_sentinel in (False, True):
            with self.subTest(mode="absent_root_appears_before_creation", with_sentinel=with_sentinel):
                m_ft = BarGraph(problem="unsupervised", format="both")
                out_dir = self.root / f"case04_appearing_root_sent_{with_sentinel}"
                foreign_id = {}
                sentinel_bytes = b"FOREIGN_APPEARING_ROOT_SENTINEL_SR02"
                sentinel_file = out_dir / "foreign_keep.txt"
                sentinel_sha = {"value": ""}
                orig_fit = m_ft._fitAlg

                def plant_foreign_root_during_fit(x, y):
                    orig_fit(x, y)
                    os.mkdir(out_dir)
                    st = os.lstat(out_dir)
                    foreign_id["dev_ino"] = (st.st_dev, st.st_ino)
                    if with_sentinel:
                        sentinel_sha["value"] = _write_sentinel(sentinel_file, sentinel_bytes)

                with patch.object(m_ft, "_fitAlg", side_effect=plant_foreign_root_during_fit):
                    with self.assertRaises(RuntimeError) as ctx:
                        m_ft.fit_transform(self.df_unsup, str(out_dir))

                self.assertFalse(m_ft._fitted)
                self.assertIsInstance(ctx.exception.__cause__, ValueError)
                self.assertIn("appeared unexpectedly before creation", str(ctx.exception.__cause__))
                self.assertIn("without accredited identity", str(ctx.exception))
                self.assertTrue(out_dir.is_dir())
                self.assertFalse(out_dir.is_symlink())
                after_st = os.lstat(out_dir)
                self.assertEqual((after_st.st_dev, after_st.st_ino), foreign_id["dev_ino"])
                if with_sentinel:
                    self._assert_sentinel_intact(sentinel_file, sentinel_bytes, sentinel_sha["value"])
                    self.assertEqual(list(out_dir.iterdir()), [sentinel_file])
                else:
                    self.assertEqual(list(out_dir.iterdir()), [])

    def test_05_darwin_authenticated_system_root_symlink_legitimate_rollback(self):
        """Preserve authenticated macOS /tmp -> /private/tmp exception during legitimate rollback and tampering checks."""
        if sys.platform != "darwin" or not Path("/tmp").is_symlink():
            self.skipTest("Authenticated Darwin /tmp root symlink test applies only on macOS")

        model = BarGraph(problem="unsupervised", format="both")
        model.fit(self.df_unsup)

        with tempfile.TemporaryDirectory(prefix="tintolib_sec_rb01_tmp_", dir="/tmp") as tmp_raw:
            out_ok = Path(tmp_raw) / "darwin_legit_rb"
            orig_write = model._img_to_files
            calls = {"n": 0}
            err_ok = OSError("darwin_legit_injected_fail")

            def fail_second(mat, png_p, npy_p):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise err_ok
                return orig_write(mat, png_p, npy_p)

            with patch.object(model, "_img_to_files", side_effect=fail_second):
                with self.assertRaises(OSError) as ctx_ok:
                    model.transform(self.df_unsup, str(out_ok))
            self.assertIs(ctx_ok.exception, err_ok)
            self.assertFalse(os.path.lexists(out_ok))

            out_bad = Path(tmp_raw) / "darwin_tampered_rb"
            backup_bad = Path(tmp_raw) / "darwin_moved_orig"
            foreign_dir = out_bad / "foreign_dir"
            foreign_file = foreign_dir / "000000.png"
            sentinel_bytes = b"DARWIN_TMP_FOREIGN_SENTINEL"
            sentinel_sha = {"value": ""}
            err_bad = OSError("darwin_tampered_injected_fail")
            calls_bad = {"n": 0}

            def tamper_second(mat, png_p, npy_p):
                calls_bad["n"] += 1
                if calls_bad["n"] == 1:
                    return orig_write(mat, png_p, npy_p)
                sentinel_sha["value"] = _write_sentinel(foreign_file, sentinel_bytes)
                shutil.move(str(out_bad / "png" / "images"), str(backup_bad))
                os.symlink(str(foreign_dir), str(out_bad / "png" / "images"))
                raise err_bad

            with patch.object(model, "_img_to_files", side_effect=tamper_second):
                with self.assertRaises(RuntimeError) as ctx_bad:
                    model.transform(self.df_unsup, str(out_bad))
            self.assertIs(ctx_bad.exception.__cause__, err_bad)
            self._assert_sentinel_intact(foreign_file, sentinel_bytes, sentinel_sha["value"])
            self.assertFalse(os.path.lexists(out_bad / "npy"))

    def test_06_directory_cleanup_preserves_foreign_subtree_empty_dir_and_roots(self):
        """Directory cleanup rejects substituted/unaccredited subtrees, preserves foreign empty dirs, and handles pre-pair failures."""
        model = BarGraph(problem="unsupervised", format="both")
        model.fit(self.df_unsup)

        # (a) Substituted symlink subdir pointing to foreign dir with foreign file + nested foreign empty dir.
        with self.subTest(case="symlink_subtree_with_foreign_file_and_empty_dir"):
            out_dir = self.root / "case06a_out"
            backup = self.root / "case06a_orig_png_sub"
            foreign_dir = out_dir / "foreign_subtree"
            foreign_file = foreign_dir / "keep_foreign.txt"
            foreign_empty = foreign_dir / "foreign_empty_subdir"
            sentinel_bytes = b"CASE06A_FOREIGN_CONTENT"
            sentinel_sha = {"value": ""}
            injected_err = OSError("injected_fail_case06a")
            orig_write = model._img_to_files
            calls = {"n": 0}

            def swap_symlink_subtree(mat, png_p, npy_p):
                calls["n"] += 1
                if calls["n"] == 1:
                    return orig_write(mat, png_p, npy_p)
                sentinel_sha["value"] = _write_sentinel(foreign_file, sentinel_bytes)
                foreign_empty.mkdir(parents=True, exist_ok=True)
                shutil.move(str(out_dir / "png" / "images"), str(backup))
                os.symlink(str(foreign_dir), str(out_dir / "png" / "images"))
                raise injected_err

            with patch.object(model, "_img_to_files", side_effect=swap_symlink_subtree):
                with self.assertRaises(RuntimeError) as ctx:
                    model.transform(self.df_unsup, str(out_dir))
            self.assertIs(ctx.exception.__cause__, injected_err)
            self._assert_sentinel_intact(foreign_file, sentinel_bytes, sentinel_sha["value"])
            self.assertTrue(foreign_empty.is_dir())
            self.assertTrue((out_dir / "png" / "images").is_symlink())
            self.assertFalse(os.path.lexists(out_dir / "npy"))

        # (b) Real directory identity swap with/without foreign empty child at png/images (no symlink).
        for has_child in (True, False):
            with self.subTest(case="swapped_real_dir_identity_mismatch", has_child=has_child):
                out_dir = self.root / f"case06b_out_{has_child}"
                held_orig = self.root / f"case06b_orig_png_sub_held_{has_child}"
                injected_err = OSError(f"injected_fail_case06b_{has_child}")
                orig_write = model._img_to_files
                calls = {"n": 0}

                def swap_real_dir(mat, png_p, npy_p):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        return orig_write(mat, png_p, npy_p)
                    png_sub = out_dir / "png" / "images"
                    shutil.move(str(png_sub), str(held_orig))
                    if has_child:
                        (png_sub / "foreign_empty_child").mkdir(parents=True)
                    else:
                        png_sub.mkdir()
                    raise injected_err

                with patch.object(model, "_img_to_files", side_effect=swap_real_dir):
                    with self.assertRaises(RuntimeError) as ctx:
                        model.transform(self.df_unsup, str(out_dir))
                self.assertIs(ctx.exception.__cause__, injected_err)
                self.assertTrue((out_dir / "png" / "images").is_dir())
                if has_child:
                    self.assertTrue((out_dir / "png" / "images" / "foreign_empty_child").is_dir())
                self.assertFalse(os.path.lexists(out_dir / "npy"))

        # (c) SR03: directory lacks accredited creation identity before rollback -> refuse rmdir on empty dir,
        # while cleaning accredited sibling npy subtree cleanly.
        with self.subTest(case="missing_dir_identity_before_rollback_preserves_empty_dir"):
            out_dir = self.root / "case06c_missing_dir_id"
            injected_err = OSError("injected_fail_case06c_missing_dir_id")
            orig_write = model._img_to_files
            calls = {"n": 0}

            def drop_dir_identity(mat, png_p, npy_p):
                calls["n"] += 1
                if calls["n"] == 1:
                    return orig_write(mat, png_p, npy_p)
                png_sub = out_dir / "png" / "images"
                # Remove sample file so png/images is empty; drop its accredited directory identity.
                (png_sub / "000000.png").unlink()
                canon_sub = str(png_sub.resolve())
                dir_ids = getattr(model, "_AbstractImageMethod__dual_created_dir_identities")
                dir_ids.pop(canon_sub, None)
                raise injected_err

            with patch.object(model, "_img_to_files", side_effect=drop_dir_identity):
                with self.assertRaises(RuntimeError) as ctx:
                    model.transform(self.df_unsup, str(out_dir))
            self.assertIs(ctx.exception.__cause__, injected_err)
            self.assertIn("without accredited creation identity", str(ctx.exception))
            self.assertTrue((out_dir / "png" / "images").is_dir())
            self.assertEqual(list((out_dir / "png" / "images").iterdir()), [])
            self.assertFalse(os.path.lexists(out_dir / "npy"))

        # (d) Failure BEFORE first pair is registered (dirs created, zero files registered):
        # new root is removed; pre-existing empty root is preserved empty.
        for existed in (False, True):
            with self.subTest(case="fail_before_first_pair_registration", existed=existed):
                out_dir = self.root / f"case06d_existed_{existed}"
                if existed:
                    out_dir.mkdir()
                injected_err = OSError(f"injected_fail_first_pair_existed_{existed}")

                def fail_immediately(mat, png_p, npy_p):
                    raise injected_err

                with patch.object(model, "_img_to_files", side_effect=fail_immediately):
                    with self.assertRaises(OSError) as ctx:
                        model.transform(self.df_unsup, str(out_dir))
                self.assertIs(ctx.exception, injected_err)
                if existed:
                    self.assertTrue(out_dir.is_dir())
                    self.assertEqual(list(out_dir.iterdir()), [])
                else:
                    self.assertFalse(os.path.lexists(out_dir))

    def test_07_mapping_method_tinto_manifest_rollback_and_tampered_csv_subdir(self):
        """MappingMethod (TINTO): ordinary manifest-failure rollback (new & pre-existing root) and tampered subdir rejection."""
        for existed in (False, True):
            with self.subTest(case="tinto_ordinary_manifest_rollback", existed=existed):
                model = TINTO(problem="classification", pixels=8, blur=False, format="both", relocate=None)
                out_dir = self.root / f"case07a_tinto_existed_{existed}"
                if existed:
                    out_dir.mkdir()
                injected_err = OSError(f"injected_tinto_manifest_fail_{existed}")
                real_ag = image_io._atomic_group

                def fail_on_manifest(pairs, *, overwrite=False):
                    if any(str(p).endswith("image_exports.csv") for p, _ in pairs):
                        raise injected_err
                    return real_ag(pairs, overwrite=overwrite)

                with patch.object(image_io, "_atomic_group", side_effect=fail_on_manifest):
                    with self.assertRaises(OSError) as ctx:
                        model.fit_transform(self.df_cls, str(out_dir))
                self.assertIs(ctx.exception, injected_err)
                self.assertFalse(model._fitted)
                if existed:
                    self.assertTrue(out_dir.is_dir())
                    self.assertEqual(list(out_dir.iterdir()), [])
                else:
                    self.assertFalse(os.path.lexists(out_dir))

        with self.subTest(case="tinto_tampered_png_00_before_manifest_fail"):
            model = TINTO(problem="classification", pixels=8, blur=False, format="both", relocate=None)
            model.fit(self.df_cls)
            out_dir = self.root / "case07b_tinto_tampered"
            backup_00 = self.root / "case07b_orig_png_00"
            foreign_dir = out_dir / "foreign_tinto_dir"
            foreign_png = foreign_dir / "000000.png"
            sentinel_bytes = b"TINTO_FOREIGN_INTERNAL_000000_PNG"
            sentinel_sha = {"value": ""}
            injected_err = OSError("injected_tinto_manifest_fail_tampered")
            real_ag = image_io._atomic_group

            def hijack_before_manifest(pairs, *, overwrite=False):
                if any(str(p).endswith("image_exports.csv") for p, _ in pairs):
                    sentinel_sha["value"] = _write_sentinel(foreign_png, sentinel_bytes)
                    shutil.move(str(out_dir / "png" / "00"), str(backup_00))
                    os.symlink(str(foreign_dir), str(out_dir / "png" / "00"))
                    raise injected_err
                return real_ag(pairs, overwrite=overwrite)

            with patch.object(image_io, "_atomic_group", side_effect=hijack_before_manifest):
                with self.assertRaises(RuntimeError) as ctx:
                    model.transform(self.df_cls, str(out_dir))

            self.assertIs(ctx.exception.__cause__, injected_err)
            self._assert_sentinel_intact(foreign_png, sentinel_bytes, sentinel_sha["value"])
            self.assertFalse(os.path.lexists(out_dir / "features_positions.csv"))
            self.assertFalse(os.path.lexists(out_dir / "png" / "01"))
            self.assertFalse(os.path.lexists(out_dir / "npy"))

    def test_08_runtime_rollback_fields_excluded_from_persistence_and_clean_both_parity(self):
        """Verify all rollback runtime fields never persist, BarGraph achieves exact PNG/NPY & pre/post persistence parity, and overrides succeed."""
        # (a) BarGraph: exact decoded PNG L == NPY uint8 parity + exact pre/post persistence equivalence.
        with self.subTest(encoder="BarGraph"):
            out_ft = self.root / "case08_bargraph_ft"
            out_tr = self.root / "case08_bargraph_tr"
            pkl_path = self.root / "case08_bargraph.pkl"

            m = BarGraph(problem="unsupervised", format="both")
            m.fit_transform(self.df_unsup, str(out_ft))
            self.assertTrue(m._fitted)
            man_ft, prob_ft = self._assert_clean_dual_output(
                out_ft, "unsupervised.csv", len(self.df_unsup), expect_fp=False
            )

            m.saveHyperparameters(str(pkl_path))
            with pkl_path.open("rb") as f:
                saved = pickle.load(f)
            for key in _RUNTIME_ROLLBACK_KEYS:
                self.assertNotIn(key, saved, f"Runtime key leaked into BarGraph pickle: {key}")

            reloaded = BarGraph(problem="unsupervised")
            reloaded.loadHyperparameters(str(pkl_path))
            self.assertEqual(reloaded.format, "both")
            reloaded.transform(self.df_unsup, str(out_tr))
            man_tr, prob_tr = self._assert_clean_dual_output(
                out_tr, "unsupervised.csv", len(self.df_unsup), expect_fp=False
            )

            # Exact pre/post persistence equivalence for manifest, problem CSV, decoded PNG L, and NPY uint8.
            pd.testing.assert_frame_equal(man_ft, man_tr, check_exact=True)
            pd.testing.assert_frame_equal(prob_ft, prob_tr, check_exact=True)
            self.assertEqual(man_ft["sample_index"].tolist(), list(range(len(self.df_unsup))))
            for _, row in man_ft.iterrows():
                with Image.open(out_ft / row["png"]) as im_ft:
                    self.assertEqual(im_ft.mode, "L")
                    png_ft_arr = np.asarray(im_ft, dtype=np.uint8)
                with Image.open(out_tr / row["png"]) as im_tr:
                    self.assertEqual(im_tr.mode, "L")
                    png_tr_arr = np.asarray(im_tr, dtype=np.uint8)
                npy_ft_arr = np.load(out_ft / row["npy"])
                npy_tr_arr = np.load(out_tr / row["npy"])
                self.assertEqual(npy_ft_arr.dtype, np.uint8)
                self.assertEqual(npy_tr_arr.dtype, np.uint8)
                self.assertEqual(npy_ft_arr.ndim, 2)
                np.testing.assert_array_equal(png_ft_arr, npy_ft_arr)
                np.testing.assert_array_equal(png_tr_arr, npy_tr_arr)
                np.testing.assert_array_equal(npy_ft_arr, npy_tr_arr)

        # (b) BIE and Clusters: verify runtime-key stripping, override loadHyperparameters, and clean BOTH export.
        with self.subTest(encoder="BIE"):
            out_ft = self.root / "case08_bie_ft"
            out_tr = self.root / "case08_bie_tr"
            pkl_path = self.root / "case08_bie.pkl"

            bie = BIE(problem="classification", correlated=True, precision=32, format="both")
            bie.fit_transform(self.df_cls, str(out_ft))
            self._assert_clean_dual_output(out_ft, "classification.csv", len(self.df_cls), expect_fp=False)
            bie.saveHyperparameters(str(pkl_path))
            with pkl_path.open("rb") as f:
                saved = pickle.load(f)
            for key in _RUNTIME_ROLLBACK_KEYS:
                self.assertNotIn(key, saved, f"Runtime key leaked into BIE pickle: {key}")

            bie_recv = BIE(problem="classification")
            bie_recv.loadHyperparameters(str(pkl_path))
            self.assertEqual(bie_recv.format, "both")
            bie_recv.transform(self.df_cls, str(out_tr))
            self._assert_clean_dual_output(out_tr, "classification.csv", len(self.df_cls), expect_fp=False)

        with self.subTest(encoder="Clusters"):
            out_ft = self.root / "case08_clusters_ft"
            out_tr = self.root / "case08_clusters_tr"
            pkl_path = self.root / "case08_clusters.pkl"

            cl = Clusters(
                problem="classification",
                algorithm="kmeans",
                n_clusters=4,
                random_seed=1,
                format="both",
            )
            cl.fit_transform(self.df_cls, str(out_ft))
            self._assert_clean_dual_output(out_ft, "classification.csv", len(self.df_cls), expect_fp=False)
            cl.saveHyperparameters(str(pkl_path))
            with pkl_path.open("rb") as f:
                saved = pickle.load(f)
            for key in _RUNTIME_ROLLBACK_KEYS:
                self.assertNotIn(key, saved, f"Runtime key leaked into Clusters pickle: {key}")

            cl_recv = Clusters(problem="classification", algorithm="kmeans", n_clusters=4)
            cl_recv.loadHyperparameters(str(pkl_path))
            self.assertEqual(cl_recv.format, "both")
            cl_recv.transform(self.df_cls, str(out_tr))
            self._assert_clean_dual_output(out_tr, "classification.csv", len(self.df_cls), expect_fp=False)

        # (c) TINTO (MappingMethod): verify clean fit_transform + features_positions.csv + runtime-key stripping.
        with self.subTest(encoder="TINTO"):
            out_ft = self.root / "case08_tinto_ft"
            pkl_path = self.root / "case08_tinto.pkl"

            tinto = TINTO(problem="classification", pixels=8, blur=False, format="both", relocate=None)
            tinto.fit_transform(self.df_cls, str(out_ft))
            self._assert_clean_dual_output(out_ft, "classification.csv", len(self.df_cls), expect_fp=True)
            tinto.saveHyperparameters(str(pkl_path))
            with pkl_path.open("rb") as f:
                saved = pickle.load(f)
            for key in _RUNTIME_ROLLBACK_KEYS:
                self.assertNotIn(key, saved, f"Runtime key leaked into TINTO pickle: {key}")

    def _assert_clean_dual_output(self, out_dir: Path, problem_csv: str, expected_rows: int, *, expect_fp: bool):
        manifest_path = out_dir / "image_exports.csv"
        prob_path = out_dir / problem_csv
        self.assertTrue(manifest_path.is_file())
        self.assertTrue(prob_path.is_file())
        if expect_fp:
            self.assertTrue((out_dir / "features_positions.csv").is_file())
        manifest = pd.read_csv(manifest_path)
        prob_df = pd.read_csv(prob_path)
        self.assertEqual(len(manifest), expected_rows)
        self.assertEqual(len(prob_df), expected_rows)
        self.assertEqual(list(manifest.columns), ["sample_index", "png", "npy"])
        self.assertEqual(manifest["png"].tolist(), prob_df["images"].tolist())
        for _, row in manifest.iterrows():
            png_p = out_dir / row["png"]
            npy_p = out_dir / row["npy"]
            self.assertTrue(png_p.is_file())
            self.assertTrue(npy_p.is_file())
            arr = np.load(npy_p)
            self.assertGreater(arr.size, 0)
            self.assertTrue(np.isfinite(arr).all())
        return manifest, prob_df


if __name__ == "__main__":
    unittest.main()
