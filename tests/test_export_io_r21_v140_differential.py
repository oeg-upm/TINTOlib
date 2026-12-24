"""EXPORT-IO-R2.1 differential legacy parity tests against authentic TINTOlib v1.4.0.

Prepared statically; NOT executed during static preparation.
Requires ``TINTO_BASE_V140_DIR`` (unmodified v1.4.0 git archive of commit
``75842497a83aca5a5c493ae6ab0fb0909388a785``) and ``TINTO_CANDIDATE_DIR``
(isolated R2.1 patched source tree) set by the consolidated launcher.

Each side executes in an isolated Python subprocess with ``PYTHONPATH`` pinned
exclusively to its own source tree so ``sys.modules`` is never shared.
Verifies:
1. Legacy single-format ``format='png'`` and ``format='npy'`` parity across
   TINTO, IGTD, DeepInsight, Fotomics, REFINED (non-MPI transform-only),
   BIE/cBIE (32/64-bit, correlated=True/False), and Clusters (monochannel/RGB).
2. Legacy PNG pixel parity for the 5 non-target encoders (BarGraph,
   DistanceMatrix, Combination, FeatureWrap, SuperTML writer).
3. Cross-version pickle compatibility: models fitted and saved with authentic
   v1.4.0 load cleanly into R2.1, reproduce identical legacy PNGs, and support
   subsequent ``format='both'`` export without refitting.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


_WORKER_SCRIPT = r"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

expected_root = Path(os.environ["EXPECTED_TINTOLIB_ROOT"]).resolve()
spec = importlib.util.find_spec("TINTOlib")
assert spec is not None and spec.origin is not None, "TINTOlib not importable"
origin = Path(spec.origin).resolve()
assert origin.is_relative_to(expected_root), f"Isolation breach: {origin} vs {expected_root}"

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

mode = sys.argv[1]
out_root = Path(sys.argv[2])
out_root.mkdir(parents=True, exist_ok=True)


def make_df(problem, n_samples=12, n_features=6, seed=20261206):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        rng.uniform(0.1, 0.9, size=(n_samples, n_features)),
        columns=[f"x{i}" for i in range(n_features)],
        index=np.arange(100, 100 + n_samples),
    )
    if problem == "classification":
        df["target"] = np.arange(n_samples) % 2
    elif problem == "regression":
        df["target"] = 1.5 * df["x0"] - 0.8 * df["x1"] + 0.3 * df["x2"]
    return df


if mode in ("legacy_exports", "legacy_exports_candidate"):
    summary = {"origin": str(origin), "cases": []}
    is_candidate = mode == "legacy_exports_candidate"

    # 1. Mapping encoders (TINTO, IGTD, DeepInsight, Fotomics): png & npy
    mapping_cases = [
        ("TINTO", lambda **kw: TINTO(pixels=8, blur=False, **kw)),
        ("IGTD", lambda **kw: IGTD(scale=[2, 3], max_step=20, val_step=5, **kw)),
        ("DeepInsight", lambda **kw: DeepInsight(image_dim=8, **kw)),
        ("Fotomics", lambda **kw: Fotomics(image_dim=8, **kw)),
    ]
    for name, factory in mapping_cases:
        for problem in ("classification", "unsupervised"):
            df = make_df(problem)
            for fmt in ("png", "npy"):
                case_id = f"{name}_{problem}_{fmt}"
                d = out_root / case_id
                extra_kw = {}
                if is_candidate and name == "IGTD" and fmt == "png":
                    # Explicit png_clip=None isolates historical matplotlib visual autoscale on TRAIN;
                    # v1.4.0 worker is never passed png_clip.
                    extra_kw["png_clip"] = None
                if is_candidate and name in ("TINTO", "DeepInsight", "Fotomics"):
                    extra_kw["relocate"] = None
                m = factory(problem=problem, format=fmt, zoom=2, **extra_kw)
                m.fit_transform(df, str(d))
                summary["cases"].append(case_id)

    if is_candidate:
        # Separate candidate-only check: omitted png_clip on IGTD defaults to 'auto' for PNG.
        df_ig_default = make_df("classification")
        m_ig_def = IGTD(problem="classification", scale=[2, 3], max_step=20, val_step=5, format="png", zoom=2)
        assert m_ig_def.png_clip == "auto", f"Expected IGTD default png_clip='auto', got {m_ig_def.png_clip!r}"
        m_ig_def.fit_transform(df_ig_default, str(out_root / "IGTD_candidate_default_png_auto"))
        summary["igtd_default_png_clip"] = m_ig_def.png_clip

    # 2. REFINED transform-only (no MPI): png & npy
    df_ref = make_df("unsupervised", n_samples=6, n_features=6)
    coords = np.array([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], dtype=int)
    for fmt in ("png", "npy"):
        case_id = f"REFINED_unsupervised_{fmt}"
        d = out_root / case_id
        m = REFINED(problem="unsupervised", transformer=None, format=fmt, zoom=2, n_processors=2)
        m.gene_names_MDS = list(range(6))
        m.coords_MDS = coords
        m.map_in_int_MDS = np.zeros((3, 3), dtype=int)
        m._build_features_mapping(df_ref.columns, coords)
        m._fitted = True
        m.transform(df_ref, str(d))
        summary["cases"].append(case_id)

    # 3. BIE / cBIE legacy PNG (32/64-bit, correlated=True/False, classification/regression/unsupervised)
    bie_orders = {}
    for correlated in (True, False):
        for precision in (32, 64):
            for problem in ("classification", "regression", "unsupervised"):
                df = make_df(problem, n_samples=8, n_features=4)
                case_id = f"BIE_corr{int(correlated)}_p{precision}_{problem}_png"
                d = out_root / case_id
                m = BIE(problem=problem, transformer=None, precision=precision, zoom=2, correlated=correlated)
                m.fit_transform(df, str(d))
                bie_orders[case_id] = list(m._BIE__columns_sorted)
                summary["cases"].append(case_id)
    summary["bie_orders"] = bie_orders

    # 4. Clusters legacy PNG (monochannel kmeans + RGB mixMethod)
    cl_configs = [
        ("Clusters_kmeans", dict(algorithm="kmeans", n_clusters=4, random_seed=1)),
        (
            "Clusters_mixRGB",
            dict(
                algorithm="mixMethod",
                ensamMethod=["kmeans", "gaussianMix"],
                n_clusters=4,
                random_seed=1,
            ),
        ),
    ]
    for name, cfg in cl_configs:
        for problem in ("classification", "unsupervised"):
            df = make_df(problem, n_samples=16, n_features=6)
            case_id = f"{name}_{problem}_png"
            d = out_root / case_id
            m = Clusters(problem=problem, **cfg)
            m.fit_transform(df, str(d))
            summary["cases"].append(case_id)

    # 5. Non-target 5 methods legacy PNG writers
    non_target_dir = out_root / "non_target_png"
    non_target_dir.mkdir(parents=True, exist_ok=True)
    gray = np.array([[0.0, 0.5, 1.0], [1.0, 0.25, 0.0]], dtype=np.float64)
    binary = (gray > 0.4).astype(np.float64)
    rgb = np.stack([gray, gray[::-1], binary], axis=-1)
    q = np.rint(gray * 255.0).astype(np.uint8)
    color = np.stack([q, q[::-1], q], axis=-1)
    writers = [
        ("BarGraph", BarGraph(zoom=2), binary[..., None]),
        ("DistanceMatrix", DistanceMatrix(), gray),
        ("Combination", Combination(), rgb),
        ("FeatureWrap", FeatureWrap(), q.astype(int)),
        ("SuperTML", SuperTML(), Image.fromarray(color)),
    ]
    for name, m, raster in writers:
        m._img_to_file(raster, str(non_target_dir / f"{name}.png"))
    summary["cases"].append("non_target_png")

    (out_root / "summary.json").write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")

elif mode == "save_v140_pickles":
    df_cls = make_df("classification", n_samples=16, n_features=6)
    df_bie = make_df("classification", n_samples=10, n_features=4)
    models = [
        ("tinto", TINTO(problem="classification", pixels=8, blur=False), df_cls),
        ("igtd", IGTD(problem="classification", scale=[2, 3], max_step=20, val_step=5), df_cls),
        ("cbie", BIE(problem="classification", transformer=None, precision=32, correlated=True), df_bie),
        ("bie_classic", BIE(problem="classification", transformer=None, precision=64, correlated=False), df_bie),
        ("clusters_gray", Clusters(problem="classification", algorithm="kmeans", n_clusters=4, random_seed=1), df_cls),
        (
            "clusters_rgb",
            Clusters(
                problem="classification",
                algorithm="mixMethod",
                ensamMethod=["kmeans", "gaussianMix"],
                n_clusters=4,
                random_seed=1,
            ),
            df_cls,
        ),
    ]
    for tag, m, df in models:
        m.fit(df)
        m.saveHyperparameters(str(out_root / f"{tag}.pkl"))
        m.transform(df.iloc[:4], str(out_root / f"ref_png_{tag}"))

elif mode == "load_v140_pickles_in_r21":
    pkl_dir = Path(sys.argv[3])
    df_cls = make_df("classification", n_samples=16, n_features=6)
    df_bie = make_df("classification", n_samples=10, n_features=4)
    specs = [
        ("tinto", TINTO(problem="classification", pixels=8, blur=False), df_cls),
        ("igtd", IGTD(problem="classification", scale=[2, 3], max_step=20, val_step=5), df_cls),
        ("cbie", BIE(problem="classification", transformer=None), df_bie),
        ("bie_classic", BIE(problem="classification", transformer=None), df_bie),
        ("clusters_gray", Clusters(problem="classification", algorithm="kmeans", n_clusters=4), df_cls),
        (
            "clusters_rgb",
            Clusters(
                problem="classification",
                algorithm="mixMethod",
                ensamMethod=["kmeans", "gaussianMix"],
                n_clusters=4,
            ),
            df_cls,
        ),
    ]
    igtd_legacy_report = {}
    for tag, m, df in specs:
        m.loadHyperparameters(str(pkl_dir / f"{tag}.pkl"))
        if tag == "igtd":
            # Authentic v1.4.0 IGTD pickles lack TRAIN intensity bounds: must reject transform
            # descriptively with zero images produced, then recover cleanly after refit on a fresh fixture.
            assert m.intensity_bounds_ is None, "Legacy v1.4.0 IGTD pickle must report intensity_bounds_=None"
            assert m.fitted_state_["intensity_bounds_status"] == "unavailable"
            blocked_dir = out_root / "blocked_legacy_igtd"
            try:
                m.transform(df.iloc[:4], str(blocked_dir))
            except RuntimeError as exc:
                igtd_legacy_report["error_type"] = type(exc).__name__
                igtd_legacy_report["error_message"] = str(exc)
            else:
                raise AssertionError("Expected RuntimeError transforming legacy v1.4.0 IGTD pickle without bounds")
            assert not blocked_dir.exists(), "Blocked legacy IGTD transform must not create output files"

            fresh_df = make_df("classification", n_samples=12, n_features=6, seed=20261222)
            m.fit(fresh_df)
            assert m.intensity_bounds_ is not None
            m.format = "both"
            m.png_clip = "auto"
            m.transform(fresh_df.iloc[:4], str(out_root / "refitted_both_igtd"))
            igtd_legacy_report["refitted_bounds"] = list(m.intensity_bounds_)
            continue

        m.transform(df.iloc[:4], str(out_root / f"loaded_png_{tag}"))
        # After loading an authentic v1.4.0 pickle, opt-in dual export must also work cleanly.
        m.format = "both"
        m.transform(df.iloc[:4], str(out_root / f"loaded_both_{tag}"))
    (out_root / "igtd_legacy_report.json").write_text(
        json.dumps(igtd_legacy_report, sort_keys=True), encoding="utf-8"
    )
"""


class DifferentialLegacyParityAgainstV140Tests(unittest.TestCase):
    """Compare R2.1 legacy outputs directly against unmodified TINTOlib v1.4.0."""

    def setUp(self):
        base_env = os.environ.get("TINTO_BASE_V140_DIR")
        cand_env = os.environ.get("TINTO_CANDIDATE_DIR")
        if not base_env or not cand_env:
            self.skipTest(
                "HOLD_COVERAGE_V140_DIFFERENTIAL: set TINTO_BASE_V140_DIR and "
                "TINTO_CANDIDATE_DIR to run differential parity against real v1.4.0 "
                "(skip is NOT PASS)"
            )
        self.base_dir = Path(base_env).resolve()
        self.cand_dir = Path(cand_env).resolve()
        self.assertTrue((self.base_dir / "TINTOlib").is_dir())
        self.assertTrue((self.cand_dir / "TINTOlib").is_dir())
        self.assertNotEqual(self.base_dir, self.cand_dir)

        self.tmp = tempfile.TemporaryDirectory(prefix="tintolib_r21_diff_v140_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _run_worker(self, source_tree: Path, mode: str, out_dir: Path, extra_args=()):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(source_tree)
        env["EXPECTED_TINTOLIB_ROOT"] = str(source_tree)
        env["PYTHONSAFEPATH"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["MPLBACKEND"] = "Agg"
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_SCRIPT, mode, str(out_dir), *extra_args],
            cwd=str(source_tree),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            self.fail(
                f"Worker ({mode} on {source_tree.name}) failed with RC={proc.returncode}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

    def _assert_tree_equal(self, dir_a: Path, dir_b: Path, label: str):
        files_a = sorted(p.relative_to(dir_a).as_posix() for p in dir_a.rglob("*") if p.is_file())
        files_b = sorted(p.relative_to(dir_b).as_posix() for p in dir_b.rglob("*") if p.is_file())
        self.assertEqual(files_a, files_b, msg=f"File list mismatch in {label}")
        for rel in files_a:
            pa, pb = dir_a / rel, dir_b / rel
            suf = pa.suffix.lower()
            if suf == ".png":
                with Image.open(pa) as ia, Image.open(pb) as ib:
                    self.assertEqual(ia.mode, ib.mode, msg=f"PNG mode mismatch: {label}/{rel}")
                    np.testing.assert_array_equal(
                        np.array(ia), np.array(ib), err_msg=f"PNG pixels mismatch: {label}/{rel}"
                    )
            elif suf == ".npy":
                aa = np.load(pa, allow_pickle=False)
                ab = np.load(pb, allow_pickle=False)
                self.assertEqual(aa.dtype, ab.dtype, msg=f"NPY dtype mismatch: {label}/{rel}")
                np.testing.assert_array_equal(aa, ab, err_msg=f"NPY values mismatch: {label}/{rel}")
            elif suf == ".csv":
                self.assertEqual(
                    pa.read_text(encoding="utf-8"),
                    pb.read_text(encoding="utf-8"),
                    msg=f"CSV content mismatch: {label}/{rel}",
                )

    def test_legacy_exports_match_authentic_v140_across_all_12_methods(self):
        out_base = self.root / "out_v140"
        out_cand = self.root / "out_r21"
        self._run_worker(self.base_dir, "legacy_exports", out_base)
        self._run_worker(self.cand_dir, "legacy_exports_candidate", out_cand)

        sum_base = json.loads((out_base / "summary.json").read_text(encoding="utf-8"))
        sum_cand = json.loads((out_cand / "summary.json").read_text(encoding="utf-8"))
        self.assertNotEqual(sum_base["origin"], sum_cand["origin"])
        self.assertEqual(sum_base["cases"], sum_cand["cases"])
        self.assertEqual(sum_base["bie_orders"], sum_cand["bie_orders"])
        self.assertEqual(sum_cand["igtd_default_png_clip"], "auto")
        self.assertTrue((out_cand / "IGTD_candidate_default_png_auto" / "classification.csv").is_file())

        for case_id in sum_base["cases"]:
            with self.subTest(case=case_id):
                self._assert_tree_equal(out_base / case_id, out_cand / case_id, case_id)

    def test_authentic_v140_pickles_load_and_match_in_r21(self):
        pkl_root = self.root / "v140_pickles"
        r21_loaded = self.root / "r21_loaded"
        self._run_worker(self.base_dir, "save_v140_pickles", pkl_root)
        self._run_worker(
            self.cand_dir, "load_v140_pickles_in_r21", r21_loaded, extra_args=(str(pkl_root),)
        )

        for tag in ("tinto", "cbie", "bie_classic", "clusters_gray", "clusters_rgb"):
            with self.subTest(model=tag):
                self._assert_tree_equal(
                    pkl_root / f"ref_png_{tag}",
                    r21_loaded / f"loaded_png_{tag}",
                    f"pickle_png_{tag}",
                )
                both_dir = r21_loaded / f"loaded_both_{tag}"
                manifest = pd.read_csv(both_dir / "image_exports.csv")
                self.assertEqual(len(manifest), 4)
                self.assertTrue((both_dir / "png").is_dir())
                self.assertTrue((both_dir / "npy").is_dir())

        with self.subTest(model="igtd_legacy_blocked_and_refit_recovery"):
            report = json.loads((r21_loaded / "igtd_legacy_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["error_type"], "RuntimeError")
            self.assertIn("intensity bounds", report["error_message"])
            self.assertFalse((r21_loaded / "blocked_legacy_igtd").exists())
            self.assertEqual(len(report["refitted_bounds"]), 2)
            refit_dir = r21_loaded / "refitted_both_igtd"
            manifest = pd.read_csv(refit_dir / "image_exports.csv")
            self.assertEqual(len(manifest), 4)
            self.assertTrue((refit_dir / "png").is_dir())
            self.assertTrue((refit_dir / "npy").is_dir())


if __name__ == "__main__":
    unittest.main()
