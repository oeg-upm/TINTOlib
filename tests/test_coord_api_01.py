"""Focused prospective test suite for TINTOlib 1.4.2 COORD-API-01.

Prepared statically in IMPLEMENTATION_PREP_R1, hardened in R2 (R1-F01..R1-F05),
refined in R3 (R2-F01..R2-F05), and updated in R4 (RUNTIME-F01..RUNTIME-F02);
executed strictly under an explicit macOS GO authorization. Zero real/external/
TEST datasets, zero MPI.

Groups:
- Phase 1 (Family A1 + A2): COORD-T01 .. COORD-T06
- Phase 2 (Family B + Family C exclusions): COORD-T07 .. COORD-T09
- Cross-cutting (lifecycle, persistence/legacy, independent base parity):
  COORD-T10 .. COORD-T12
"""

from __future__ import annotations

import copy
import hashlib
import io
import itertools
import json
import math
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import bitstring
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from PIL import Image, ImageFont
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler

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
from TINTOlib.utils import constants
from TINTOlib.utils.coordinates import (
    CLUSTERS_ENTITY_COORDINATES_COLUMNS,
    FEATURE_REGIONS_COLUMNS,
    MAPPING_COORDINATES_COLUMNS,
    coerce_exact_int_vector,
    copy_label,
)


_INLINE_FIXTURES = {
    "synth_mapping_train_6x6.csv": (
        "f0,f1,f2,f3,f4,f5,target\n"
        "0.0,0.05,0.4,0.6,0.8,1.0,0\n"
        "1.0,0.0,0.2,0.8,0.4,0.6,1\n"
        "0.4,1.0,0.0,0.2,1.0,0.0,0\n"
        "0.6,0.4,1.0,0.0,0.2,0.8,1\n"
        "0.2,0.8,0.6,1.0,0.0,0.4,0\n"
        "0.8,0.6,0.8,0.4,0.6,0.2,1\n"
    ),
    "synth_mapping_probe_4x6.csv": (
        "f0,f1,f2,f3,f4,f5,target\n"
        "0.11,0.27,0.43,0.59,0.75,0.91,0\n"
        "0.00,0.22,0.44,0.66,0.88,0.99,1\n"
        "0.95,0.77,0.55,0.33,0.15,0.05,0\n"
        "-0.30,0.25,0.50,0.75,1.40,0.60,1\n"
    ),
    "synth_clusters_train_18x6.csv": (
        "c0,c1,c2,c3,c4,c5,target\n"
        "0.05,0.10,0.08,0.12,0.06,0.15,0\n"
        "0.12,0.04,0.14,0.07,0.11,0.09,0\n"
        "0.08,0.16,0.05,0.15,0.09,0.13,0\n"
        "0.15,0.09,0.11,0.04,0.17,0.06,0\n"
        "0.03,0.13,0.17,0.10,0.04,0.18,0\n"
        "0.18,0.07,0.06,0.18,0.14,0.05,0\n"
        "2.05,2.14,1.92,2.08,1.96,2.11,1\n"
        "1.91,2.02,2.15,1.94,2.12,1.98,1\n"
        "2.16,1.95,2.04,2.18,1.90,2.06,1\n"
        "1.97,2.19,1.88,2.05,2.17,1.93,1\n"
        "2.11,1.89,2.13,1.96,2.03,2.19,1\n"
        "1.88,2.08,1.99,2.14,1.95,2.02,1\n"
        "4.95,0.40,5.10,0.35,4.85,0.48,2\n"
        "5.12,0.28,4.90,0.52,5.08,0.31,2\n"
        "4.82,0.55,5.18,0.26,4.94,0.44,2\n"
        "5.20,0.33,4.86,0.47,5.15,0.29,2\n"
        "4.89,0.49,5.05,0.39,4.78,0.56,2\n"
        "5.04,0.25,4.96,0.58,5.02,0.37,2\n"
    ),
    "synth_bar_regions_4x5.csv": (
        "b0,b1,b2,b3,b4,target\n"
        "0.00,0.25,0.50,0.75,1.00,0\n"
        "1.00,0.80,0.60,0.40,0.20,1\n"
        "0.15,0.35,0.55,0.70,0.90,0\n"
        "-0.50,0.25,0.50,1.50,0.85,1\n"
    ),
    "synth_bie_corr_8x5.csv": (
        "v0,v1,v2,v3,v4,target\n"
        "0.10,0.90,0.50,0.20,0.12,0\n"
        "0.22,0.78,0.15,0.85,0.20,0\n"
        "0.35,0.62,0.80,0.30,0.38,0\n"
        "0.48,0.55,0.25,0.70,0.44,0\n"
        "0.60,0.42,0.90,0.15,0.65,1\n"
        "0.72,0.31,0.20,0.92,0.70,1\n"
        "0.85,0.18,0.75,0.40,0.88,1\n"
        "0.96,0.08,0.35,0.60,0.94,1\n"
    ),
}


def _load_fixture_df(name: str) -> pd.DataFrame:
    fixtures_dir = os.environ.get("COORD01_FIXTURES_DIR")
    if fixtures_dir:
        path = Path(fixtures_dir) / name
        raw = path.read_text(encoding="utf-8")
        if raw != _INLINE_FIXTURES[name]:
            raise AssertionError(f"Fixture {name} mismatch vs frozen inline copy")
        return pd.read_csv(path)
    return pd.read_csv(io.StringIO(_INLINE_FIXTURES[name]))


def _decode_png(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class _InjectNonFiniteOnTransform:
    """Deterministic scaler that passes fit_transform and injects NaN on transform."""

    def fit_transform(self, X, y=None):
        return np.asarray(X, dtype=np.float64).copy()

    def transform(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64).copy()
        arr[0, 0] = np.nan
        return arr


class _InjectNonFiniteOnRow1FitTransform:
    """Deterministic scaler that keeps row 0 finite (writes real files) and injects NaN on row 1
    to trigger a genuine multi-file dual-export rollback during fit_transform."""

    def fit_transform(self, X, y=None):
        arr = np.asarray(X, dtype=np.float64).copy()
        if arr.shape[0] > 1:
            arr[1, 0] = np.nan
        return arr

    def transform(self, X, y=None):
        return np.asarray(X, dtype=np.float64).copy()


class _UncopyableLabel:
    """Custom mutable label whose __deepcopy__ fails to verify safe copy_label rejection."""

    def __deepcopy__(self, memo):
        raise TypeError("cannot deepcopy custom mutable label")


_PARITY_WORKER_CODE = r'''
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

repo_root = Path(sys.argv[1]).resolve(strict=True)
fixtures_dir = Path(sys.argv[2]).resolve(strict=True)
out_root = Path(sys.argv[3]).resolve()
mode = sys.argv[4]  # "base" | "candidate_unqueried" | "candidate_queried"
expected_aim_sha = sys.argv[5]
expected_map_sha = sys.argv[6]
allowed_arial_shas_raw = sys.argv[7] if len(sys.argv) > 7 else ""
manifest_path = Path(sys.argv[8]).resolve() if len(sys.argv) > 8 and sys.argv[8] else (out_root / "parity_manifest.json")

sys.path.insert(0, str(repo_root))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from PIL import Image, ImageFont

import TINTOlib.abstractImageMethod as aim
import TINTOlib.mappingMethod as mm
from TINTOlib.barGraph import BarGraph
from TINTOlib.bie import BIE
from TINTOlib.clusters import Clusters
from TINTOlib.combination import Combination
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.distanceMatrix import DistanceMatrix
from TINTOlib.fotomics import Fotomics
from TINTOlib.igtd import IGTD
from TINTOlib.refined import REFINED
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def flush_manifest(payload: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = manifest_path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_p, manifest_path)


aim_path = Path(aim.__file__).resolve(strict=True)
map_path = Path(mm.__file__).resolve(strict=True)
if not aim_path.is_relative_to(repo_root) or not map_path.is_relative_to(repo_root):
    raise RuntimeError(f"Module origin escaped {repo_root}: {aim_path}, {map_path}")
aim_sha_got = sha256_file(aim_path)
map_sha_got = sha256_file(map_path)
if aim_sha_got != expected_aim_sha:
    raise RuntimeError(f"AIM SHA mismatch in {mode}: {aim_sha_got} != {expected_aim_sha}")
if map_sha_got != expected_map_sha:
    raise RuntimeError(f"MappingMethod SHA mismatch in {mode}: {map_sha_got} != {expected_map_sha}")

# Accredit Pillow's resolved arial.ttf font file against pinned preflight SHA(s)
arial_font = ImageFont.truetype("arial.ttf", 10)
arial_path = Path(arial_font.path).resolve(strict=True)
arial_sha = sha256_file(arial_path)
allowed_shas = {s.strip() for s in allowed_arial_shas_raw.split(",") if s.strip()}
if allowed_shas and arial_sha not in allowed_shas:
    raise RuntimeError(f"HOLD_ARIAL_FONT_MISMATCH: Pillow resolved {arial_path} sha={arial_sha}, allowed={sorted(allowed_shas)}")

train_map = pd.read_csv(fixtures_dir / "synth_mapping_train_6x6.csv")
probe_map = pd.read_csv(fixtures_dir / "synth_mapping_probe_4x6.csv")
train_clu = pd.read_csv(fixtures_dir / "synth_clusters_train_18x6.csv")
bar_df = pd.read_csv(fixtures_dir / "synth_bar_regions_4x5.csv")
bie_df = pd.read_csv(fixtures_dir / "synth_bie_corr_8x5.csv")


def maybe_query(enc, kind: str):
    if mode != "candidate_queried":
        return
    if kind == "A1":
        _ = enc.coordinates_
        _ = enc.spatial_metadata_
    elif kind == "A2":
        _ = enc.entity_coordinates_
        _ = enc.get_entity_coordinates(include_padding=True, include_empty_channels=True)
        _ = enc.spatial_metadata_
    elif kind == "B":
        _ = enc.get_feature_regions()
        _ = enc.spatial_metadata_


def _build_refined_authenticated():
    coords_3x3 = np.array([(0, 0), (0, 2), (1, 0), (1, 1), (2, 1), (2, 2)], dtype=int)
    grid = np.full((3, 3), -1, dtype=int)
    for idx, (r, c) in enumerate(coords_3x3):
        grid[r, c] = idx
    m = REFINED(problem="unsupervised", transformer=None, format="both", zoom=2, n_processors=2)
    m.gene_names_MDS = list(range(6))
    m.coords_MDS = coords_3x3.copy()
    m.map_in_int_MDS = grid.copy()
    m._build_features_mapping(probe_map.drop(columns=["target"]).columns, coords_3x3.copy())
    m._fitted = True
    return m


specs = [
    ("tinto_legacy", "A1", True, lambda: TINTO(problem="classification", pixels=10, blur=False, zoom=2, format="both", random_seed=1), train_map, probe_map),
    ("tinto_clip_blur", "A1", True, lambda: TINTO(problem="classification", pixels=10, blur=True, distance=1, steps=2, option="mean", zoom=1, format="both", png_clip=(True if mode == "base" else "auto"), random_seed=1), train_map, probe_map),
    ("igtd_rect", "A1", True, lambda: IGTD(problem="unsupervised", scale=[2, 3], fea_dist_method="Euclidean", max_step=15, val_step=50, zoom=2, format="both", random_seed=1), train_map.iloc[:, :5], probe_map.iloc[:, :5]),
    ("refined_transform_only", "A1", False, _build_refined_authenticated, None, probe_map.drop(columns=["target"])),
    ("di_rev", "A1", True, lambda: DeepInsight(image_dim=2, problem="unsupervised", algorithm_rd="PCA", group_method="rev", relocate=False, zoom=2, format="both", random_seed=1), train_map.drop(columns=["target"]), probe_map.drop(columns=["target"])),
    ("fotomics_avg", "A1", True, lambda: Fotomics(image_dim=3, problem="regression", group_method="avg", relocate=True, zoom=1, format="both", random_seed=1), train_map, probe_map),
    ("clusters_kmedoids", "A2", True, lambda: Clusters(problem="classification", algorithm="kmedoids", n_clusters=3, random_seed=1, format="both", npy_dtype="float64"), train_clu, train_clu.iloc[:4]),
    ("clusters_mix_rgb", "A2", True, lambda: Clusters(problem="classification", algorithm="mixMethod", ensamMethod=["kmeans", "kmedoids"], n_clusters=3, random_seed=1, format="both", npy_dtype="float64"), train_clu, train_clu.iloc[:4]),
    ("bar_clip", "B", True, lambda: BarGraph(problem="classification", pixel_width=2, gap=1, zoom=2, format="both", clip_bars=True), bar_df, bar_df),
    ("dm_zoom2", "B", True, lambda: DistanceMatrix(problem="classification", zoom=2, format="both"), bar_df, bar_df),
    ("comb_clip", "B", True, lambda: Combination(problem="classification", zoom=2, format="both", clip_bars=True), bar_df, bar_df),
    ("cbie_32", "B", True, lambda: BIE(problem="classification", precision=32, zoom=2, correlated=True, format="both"), bie_df, bie_df.iloc[:4]),
    ("supertml_ef", "B", True, lambda: SuperTML(problem="unsupervised", pixels=96, feature_importance=False, font_size=10, format="both"), train_map.drop(columns=["target"]), probe_map.drop(columns=["target"]).iloc[:2]),
]

payload = {
    "schema_version": 2,
    "mode": mode,
    "status": "IN_PROGRESS",
    "aim_sha": aim_sha_got,
    "map_sha": map_sha_got,
    "arial_font_resolved": {"path": str(arial_path), "bytes": arial_path.stat().st_size, "sha256": arial_sha},
    "specs_planned": len(specs),
    "specs_attempted": 0,
    "specs_completed": 0,
    "specs_count": 0,
    "spec_errors": {},
    "cases": {},
}
flush_manifest(payload)

try:
    for slug, kind, do_fit, factory, df_fit, df_tr in specs:
        payload["specs_attempted"] += 1
        try:
            enc = factory()
            if do_fit:
                enc.fit(df_fit)
            maybe_query(enc, kind)
            sub = out_root / slug
            if not do_fit:
                with patch.object(enc, "_fitAlg", side_effect=AssertionError("MPI fit forbidden in REFINED parity")):
                    enc.transform(df_tr, str(sub))
            else:
                enc.transform(df_tr, str(sub))
            maybe_query(enc, kind)
            rec = {}
            for p in sorted(sub.rglob("*")):
                if p.is_file():
                    rel = str(p.relative_to(sub))
                    entry = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
                    if p.suffix == ".png":
                        with Image.open(p) as im:
                            arr = np.array(im)
                        entry["png_shape"] = list(arr.shape)
                        entry["png_dtype"] = str(arr.dtype)
                        entry["png_pixels_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
                    elif p.suffix == ".npy":
                        arr = np.load(p, allow_pickle=False)
                        entry["npy_shape"] = list(arr.shape)
                        entry["npy_dtype"] = str(arr.dtype)
                        entry["npy_values_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
                    if slug == "fotomics_avg" and p.suffix in (".png", ".npy"):
                        # Same array as above, with dtype and shape in the digest (DIFT-C16 format).
                        head = f"{arr.dtype}|{arr.shape}|".encode("ascii")
                        entry["content_sha256"] = hashlib.sha256(head + np.ascontiguousarray(arr).tobytes()).hexdigest()
                    rec[rel] = entry
            payload["cases"][slug] = rec
            payload["specs_completed"] += 1
            payload["specs_count"] = payload["specs_completed"]
            flush_manifest(payload)
        except BaseException as exc:
            payload["spec_errors"][slug] = f"{type(exc).__name__}: {exc}"
            payload["status"] = "FAILED"
            flush_manifest(payload)
            raise
    payload["status"] = "COMPLETED"
finally:
    if payload["status"] == "IN_PROGRESS":
        payload["status"] = "INTERRUPTED"
    flush_manifest(payload)
'''


# DI-FT-RELOCATE-FIX-01 (Option B): fotomics_avg is the only COORD-T12 spec whose layout changed.
# For the nine files that encode the layout the reference is the DIFT-C16 evidence instead of BASE
# ("content_sha256" covers dtype|shape|bytes). BASE itself must still match the historical COORD-T12
# records, whose "*_values/pixels_sha256" digests cover the bytes alone and are not interchangeable.
_T12_OPTION_B_SPEC = "fotomics_avg"
_T12_OPTION_B_ORACLE = {
    "amendment": "DI-FT-RELOCATE-FIX-01 Option B",
    "authority": "DIFT-C16_evidence.json",
    "authority_sha256": "4e049228099169872a6f3c0deab9829f27aa5ee5e8f6fb7644d3b837a426365c",
    "authority_run_id": "TINTO_DI_FT_RELOCATE_FIX_01_GO_20261208_01",
    "historical_base_reference": "COORD-T12_parity_evidence.json",
    "historical_base_reference_sha256": "3a800dbfb0c218957a6e0950406ef42a8984e471583bed780897ad88ba3bec93",
}
_T12_OPTION_B_FIXTURE_SHA256 = {
    "synth_mapping_train_6x6.csv": "def0a4d1660f252dcd47dc004d71ee39ae6388edfbbe3c6f319dea4c14d33473",
    "synth_mapping_probe_4x6.csv": "5de66b5f3a5654b7917aef1138d3c38e1671b11ef9cde7fb515f2e94f9dac08e",
}
_T12_OPTION_B_PROFILE = {
    # Prospective validation profile (CPython 3.14.11); the DIFT-C16 authority was recorded on 3.14.10.
    "python": "3.14.11",
    "system": "Darwin",
    "machine": "arm64",
    "numpy": "2.5.5",
    "pandas": "2.3.3",
    "scipy": "1.18.1",
    "scikit-learn": "1.9.1",
    "matplotlib": "3.11.2",
    "pillow": "12.3.0",
}
_T12_OPTION_B_EXPECTED = {
    "features_positions.csv": {"sha256": "ce4244546c65bcef9ff047e9455d988829fe98017294a460a1f1fc58b176f3bb"},
    "npy/images/000000.npy": {
        "npy_shape": [3, 3],
        "npy_dtype": "float64",
        "content_sha256": "141292d1690b0af7b90f1133327f71639229b15f7ab2f83435048c8db9240db3",
        "sha256": "065cd136e224e9f9eb5c01e000ea8e7179f6d94c4730e6669e5433f7d7d7be8e",
    },
    "npy/images/000001.npy": {
        "npy_shape": [3, 3],
        "npy_dtype": "float64",
        "content_sha256": "e77d509cfc360046e0b205a2ac96eec866b3d52de025fa957244c84a9d58e5aa",
        "sha256": "80886e121f4ec5c6f334f91b769cc6d4be0ae66f80a5ce29c7fa4fc24ad7b80c",
    },
    "npy/images/000002.npy": {
        "npy_shape": [3, 3],
        "npy_dtype": "float64",
        "content_sha256": "4b1ffe0ebce0787ccec970846bb3548139519c427ae0d06f01584bec39b0c0e6",
        "sha256": "c01ccb782d4484fc95df5d300e36acd5eb2af97f0b7151ad2371615be06eb436",
    },
    "npy/images/000003.npy": {
        "npy_shape": [3, 3],
        "npy_dtype": "float64",
        "content_sha256": "8f90f0b3b54642f99409b3be9805680678f93d070fc38c0d386166b53f1ed01f",
        "sha256": "9a042a090576a5746c9da10085678c859ecaa1b7240cc42224d1af3c1a61e8bb",
    },
    "png/images/000000.png": {
        "png_shape": [3, 3, 4],
        "png_dtype": "uint8",
        "content_sha256": "f48813c89331b34d283f9581da07bda0cf3dc597310829d55e1de1e70d5059d3",
    },
    "png/images/000001.png": {
        "png_shape": [3, 3, 4],
        "png_dtype": "uint8",
        "content_sha256": "08f3f33030b5e110965fe6ed0d0f9112b64cc04db3daa95fd97f3537c052d885",
    },
    "png/images/000002.png": {
        "png_shape": [3, 3, 4],
        "png_dtype": "uint8",
        "content_sha256": "ea4f6aaf97b1c04b90184675ca5d706964968e4f9b030c00f51b7d21eecd436a",
    },
    "png/images/000003.png": {
        "png_shape": [3, 3, 4],
        "png_dtype": "uint8",
        "content_sha256": "95a363775843721125185d5f4a5bd47ab2f3a44e4e44847aecaec234acf1233e",
    },
}
_T12_OPTION_B_BASE_REFERENCE = {
    "features_positions.csv": {"sha256": "988400b00fd84f7b93f1762bca96976cac8e3128b5aae311c19247abd7f62bcf"},
    "image_exports.csv": {"sha256": "3340c80f0db844fcf6ba4ea64484d51c3ae89457b6470225b00f6d7a22f26a23"},
    "npy/images/000000.npy": {
        "sha256": "0400634e04a58eed47f90d760a9e8f26b3854acfe59ad690241d0241f64e13d2",
        "npy_shape": [3, 3],
        "npy_dtype": "float64",
        "npy_values_sha256": "2e55eab5763f98507c7f298262a37cba838302f3af87b8ca0d2c5fdcaa05dc22",
        "content_sha256": "dcbf1e73f5a5e747f0aa1a3f6ba8c3913038660bdcb12777ca3be0ed6070f48a",
    },
    "npy/images/000001.npy": {
        "sha256": "32fee409dc5cf8233bf9db56fc41e029812209e8796bc7e02a0408bb00cc2464",
        "npy_shape": [3, 3],
        "npy_dtype": "float64",
        "npy_values_sha256": "4a9a16740a71fd302a740e42b60637256bcdca0a426049b369f2d93a4be05f28",
        "content_sha256": "79f2182cc76cfa3c4248f3b53b9e15ff19e01ae90423f646b87976a71e18108a",
    },
    "npy/images/000002.npy": {
        "sha256": "500610159579e51809d06e0110ae9b5a208d6da90d65cf7a590f2c24bb17ad67",
        "npy_shape": [3, 3],
        "npy_dtype": "float64",
        "npy_values_sha256": "a0cac235ff165115267e862bc491ba0739ef43984021c9f3afedcfef79919742",
        "content_sha256": "4e93959578b995215182f932ba8c1da3689d2c98d7a19383b91688f96c8dd212",
    },
    "npy/images/000003.npy": {
        "sha256": "ca91e99745e24ac899079bd125c3c3cbf2b109d9908274d1ef3affc72e020e6e",
        "npy_shape": [3, 3],
        "npy_dtype": "float64",
        "npy_values_sha256": "53f86a969d7f55e8f8ba5ec9857848568f153eb0720660b883b4f6dc798d0f95",
        "content_sha256": "3b0ee19e76ef901215d3b4ffeae5db0c1f664fed7cfec1c26214e9a16314c032",
    },
    "png/images/000000.png": {
        "png_shape": [3, 3, 4],
        "png_dtype": "uint8",
        "png_pixels_sha256": "1c226cd82aecc6863148503160d82ff08d78f06952ab3046bbfaedbbef2bc20d",
        "content_sha256": "e5821b338faf3264061b13ffdf1da1a07e9ef1116bb5d9497bc6f889edadc67e",
    },
    "png/images/000001.png": {
        "png_shape": [3, 3, 4],
        "png_dtype": "uint8",
        "png_pixels_sha256": "3c2b4ecad00a4ff63b5e673c664d55ed7cff853bd58c72da4a493e3a0d95d204",
        "content_sha256": "3f234585f3884d4e86860ed4be240e0169de9e54c7fa2bb7bbc7a3a1194a36eb",
    },
    "png/images/000002.png": {
        "png_shape": [3, 3, 4],
        "png_dtype": "uint8",
        "png_pixels_sha256": "d78cf73c66865e924bb2692ae58f87fe8e7d6f7c5dcc6361ef178a453209b76c",
        "content_sha256": "d44a2da87d7e9a048dca1cb2bab7907507e2071b81367773f989766e0354496f",
    },
    "png/images/000003.png": {
        "png_shape": [3, 3, 4],
        "png_dtype": "uint8",
        "png_pixels_sha256": "00c43ba1efcc81065f4114bdd0ddab0610662ff5f169a97ac366daaf8aac6581",
        "content_sha256": "e3a130b0c931e663c3663d40172afe1fd0922410b7fc476781829efcbf36846c",
    },
    "regression.csv": {"sha256": "0eabbc3f29b1701f9d7b1037f36af286b289809baa91cc78d13d92b2d12e950a"},
}


def _t12_option_b_binding_failures(fixtures_dir: Path) -> list:
    """The absolute Option B values hold only for these fixtures and this core profile."""
    import platform
    from importlib import metadata

    found = {"python": platform.python_version(), "system": platform.system(), "machine": platform.machine()}
    for dist in _T12_OPTION_B_PROFILE:
        if dist not in found:
            found[dist] = metadata.version(dist)
    failures = []
    if found != _T12_OPTION_B_PROFILE:
        failures.append({"kind": "option_b_profile_drift", "observed": found})
    shas = {name: _sha256_file(fixtures_dir / name) for name in _T12_OPTION_B_FIXTURE_SHA256}
    if shas != _T12_OPTION_B_FIXTURE_SHA256:
        failures.append({"kind": "option_b_fixture_drift", "observed": shas})
    return failures


# Collision problem of the fotomics_avg spec as recorded by the DIFT-C16 authority. It has two exact relevance
# ties, so canonical content order (RELOCATE-TIE) may keep another maximal feature than the historical layout.
_T12_OPTION_B_PROBLEM = {
    "dim": 3,
    "anchors": [[0, 1], [0, 0], [0, 0], [2, 1], [0, 1], [0, 2]],
    "relevance": [1.0321075129903994, 1.0321075129903994, 1.0321075129903994, 4.242422531681223,
                  1.0321075129903994, 1.0321075129903994],
    "cost": 2.0642150259807988,
}
_T12_POSITIONS_CSV_COLUMNS = ["feature", "row", "column"]


def _t12_log_scaled(train: pd.DataFrame, probe: pd.DataFrame) -> np.ndarray:
    """Restate the LogScaler recipe (the Fotomics default) from the TRAIN matrix, without the product class."""
    fit_values = np.asarray(train, dtype=np.float64)
    values = np.asarray(probe, dtype=np.float64)
    if not (np.isfinite(fit_values).all() and np.isfinite(values).all()):
        raise AssertionError("the LogScaler oracle is defined here for finite fixtures only")
    offset = np.abs(fit_values.min(axis=0))
    top = float(np.log(fit_values + offset + 1.0).max())
    if not top > 0.0:
        raise AssertionError("degenerate TRAIN matrix: the LogScaler global maximum is not positive")
    return np.clip(np.log(np.maximum(values + offset + 1.0, 1.0)) / top, 0.0, 1.0)


def _t12_cells(folder: Path) -> list:
    positions = pd.read_csv(folder / "features_positions.csv")
    return [(int(r), int(c)) for r, c in zip(positions["row"], positions["column"])]


def _t12_gray(array, low: float, high: float):
    return matplotlib.colormaps["gray"](matplotlib.colors.Normalize(vmin=low, vmax=high)(array), bytes=True)


def _t12_option_b_tie_failures(fixtures_dir: Path, base_dir: Path, cand_dir: Path) -> list:
    """Admissible-optimum check for fotomics_avg when its files differ from the historical Option B files."""
    problem = _T12_OPTION_B_PROBLEM
    dim, anchors, weights = problem["dim"], [tuple(a) for a in problem["anchors"]], problem["relevance"]
    failures = []

    def need(criterion, ok):
        if not ok:
            failures.append({"spec": _T12_OPTION_B_SPEC, "kind": "option_b_tie_check", "criterion": criterion})

    train = pd.read_csv(fixtures_dir / "synth_mapping_train_6x6.csv")
    probe = pd.read_csv(fixtures_dir / "synth_mapping_probe_4x6.csv")
    common = dict(image_dim=dim, problem="regression", group_method="avg", zoom=1, format="both", random_seed=1)
    anchor_model = Fotomics(relocate=None, **common)
    anchor_model.fit(train)
    need("initial_anchors", [tuple(int(v) for v in row)
                             for row in np.asarray(anchor_model._features_positions)] == anchors)
    active_model = Fotomics(relocate=True, **common)
    active_model.fit(train)
    relevance = np.asarray(active_model._features_relevance, dtype=np.float64).ravel()
    need("relevance", relevance.shape == (len(weights),)
         and bool(np.allclose(relevance, weights, rtol=1e-12, atol=0.0)))
    need("default_transformer", type(active_model.transformer).__name__ == "LogScaler")

    cells = _t12_cells(cand_dir)
    if not (len(cells) == len(anchors) and len(set(cells)) == len(cells)
            and all(0 <= r < dim and 0 <= c < dim for r, c in cells)):
        need("layout_injective_in_grid", False)
        return failures
    occupied = set(anchors)
    for pixel in sorted(occupied):
        members = [i for i, a in enumerate(anchors) if a == pixel]
        stayed = [i for i in members if cells[i] == pixel]
        need(f"one_maximal_keeper_{pixel}", len(stayed) == 1 and weights[stayed[0]] == max(weights[i] for i in members))
    need("moved_features_go_to_free_pixels",
         all(cell == anchor or cell not in occupied for anchor, cell in zip(anchors, cells)))

    keepers = {}
    for index, anchor in enumerate(anchors):
        if anchor not in keepers or weights[index] > weights[keepers[anchor]]:
            keepers[anchor] = index
    losers = [i for i in range(len(anchors)) if i not in keepers.values()]
    free = [(r, c) for r in range(dim) for c in range(dim) if (r, c) not in occupied]
    optimum = min(sum(weights[i] * (abs(anchors[i][0] - free[j][0]) + abs(anchors[i][1] - free[j][1]))
                      for i, j in zip(losers, chosen))
                  for chosen in itertools.permutations(range(len(free)), len(losers)))
    cost = sum(w * (abs(a[0] - c[0]) + abs(a[1] - c[1])) for a, c, w in zip(anchors, cells, weights))
    need("cost_is_independent_optimum", math.isclose(cost, optimum, rel_tol=1e-12, abs_tol=1e-12))
    need("cost_is_historical_optimum", math.isclose(cost, problem["cost"], rel_tol=1e-12, abs_tol=1e-12))

    mine = pd.read_csv(cand_dir / "features_positions.csv")
    theirs = pd.read_csv(base_dir / "features_positions.csv")
    exact_columns = (list(mine.columns) == _T12_POSITIONS_CSV_COLUMNS
                     and list(theirs.columns) == _T12_POSITIONS_CSV_COLUMNS)
    need("positions_csv_columns", exact_columns)
    if not exact_columns:
        return failures
    need("positions_feature_roster",
         mine["feature"].tolist() == list(train.drop(columns=["target"]).columns))
    # row and column are the layout under adjudication; every other field must match BASE.
    need("layout_independent_positions_columns", mine[["feature"]].equals(theirs[["feature"]]))
    for name in ("image_exports.csv", "regression.csv"):
        need(f"bytes_equal_to_base:{name}", (cand_dir / name).read_bytes() == (base_dir / name).read_bytes())

    scaled = _t12_log_scaled(train.drop(columns=["target"]), probe.drop(columns=["target"]))
    manifest = pd.read_csv(cand_dir / "image_exports.csv")
    need("sample_count", len(manifest) == len(scaled))
    for sample, npy_rel, png_rel in zip(scaled, manifest["npy"], manifest["png"]):
        expected = np.zeros((dim, dim), dtype=np.float64)
        for feature, (r, c) in enumerate(cells):
            expected[r, c] = sample[feature]
        array = np.load(cand_dir / npy_rel, allow_pickle=False)
        need(f"raster:{npy_rel}", str(array.dtype) == "float64" and array.shape == (dim, dim)
             and bool(np.allclose(array, expected, rtol=0.0, atol=1e-12)))
        with Image.open(cand_dir / png_rel) as image:
            pixels = np.asarray(image)
        need(f"render:{png_rel}",
             bool(np.array_equal(pixels, _t12_gray(array, float(array.min()), float(array.max())))))
    return failures


def _t12_igtd_intensity_failures(fixtures_dir: Path, base_dir: Path, cand_dir: Path) -> list:
    """Independent oracle for igtd_rect, whose intensities differ from BASE by design (IGTD-INTENSITY).

    BASE scales each transformed batch by its own minimum and maximum, so its values depend on the cohort
    being transformed. The candidate scales with the global minimum and maximum of the post-transformer TRAIN
    matrix and keeps the PNG on the fixed (0, 255) range. Layout and CSV files are still compared with BASE.
    """
    failures = []

    def need(criterion, ok):
        if not ok:
            failures.append({"spec": "igtd_rect", "kind": "igtd_intensity_check", "criterion": criterion})

    train = pd.read_csv(fixtures_dir / "synth_mapping_train_6x6.csv").iloc[:, :5]
    probe = pd.read_csv(fixtures_dir / "synth_mapping_probe_4x6.csv").iloc[:, :5]
    scaler = MinMaxScaler().fit(train)
    train_scaled = np.asarray(scaler.transform(train), dtype=np.float64)
    probe_scaled = np.asarray(scaler.transform(probe), dtype=np.float64)
    train_bounds = (float(train_scaled.min()), float(train_scaled.max()))
    batch_bounds = (float(probe_scaled.min()), float(probe_scaled.max()))
    cells = _t12_cells(cand_dir)
    if not (len(cells) == 5 and len(set(cells)) == 5 and all(0 <= r < 2 and 0 <= c < 3 for r, c in cells)):
        need("layout_injective_in_grid", False)
        return failures

    def raster(sample, bounds):
        low, high = bounds
        matrix = np.full((2, 3), 255.0, dtype=np.float64)
        for feature, (r, c) in enumerate(cells):
            matrix[r, c] = 255.0 - (sample[feature] - low) / (high - low) * 255.0
        return np.repeat(np.repeat(matrix, 2, axis=0), 2, axis=1)

    manifest = pd.read_csv(cand_dir / "image_exports.csv")
    need("sample_count", len(manifest) == len(probe_scaled))
    for sample, npy_rel, png_rel in zip(probe_scaled, manifest["npy"], manifest["png"]):
        array = np.load(cand_dir / npy_rel, allow_pickle=False)
        need(f"candidate_train_bounds:{npy_rel}", str(array.dtype) == "float64" and array.shape == (4, 6)
             and bool(np.allclose(array, raster(sample, train_bounds), rtol=0.0, atol=1e-9)))
        base_array = np.load(base_dir / npy_rel, allow_pickle=False)
        need(f"base_batch_bounds:{npy_rel}", base_array.shape == (4, 6)
             and bool(np.allclose(base_array, raster(sample, batch_bounds), rtol=0.0, atol=1e-9)))
        with Image.open(cand_dir / png_rel) as image:
            pixels = np.asarray(image)
        need(f"candidate_fixed_range_png:{png_rel}",
             array.shape == (4, 6) and bool(np.array_equal(pixels, _t12_gray(np.clip(array, 0.0, 255.0), 0.0, 255.0))))
    return failures


class TestCoordApi01(unittest.TestCase):
    """Focused COORD-API-01 prospective verification suite (12 isolated test groups)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tintolib_coord01_")
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _assert_mapping_schema(self, df: pd.DataFrame, meta: dict, d: int, h: int, w: int, z: int):
        self.assertEqual(tuple(df.columns), MAPPING_COORDINATES_COLUMNS)
        self.assertEqual(len(df), d)
        self.assertEqual(df["feature_index"].tolist(), list(range(d)))
        self.assertEqual(df["row"].dtype, np.int64)
        self.assertEqual(df["column"].dtype, np.int64)
        self.assertTrue(((df["row"] >= 0) & (df["row"] < h)).all())
        self.assertTrue(((df["column"] >= 0) & (df["column"] < w)).all())
        self.assertTrue(((df["row_end"] - df["row_start"]) == z).all())
        self.assertTrue(((df["col_end"] - df["col_start"]) == z).all())
        self.assertEqual(meta["schema_version"], 1)
        self.assertEqual(meta["logical_shape"], (h, w))
        self.assertEqual(meta["exported_shape"], (h * z, w * z))
        self.assertEqual(meta["n_anchor_pixels"] + meta["n_non_anchor_pixels"], h * w)
        self.assertIs(meta["invertibility_guaranteed"], False)
        self.assertIs(meta["causal_attribution_guaranteed"], False)
        self.assertNotIn("invertible", meta)

    # ------------------------------------------------------------------
    # COORD-T01 (Phase 1: TINTO)
    # ------------------------------------------------------------------
    def test_coord_api_t01_tinto_orientation_blur_zoom_and_collisions(self):
        train_df = _load_fixture_df("synth_mapping_train_6x6.csv")
        probe_df = _load_fixture_df("synth_mapping_probe_4x6.csv")

        # 1. submatrix=True, blur=False, zoom=2, png_clip='auto'
        m1 = TINTO(problem="classification", pixels=12, blur=False, submatrix=True, zoom=2, format="both", png_clip="auto", random_seed=1, relocate=None)
        m1.fit(train_df)
        coords = m1.coordinates_
        meta = m1.spatial_metadata_
        self._assert_mapping_schema(coords, meta, d=6, h=12, w=12, z=2)
        self.assertFalse(meta["blur_requested"])
        self.assertFalse(meta["blur_active"])
        self.assertIsNone(meta["blur_radius_logical"])

        out1 = self.root / "t01_subm_noblur"
        m1.transform(probe_df, str(out1))
        man1 = pd.read_csv(out1 / "image_exports.csv")
        scaled_probe = m1.transformer.transform(probe_df.drop(columns=["target"]))
        npy0 = np.load(out1 / man1.iloc[0]["npy"])
        png0 = _decode_png(out1 / man1.iloc[0]["png"])
        self.assertEqual(npy0.shape, (24, 24))
        self.assertEqual(png0.shape[:2], (24, 24))
        for _, rec in coords.iterrows():
            block = npy0[rec["row_start"]:rec["row_end"], rec["col_start"]:rec["col_end"]]
            if rec["collision_group_size"] == 1:
                self.assertEqual(rec["anchor_semantics"], "exact_pixel")
                np.testing.assert_allclose(block, scaled_probe[0, rec["feature_index"]], atol=1e-12)

        # 2. Forced collisions (pixels=2 on 6 features): last-write-wins oracle
        m2 = TINTO(problem="unsupervised", pixels=2, blur=False, submatrix=True, zoom=1, format="npy", random_seed=1, relocate=None)
        m2.fit(train_df.drop(columns=["target"]))
        c2 = m2.coordinates_
        meta2 = m2.spatial_metadata_
        self.assertTrue(meta2["has_anchor_collisions"])
        self.assertEqual(meta2["collision_rule"], "last_write_wins")
        out2 = self.root / "t01_collisions"
        m2.transform(probe_df.drop(columns=["target"]), str(out2))
        npy_col = np.load(out2 / "images" / "000000.npy")
        sp2 = m2.transformer.transform(probe_df.drop(columns=["target"]))
        for (r, c), grp in c2.groupby(["row", "column"]):
            last_idx = int(grp["feature_index"].max())
            self.assertAlmostEqual(float(npy_col[r, c]), float(sp2[0, last_idx]), places=12)
            if len(grp) > 1:
                self.assertTrue((grp["anchor_semantics"] == "shared_pixel_last_write").all())

        # 3. submatrix=True, blur=True (mean & maximum)
        for opt, expected_rule in (("mean", "blur_mean"), ("maximum", "blur_maximum")):
            mb = TINTO(problem="classification", pixels=12, blur=True, submatrix=True, distance=1, steps=2, option=opt, zoom=1, format="npy", random_seed=1, relocate=None)
            mb.fit(train_df)
            cb = mb.coordinates_
            metab = mb.spatial_metadata_
            self.assertTrue(metab["blur_requested"])
            self.assertTrue(metab["blur_active"])
            self.assertEqual(metab["blur_mode"], "submatrix")
            self.assertEqual(metab["blur_radius_logical"], 2)
            self.assertIs(type(metab["blur_radius_logical"]), int)
            self.assertEqual(metab["collision_rule"], expected_rule)
            self.assertTrue((cb["anchor_semantics"] == "blur_anchor").all())
            outb = self.root / f"t01_blur_{opt}"
            mb.transform(probe_df.iloc[:1], str(outb))
            arrb = np.load(outb / "00" / "000000.npy")
            self.assertGreater(int(np.count_nonzero(arrb)), metab["n_anchor_pixels"])

        # 4. submatrix=False, blur=False, train_m=True (transposed orientation oracle)
        m4 = TINTO(problem="classification", pixels=12, blur=False, submatrix=False, train_m=True, zoom=1, format="npy", random_seed=1, relocate=None)
        m4.fit(train_df)
        c4 = m4.coordinates_
        out4 = self.root / "t01_nosubm"
        m4.transform(probe_df.iloc[:2], str(out4))
        sp4 = m4.transformer.transform(probe_df.iloc[:2].drop(columns=["target"]))
        npy4 = np.load(out4 / "00" / "000000.npy")
        for (r, c), grp in c4.groupby(["row", "column"]):
            last_idx = int(grp["feature_index"].max())
            self.assertAlmostEqual(float(npy4[r, c]), float(sp4[0, last_idx]), places=12)

        # Post-fit mutation of submatrix, effective matrix m shape, or malformed _features_mapping must fail descriptively (R1-F02)
        m4.submatrix = True
        with self.assertRaises(RuntimeError):
            _ = m4.coordinates_
        m4.submatrix = False

        orig_m = m1.m.copy()
        m1.m = np.zeros((5, 5))
        with self.assertRaises(RuntimeError):
            _ = m1.coordinates_
        m1.m = orig_m

        orig_fmap = m1._features_mapping.copy()
        m1._features_mapping = orig_fmap.drop(columns=["row"])
        with self.assertRaises(RuntimeError):
            _ = m1.coordinates_
        # R2-F01: ambiguous duplicate required column ('row') and corrupt pixels/zoom -> descriptive RuntimeError
        m1._features_mapping = pd.concat([orig_fmap, orig_fmap[["row"]]], axis=1)
        with self.assertRaises(RuntimeError):
            _ = m1.coordinates_
        m1._features_mapping = orig_fmap

        orig_pixels = m1.pixels
        m1.pixels = 0
        with self.assertRaises(RuntimeError):
            _ = m1.coordinates_
        m1.pixels = orig_pixels

        orig_zoom = m1.zoom
        m1.zoom = 0
        with self.assertRaises(RuntimeError):
            _ = m1.coordinates_
        m1.zoom = orig_zoom

    # ------------------------------------------------------------------
    # COORD-T02 (Phase 1: IGTD rectangular & square)
    # ------------------------------------------------------------------
    def test_coord_api_t02_igtd_permutation_rectangular_padding_and_zoom(self):
        train_df = _load_fixture_df("synth_mapping_train_6x6.csv")
        probe_df = _load_fixture_df("synth_mapping_probe_4x6.csv")

        # Rectangular scale=[2, 3] with 5 features -> 1 trailing padding pixel at (1, 2)
        tr_5 = train_df.iloc[:, :5]
        pr_5 = probe_df.iloc[:, :5]
        m_rect = IGTD(
            problem="unsupervised",
            scale=[2, 3],
            fea_dist_method="Euclidean",
            error="squared",
            max_step=15,
            val_step=50,
            zoom=2,
            format="both",
            random_seed=1,
        )
        m_rect.fit(tr_5)
        coords = m_rect.coordinates_
        meta = m_rect.spatial_metadata_
        self._assert_mapping_schema(coords, meta, d=5, h=2, w=3, z=2)
        self.assertEqual(meta["n_anchor_pixels"], 5)
        self.assertEqual(meta["n_non_anchor_pixels"], 1)
        self.assertFalse(meta["has_anchor_collisions"])
        self.assertTrue((coords["anchor_semantics"] == "exact_pixel").all())

        out_rect = self.root / "t02_igtd_rect"
        m_rect.transform(pr_5, str(out_rect))
        man = pd.read_csv(out_rect / "image_exports.csv")

        # Independent IGTD inductive TRAIN-bounds inversion oracle (Phase I)
        train_scaled = m_rect.transformer.transform(tr_5)
        train_lo = float(train_scaled.min())
        train_hi = float(train_scaled.max())
        self.assertEqual(m_rect.intensity_bounds_, (train_lo, train_hi))
        scaled = m_rect.transformer.transform(pr_5)
        perm = m_rect.index[m_rect.min_id, :].astype(int)
        data_2 = scaled[:, perm]
        expected_255 = 255.0 - (data_2 - train_lo) / (train_hi - train_lo) * 255.0
        inv_pos = np.argsort(perm)

        npy1 = np.load(out_rect / man.iloc[1]["npy"])
        png1 = _decode_png(out_rect / man.iloc[1]["png"])
        self.assertEqual(npy1.shape, (4, 6))
        self.assertEqual(png1.shape[:2], (4, 6))
        for _, rec in coords.iterrows():
            fidx = int(rec["feature_index"])
            slot = int(inv_pos[fidx])
            block = npy1[rec["row_start"]:rec["row_end"], rec["col_start"]:rec["col_end"]]
            np.testing.assert_allclose(block, expected_255[1, slot], atol=1e-12)
        # Trailing padding cell (1, 2) -> rows [2:4], cols [4:6] is 255.0 and NOT in coordinates_
        pad_block = npy1[2:4, 4:6]
        np.testing.assert_allclose(pad_block, 255.0, atol=1e-12)
        self.assertFalse(((coords["row"] == 1) & (coords["column"] == 2)).any())

        # Square scale=[3, 3] with 6 features -> 3 trailing padding pixels
        m_sq = IGTD(
            problem="regression",
            scale=[3, 3],
            fea_dist_method="Euclidean",
            error="abs",
            max_step=15,
            val_step=50,
            zoom=1,
            format="npy",
            random_seed=1,
        )
        m_sq.fit(train_df)
        c_sq = m_sq.coordinates_
        meta_sq = m_sq.spatial_metadata_
        self._assert_mapping_schema(c_sq, meta_sq, d=6, h=3, w=3, z=1)
        self.assertEqual(meta_sq["n_non_anchor_pixels"], 3)

        # R1-F02: altering self.coordinate (keeping valid shape!), omitting coordinate, or invalid min_id -> RuntimeError
        orig_coord = (m_rect.coordinate[0].copy(), m_rect.coordinate[1].copy())
        swapped_r = orig_coord[0].copy()
        swapped_c = orig_coord[1].copy()
        swapped_r[0], swapped_r[1] = swapped_r[1], swapped_r[0]
        swapped_c[0], swapped_c[1] = swapped_c[1], swapped_c[0]
        m_rect.coordinate = (swapped_r, swapped_c)
        with self.assertRaises(RuntimeError):
            _ = m_rect.coordinates_
        m_rect.coordinate = None
        with self.assertRaises(RuntimeError):
            _ = m_rect.coordinates_
        # R2-F01: exact same values in outer list or dtype=object arrays are NOT valid data_i[coord] indices -> RuntimeError
        m_rect.coordinate = [orig_coord[0].copy(), orig_coord[1].copy()]
        with self.assertRaises(RuntimeError):
            _ = m_rect.coordinates_
        m_rect.coordinate = (
            np.array(orig_coord[0].tolist(), dtype=object),
            np.array(orig_coord[1].tolist(), dtype=object),
        )
        with self.assertRaises(RuntimeError):
            _ = m_rect.coordinates_
        m_rect.coordinate = orig_coord

        orig_min_id = m_rect.min_id
        for bad_min_id in (-1, 0.0, True):
            m_rect.min_id = bad_min_id
            with self.assertRaises(RuntimeError):
                _ = m_rect.coordinates_
        m_rect.min_id = orig_min_id

    # ------------------------------------------------------------------
    # COORD-T03 (Phase 1: REFINED transform-only, NO MPI)
    # ------------------------------------------------------------------
    def test_coord_api_t03_refined_transform_only_authenticated_state_no_mpi(self):
        probe_df = _load_fixture_df("synth_mapping_probe_4x6.csv").drop(columns=["target"])
        # Non-trivial 3x3 layout with 3 arbitrary -1 padding cells at (0,1), (1,2), (2,0)
        coords_3x3 = np.array([(0, 0), (0, 2), (1, 0), (1, 1), (2, 1), (2, 2)], dtype=int)
        grid = np.full((3, 3), -1, dtype=int)
        for idx, (r, c) in enumerate(coords_3x3):
            grid[r, c] = idx

        for zoom in (1, 2):
            m = REFINED(
                problem="unsupervised",
                transformer=None,
                format="both",
                zoom=zoom,
                n_processors=2,
            )
            m.gene_names_MDS = list(range(6))
            m.coords_MDS = coords_3x3.copy()
            m.map_in_int_MDS = grid.copy()
            m._build_features_mapping(probe_df.columns, coords_3x3.copy())
            m._fitted = True

            c_df = m.coordinates_
            meta = m.spatial_metadata_
            self._assert_mapping_schema(c_df, meta, d=6, h=3, w=3, z=zoom)
            self.assertEqual(meta["n_non_anchor_pixels"], 3)
            self.assertFalse(meta["has_anchor_collisions"])

            out_dir = self.root / f"t03_refined_z{zoom}"
            with patch.object(m, "_fitAlg", side_effect=AssertionError("MPI fit forbidden")):
                m.transform(probe_df, str(out_dir))
            man = pd.read_csv(out_dir / "image_exports.csv")
            # Row 1 has f0 == 0.00 (legitimate zero) while 3 padding cells are also 0.0
            npy1 = np.load(out_dir / man.iloc[1]["npy"])
            png1 = _decode_png(out_dir / man.iloc[1]["png"])
            self.assertEqual(npy1.shape, (3 * zoom, 3 * zoom))
            self.assertEqual(png1.shape[:2], (3 * zoom, 3 * zoom))
            for _, rec in c_df.iterrows():
                block = npy1[rec["row_start"]:rec["row_end"], rec["col_start"]:rec["col_end"]]
                np.testing.assert_allclose(block, float(probe_df.iloc[1, rec["feature_index"]]), atol=1e-12)
            for pr, pc in ((0, 1), (1, 2), (2, 0)):
                pad_blk = npy1[pr * zoom:(pr + 1) * zoom, pc * zoom:(pc + 1) * zoom]
                np.testing.assert_allclose(pad_blk, 0.0, atol=1e-12)
            if zoom == 2:
                # R1-F02: duplicate coords_MDS must be rejected on query
                orig_coords = m.coords_MDS.copy()
                bad_coords = orig_coords.copy()
                bad_coords[1] = bad_coords[0]
                m.coords_MDS = bad_coords
                with self.assertRaises(RuntimeError):
                    _ = m.coordinates_
                m.coords_MDS = orig_coords

    # ------------------------------------------------------------------
    # COORD-T04 (Phase 1: DeepInsight & Fotomics)
    # ------------------------------------------------------------------
    def test_coord_api_t04_deepinsight_and_fotomics_avg_rev_relocate_kpca(self):
        train_df = _load_fixture_df("synth_mapping_train_6x6.csv")
        probe_df = _load_fixture_df("synth_mapping_probe_4x6.csv")
        tr_u = train_df.drop(columns=["target"])
        pr_u = probe_df.drop(columns=["target"])

        # A. DeepInsight forced collisions (image_dim=2 on 6 features) under 'avg' and 'rev'
        for gm, expected_sem in ((constants.avg_option, "shared_pixel_avg"), (constants.relevance_option, "shared_pixel_rev")):
            di = DeepInsight(
                image_dim=2,
                problem="unsupervised",
                algorithm_rd=constants.pca_algorithm,
                group_method=gm,
                relocate=False,
                zoom=2,
                format="both",
                random_seed=1,
            )
            di.fit(tr_u)
            cdf = di.coordinates_
            meta = di.spatial_metadata_
            self._assert_mapping_schema(cdf, meta, d=6, h=2, w=2, z=2)
            self.assertTrue(meta["has_anchor_collisions"])
            self.assertEqual(meta["collision_rule"], gm)

            out_di = self.root / f"t04_di_{gm}"
            di.transform(pr_u.iloc[:2], str(out_di))
            man = pd.read_csv(out_di / "image_exports.csv")
            npy0 = np.load(out_di / man.iloc[0]["npy"])
            scaled = di.transformer.transform(pr_u.iloc[:2])

            # Independent analytical pixel aggregation oracle
            for (r, c), grp in cdf.groupby(["row", "column"]):
                fidxs = grp["feature_index"].tolist()
                if len(fidxs) > 1:
                    self.assertTrue((grp["anchor_semantics"] == expected_sem).all())
                if gm == constants.avg_option:
                    expected_val = float(np.mean(scaled[0, fidxs]))
                else:
                    revs = di._features_relevance[fidxs, 0]
                    expected_val = float(np.sum(scaled[0, fidxs] * revs) / np.sum(revs))
                blk = npy0[r * 2:(r + 1) * 2, c * 2:(c + 1) * 2]
                np.testing.assert_allclose(blk, expected_val, atol=1e-12)

        # B. DeepInsight relocate=True (PCA) + KPCA allowed combination
        di_rel = DeepInsight(image_dim=4, problem="unsupervised", algorithm_rd="PCA", relocate=True, format="npy", random_seed=1)
        di_rel.fit(tr_u)
        self._assert_mapping_schema(di_rel.coordinates_, di_rel.spatial_metadata_, d=6, h=4, w=4, z=1)
        self.assertFalse(di_rel.spatial_metadata_["has_anchor_collisions"])

        di_kpca = DeepInsight(image_dim=4, problem="unsupervised", algorithm_rd="KPCA", relocate=False, group_method="avg", format="npy", random_seed=1)
        di_kpca.fit(tr_u)
        self._assert_mapping_schema(di_kpca.coordinates_, di_kpca.spatial_metadata_, d=6, h=4, w=4, z=1)

        # C. Fotomics (default LogScaler) avg, rev, and relocate=True
        for gm in (constants.avg_option, constants.relevance_option):
            fot = Fotomics(image_dim=2, problem="regression", group_method=gm, relocate=False, zoom=1, format="both", random_seed=1)
            fot.fit(train_df)
            fc = fot.coordinates_
            fm = fot.spatial_metadata_
            self._assert_mapping_schema(fc, fm, d=6, h=2, w=2, z=1)
            self.assertTrue(fm["has_anchor_collisions"])
            out_f = self.root / f"t04_fot_{gm}"
            fot.transform(probe_df.iloc[:1], str(out_f))
            man_f = pd.read_csv(out_f / "image_exports.csv")
            npy_f = np.load(out_f / man_f.iloc[0]["npy"])
            probe_f = probe_df.iloc[:1].drop(columns=["target"])
            scaled_f_raw = fot.transformer.transform(probe_f)
            if isinstance(scaled_f_raw, pd.DataFrame):
                self.assertEqual(list(scaled_f_raw.columns), list(probe_f.columns))
            scaled_f = np.asarray(scaled_f_raw, dtype=np.float64)
            self.assertEqual(scaled_f.shape, (1, 6))
            for (r, c), grp in fc.groupby(["row", "column"]):
                fidxs = grp["feature_index"].tolist()
                if gm == constants.avg_option:
                    exp_v = float(np.mean(scaled_f[0, fidxs]))
                else:
                    revs = fot._features_relevance[fidxs, 0]
                    exp_v = float(np.sum(scaled_f[0, fidxs] * revs) / np.sum(revs))
                self.assertAlmostEqual(float(npy_f[r, c]), exp_v, places=12)

        fot_rel = Fotomics(image_dim=4, problem="classification", relocate=True, format="npy", random_seed=1)
        fot_rel.fit(train_df)
        self._assert_mapping_schema(fot_rel.coordinates_, fot_rel.spatial_metadata_, d=6, h=4, w=4, z=1)
        self.assertFalse(fot_rel.spatial_metadata_["has_anchor_collisions"])

    # ------------------------------------------------------------------
    # COORD-T05 (Phase 1: Clusters mono-channel all 6 variants)
    # ------------------------------------------------------------------
    def test_coord_api_t05_clusters_mono_variants_order_medoid_and_padding(self):
        df = _load_fixture_df("synth_clusters_train_18x6.csv")
        X_raw = df.drop(columns=["target"]).to_numpy()

        # 1. kmeans (RBF=False & True), n_clusters=3 on 2x2 (1 trailing padding pixel)
        for rbf in (False, True):
            m = Clusters(problem="classification", algorithm="kmeans", n_clusters=3, RBFMethod=rbf, random_seed=1, format="both", npy_dtype="float64")
            m.fit(df)
            self.assertFalse(hasattr(m, "coordinates_"))
            ec = m.entity_coordinates_
            meta = m.spatial_metadata_
            self.assertEqual(tuple(ec.columns), CLUSTERS_ENTITY_COORDINATES_COLUMNS)
            self.assertEqual(len(ec), 3)
            self.assertEqual(meta["logical_shape"], (2, 2))
            self.assertEqual(meta["channels"][0]["n_padding_pixels"], 1)
            self.assertEqual(meta["channels"][0]["ordering"], "ordenClusters")
            self.assertTrue(ec["train_row_position"].isna().all())
            self.assertTrue((ec["instance_relation"] == "synthetic_centroid").all())

            ec_pad = m.get_entity_coordinates(include_padding=True)
            self.assertEqual(len(ec_pad), 4)
            self.assertEqual(ec_pad.iloc[3]["cell_status"], "padding")
            self.assertEqual((int(ec_pad.iloc[3]["row"]), int(ec_pad.iloc[3]["column"])), (1, 1))
            with self.assertRaises(TypeError):
                m.get_entity_coordinates(include_padding=1)

            out_km = self.root / f"t05_kmeans_rbf{rbf}"
            m.transform(df.iloc[:2], str(out_km))
            man = pd.read_csv(out_km / "image_exports.csv")
            npy0 = np.load(out_km / man.iloc[0]["npy"])
            # Independent score -> scaler -> ordenClusters -> pixel oracle
            x_std = m.scale.transform(X_raw[:2])
            raw_scores = m.model.transform(x_std)
            if rbf:
                raw_scores = Clusters._rbf_transform(raw_scores, m.sigma)
            scaled_scores = m.minmax.transform(raw_scores)
            for _, rec in ec.iterrows():
                self.assertAlmostEqual(
                    float(npy0[rec["row"], rec["column"]]),
                    float(scaled_scores[0, int(rec["entity_id"])]),
                    places=11,
                )
            self.assertAlmostEqual(float(npy0[1, 1]), 0.0, places=12)

        # 2. kmedoids (RBF=False & True) with explicit prototype + raw->scaler->pixel oracle
        for rbf in (False, True):
            mk = Clusters(problem="classification", algorithm="kmedoids", n_clusters=3, metric="euclidean", RBFMethod=rbf, random_seed=1, format="both", npy_dtype="float64")
            mk.fit(df)
            ec = mk.entity_coordinates_
            self.assertEqual(tuple(ec.columns), CLUSTERS_ENTITY_COORDINATES_COLUMNS)
            self.assertTrue((ec["instance_relation"] == "medoid_train_prototype").all())
            self.assertFalse(ec["train_row_position"].isna().any())

            # Independent prototype accreditation: StandardScaler(X_train)[train_row_position] == model[entity_id]
            x_train_std = mk.scale.transform(X_raw)
            for _, rec in ec.iterrows():
                ent_id = int(rec["entity_id"])
                tr_pos = int(rec["train_row_position"])
                np.testing.assert_allclose(x_train_std[tr_pos], mk.model[ent_id], atol=1e-12)

            out_k = self.root / f"t05_kmedoids_rbf{rbf}"
            mk.transform(df.iloc[:3], str(out_k))
            man_k = pd.read_csv(out_k / "image_exports.csv")
            npy0 = np.load(out_k / man_k.iloc[0]["npy"])
            d_raw = cdist(x_train_std[:3], mk.model, metric=mk.metric)
            if rbf:
                d_raw = Clusters._rbf_transform(d_raw, mk.sigma)
            d_scaled = mk.minmax.transform(d_raw)
            for _, rec in ec.iterrows():
                self.assertAlmostEqual(
                    float(npy0[rec["row"], rec["column"]]),
                    float(d_scaled[0, int(rec["entity_id"])]),
                    places=11,
                )

        # 3. gaussianMix, aggloKNN (NO random_seed!), factor (K=3 <= d-1=5)
        for alg, kwargs, exp_type in (
            ("gaussianMix", {"n_clusters": 3, "random_seed": 1}, "gmm_component"),
            ("aggloKNN", {"n_clusters": 3, "metric": "euclidean"}, "agglomerative_knn_cluster"),
            ("factor", {"n_clusters": 3, "random_seed": 1}, "latent_factor"),
        ):
            m_v = Clusters(problem="classification", algorithm=alg, format="npy", npy_dtype="uint8", **kwargs)
            m_v.fit(df)
            ec_v = m_v.entity_coordinates_
            self.assertEqual(len(ec_v), 3)
            self.assertTrue((ec_v["entity_type"] == exp_type).all())
            self.assertTrue(ec_v["train_row_position"].isna().all())
            if alg == "aggloKNN":
                self.assertEqual(ec_v["entity_id"].tolist(), [int(c) for c in m_v.model.classes_])

        # 4. kde (NO n_clusters!; d=6 -> 3x3 with 3 padding pixels; feature names populated ONLY for kde)
        self.assertIsNone(mk._coord_feature_names)
        m_kde = Clusters(problem="classification", algorithm="kde", bandwidth=0.5, format="npy", npy_dtype="float64")
        m_kde.fit(df)
        ec_kde = m_kde.entity_coordinates_
        meta_kde = m_kde.spatial_metadata_
        self.assertEqual(len(ec_kde), 6)
        self.assertEqual(meta_kde["logical_shape"], (3, 3))
        self.assertEqual(meta_kde["channels"][0]["n_padding_pixels"], 3)
        self.assertEqual(ec_kde["feature_index"].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(ec_kde["feature"].tolist(), ["c0", "c1", "c2", "c3", "c4", "c5"])
        self.assertTrue(ec_kde["train_row_position"].isna().all())

        # 5. R1-F03: strict medoid index validation (zero silent coercion) & helper boundary tests
        orig_med = mk._coord_medoid_indices.copy()
        for bad_med in (
            [0, 1.9, 2],
            np.array([0.0, 1.0, 2.0], dtype=np.float64),
            [True, False, 2],
            ["0", "1", "2"],
            [0, np.nan, 2],
            np.array([0, 1, 1 << 63], dtype=np.uint64),
            [-1, 0, 1],
            [0, 0, 1],
            [0, 1, 999],
            [0, 1],
        ):
            mk._coord_medoid_indices = bad_med
            with self.assertRaises(RuntimeError):
                _ = mk.entity_coordinates_
        mk._coord_medoid_indices = orig_med

        # R2-F02 / RUNTIME-F01: accredited n_samples_seen_ counter positive & negative boundary controls (0 extra fits)
        orig_n_seen = mk.scale.n_samples_seen_
        ref_ec = mk.entity_coordinates_
        try:
            # Explicit positives: exact n_train=18 in int, np.int64, float, np.float64, np.float32
            for good_n_seen in (18, np.int64(18), 18.0, np.float64(18.0), np.float32(18.0)):
                mk.scale.n_samples_seen_ = good_n_seen
                ec_pos = mk.entity_coordinates_
                pd.testing.assert_frame_equal(ec_pos, ref_ec)
                for _, rec in ec_pos.iterrows():
                    np.testing.assert_allclose(
                        x_train_std[int(rec["train_row_position"])],
                        mk.model[int(rec["entity_id"])],
                        atol=1e-12,
                    )

            # Missing n_samples_seen_ (both valid medoids & huge index)
            delattr(mk.scale, "n_samples_seen_")
            with self.assertRaises(RuntimeError):
                _ = mk.entity_coordinates_
            mk._coord_medoid_indices = np.array([0, 1, 999999], dtype=np.int64)
            with self.assertRaises(RuntimeError):
                _ = mk.entity_coordinates_
            mk._coord_medoid_indices = orig_med

            # Strict negative counter boundaries (18 cases): string, 0D/1D/per-feature arrays, bool/np.bool_, <=0, <k,
            # fractional, NaN/Inf, out-of-precision float64/float32, float16, uint64 overflow, complex
            for bad_n_seen in (
                "18",
                np.array(18),
                np.array([18]),
                np.array([18, 18, 18, 18, 18, 18]),
                True,
                np.bool_(True),
                0,
                -18,
                2,
                18.5,
                np.float32(18.5),
                np.nan,
                np.inf,
                float(1 << 53),
                np.float32(1 << 24),
                np.float16(18.0),
                np.uint64(1 << 63),
                complex(18.0, 0.0),
            ):
                mk.scale.n_samples_seen_ = bad_n_seen
                with self.assertRaises(RuntimeError):
                    _ = mk.entity_coordinates_
        finally:
            mk.scale.n_samples_seen_ = orig_n_seen
            mk._coord_medoid_indices = orig_med

        # Helper boundary checks without extra fit
        for bad_vec in (
            np.array([float(1 << 63)], dtype=np.float64),
            np.array([1 << 63], dtype=np.uint64),
            [True, False],
            ["1", "2"],
        ):
            with self.assertRaises(RuntimeError):
                coerce_exact_int_vector(bad_vec, "test_vec")
        with self.assertRaises(RuntimeError):
            copy_label(_UncopyableLabel())

    # ------------------------------------------------------------------
    # COORD-T06 (Phase 1: Clusters mixMethod RGB 1/2/3 channels)
    # ------------------------------------------------------------------
    def test_coord_api_t06_clusters_mixmethod_rgb_natural_order_and_empty_channels(self):
        df = _load_fixture_df("synth_clusters_train_18x6.csv")
        X_raw = df.drop(columns=["target"]).to_numpy()

        # 1. 1-channel mixMethod: R=kmeans, G/B empty
        m1 = Clusters(problem="classification", algorithm="mixMethod", ensamMethod=["kmeans"], n_clusters=3, random_seed=1, format="npy", npy_dtype="float64")
        m1.fit(df)
        self.assertEqual(len(m1.entity_coordinates_), 3)
        self.assertEqual([c["status"] for c in m1.spatial_metadata_["channels"]], ["active", "empty_channel", "empty_channel"])
        ec1_all = m1.get_entity_coordinates(include_padding=True, include_empty_channels=True)
        self.assertEqual(len(ec1_all), 12)  # 3 channels * 2x2

        # 2. 2-channel mixMethod: R=kmeans, G=kmedoids (NON-FIRST channel!), B=empty
        m2 = Clusters(problem="classification", algorithm="mixMethod", ensamMethod=["kmeans", "kmedoids"], n_clusters=3, random_seed=1, format="both", npy_dtype="float64")
        m2.fit(df)
        ec2 = m2.entity_coordinates_
        meta2 = m2.spatial_metadata_
        self.assertEqual(meta2["logical_shape"], (2, 2, 3))
        self.assertEqual([c["ordering"] for c in meta2["channels"]], ["natural", "natural", "none"])
        g_rows = ec2[ec2["channel"] == 1]
        self.assertEqual(g_rows["entity_id"].tolist(), [0, 1, 2])
        self.assertFalse(g_rows["train_row_position"].isna().any())

        # Verify channel-1 medoid prototypes match StandardScaler(X_train)[train_row_position]
        x_std = m2.scale.transform(X_raw)
        for _, rec in g_rows.iterrows():
            np.testing.assert_allclose(x_std[int(rec["train_row_position"])], m2.modelList[1][int(rec["entity_id"])], atol=1e-12)

        out2 = self.root / "t06_mix2"
        m2.transform(df.iloc[:2], str(out2))
        man2 = pd.read_csv(out2 / "image_exports.csv")
        npy0 = np.load(out2 / man2.iloc[0]["npy"])
        self.assertEqual(npy0.shape, (2, 2, 3))
        # Verify NATURAL order on R (kmeans) and G (kmedoids) and all-zero on B (empty)
        r_scaled = m2.minmaxList[0].transform(m2.modelList[0].transform(x_std[:2]))
        g_scaled = m2.minmaxList[1].transform(cdist(x_std[:2], m2.modelList[1], metric=m2.metric))
        for p in range(3):
            rr, cc = p // 2, p % 2
            self.assertAlmostEqual(float(npy0[rr, cc, 0]), float(r_scaled[0, p]), places=11)
            self.assertAlmostEqual(float(npy0[rr, cc, 1]), float(g_scaled[0, p]), places=11)
        np.testing.assert_array_equal(npy0[:, :, 2], np.zeros((2, 2), dtype=np.float64))

        # 3. 3-channel mixMethod: R=gaussianMix, G=aggloKNN (classes_ in mix), B=kmedoids (channel 2!)
        m3 = Clusters(problem="classification", algorithm="mixMethod", ensamMethod=["gaussianMix", "aggloKNN", "kmedoids"], n_clusters=3, random_seed=1, format="npy", npy_dtype="uint8")
        m3.fit(df)
        ec3 = m3.entity_coordinates_
        self.assertEqual(len(ec3), 9)
        self.assertEqual(ec3[ec3["channel"] == 1]["entity_id"].tolist(), [int(c) for c in m3.modelList[1].classes_])
        b_rows = ec3[ec3["channel"] == 2]
        self.assertFalse(b_rows["train_row_position"].isna().any())
        for _, rec in b_rows.iterrows():
            np.testing.assert_allclose(m3.scale.transform(X_raw)[int(rec["train_row_position"])], m3.modelList[2][int(rec["entity_id"])], atol=1e-12)

        # R1-F03: mixMethod corrupt channel key (non-kmedoids channel 0 or out-of-range channel 5) -> RuntimeError
        orig_m2_med = copy.deepcopy(m2._coord_medoid_indices)
        for bad_dict in ({0: np.array([0, 1, 2], dtype=np.int64)}, {5: np.array([0, 1, 2], dtype=np.int64)}):
            m2._coord_medoid_indices = bad_dict
            with self.assertRaises(RuntimeError):
                _ = m2.entity_coordinates_
        m2._coord_medoid_indices = orig_m2_med

        # R2-F02: missing scale.n_samples_seen_ on mixMethod with kmedoids channel -> RuntimeError (restore state)
        orig_m2_n_seen = m2.scale.n_samples_seen_
        delattr(m2.scale, "n_samples_seen_")
        with self.assertRaises(RuntimeError):
            _ = m2.entity_coordinates_
        m2.scale.n_samples_seen_ = orig_m2_n_seen

    # ------------------------------------------------------------------
    # COORD-T07 (Phase 2: BarGraph & Combination)
    # ------------------------------------------------------------------
    def test_coord_api_t07_bargraph_and_combination_regions_zoom_and_clip_bars(self):
        df = _load_fixture_df("synth_bar_regions_4x5.csv")

        # 1. BarGraph clip_bars=True, pw=2, gap=1, zoom=2 -> S = 2*5 + 6*1 = 16, max_h = 12
        bg_c = BarGraph(problem="classification", transformer=None, pixel_width=2, gap=1, zoom=2, format="both", clip_bars=True)
        bg_c.fit(df)
        reg_c = bg_c.get_feature_regions()
        meta_c = bg_c.spatial_metadata_
        self.assertEqual(tuple(reg_c.columns), FEATURE_REGIONS_COLUMNS)
        self.assertEqual(len(reg_c), 5)
        self.assertEqual(meta_c["logical_shape"], (16, 16))
        self.assertEqual(meta_c["exported_shape"], (32, 32))
        self.assertTrue(meta_c["encoder_details"]["nominal_bounds_guaranteed"])
        self.assertTrue((reg_c["support_semantics"] == "nominal_upper_bound_clipped_sample_dependent").all())

        out_bg = self.root / "t07_bg_clip"
        bg_c.transform(df, str(out_bg))
        man = pd.read_csv(out_bg / "image_exports.csv")
        # Row 3 has out-of-range [-0.5, 0.25, 0.5, 1.5, 0.85]; under clip_bars=True every lit pixel stays inside nominal boxes
        npy3 = np.load(out_bg / man.iloc[3]["npy"])
        nominal_mask = np.zeros_like(npy3, dtype=bool)
        for _, rec in reg_c.iterrows():
            nominal_mask[rec["row_start"]:rec["row_end"], rec["col_start"]:rec["col_end"]] = True
        self.assertTrue(np.all(npy3[~nominal_mask] == 0))

        # 2. BarGraph clip_bars=False with out-of-range row 3 -> proves overflow past nominal bottom_padding!
        bg_u = BarGraph(problem="classification", transformer=None, pixel_width=2, gap=1, zoom=1, format="npy", clip_bars=False)
        bg_u.fit(df)
        reg_u = bg_u.get_feature_regions()
        meta_u = bg_u.spatial_metadata_
        self.assertFalse(meta_u["encoder_details"]["nominal_bounds_guaranteed"])
        self.assertTrue((reg_u["support_semantics"] == "nominal_unclipped_legacy_may_overflow_or_wrap").all())
        out_bgu = self.root / "t07_bg_unclip"
        bg_u.transform(df.iloc[3:4], str(out_bgu))
        npy_u = np.load(out_bgu / "01" / "000000.npy")
        # Feature 3 has value 1.5 -> height 18 -> bleeds into bottom padding rows [14:16]
        self.assertTrue(np.any(npy_u[14:16, :] == 255))

        # 3. Degenerate BarGraph (d=2, gap=0 -> max_bar_height=0 -> empty row interval [pw, pw))
        bg_deg = BarGraph(problem="unsupervised", transformer=None, pixel_width=2, gap=0, zoom=1, clip_bars=True)
        bg_deg.fit(df.iloc[:, :2])
        reg_deg = bg_deg.get_feature_regions()
        self.assertTrue((reg_deg["logical_row_start"] == reg_deg["logical_row_end"]).all())
        self.assertEqual(bg_deg.spatial_metadata_["encoder_details"]["max_bar_height_effective"], 0)

        # 4. Combination (zoom=2, clip_bars=True, format='both') -> 4*d = 20 rows across R, G, B
        comb = Combination(problem="classification", transformer=None, zoom=2, format="both", clip_bars=True)
        comb.fit(df)
        creg = comb.get_feature_regions()
        cmeta = comb.spatial_metadata_
        self.assertEqual(len(creg), 20)
        self.assertEqual(cmeta["logical_shape"], (5, 5, 3))
        self.assertEqual(cmeta["exported_shape"], (10, 10, 3))
        out_c = self.root / "t07_comb"
        comb.transform(df.iloc[:1], str(out_c))
        manc = pd.read_csv(out_c / "image_exports.csv")
        arr_c = np.load(out_c / manc.iloc[0]["npy"])
        self.assertEqual(arr_c.shape, (10, 10, 3))
        # Verify B channel repeated rows match feature values normalized per sample
        x0 = df.iloc[0, :5].to_numpy(dtype=float)
        b_norm = (x0 - x0.min()) / (x0.max() - x0.min())
        for _, rec in creg[creg["channel_name"] == "B"].iterrows():
            blk = arr_c[rec["row_start"]:rec["row_end"], rec["col_start"]:rec["col_end"], 2]
            np.testing.assert_allclose(blk, b_norm[int(rec["feature_index"])], atol=1e-12)

    # ------------------------------------------------------------------
    # COORD-T08 (Phase 2: DistanceMatrix & BIE / cBIE)
    # ------------------------------------------------------------------
    def test_coord_api_t08_distance_matrix_and_bie_cbie_axes_and_order(self):
        bar_df = _load_fixture_df("synth_bar_regions_4x5.csv")
        bie_df = _load_fixture_df("synth_bie_corr_8x5.csv")

        # 1. DistanceMatrix compact 2*d rows (10 rows, NOT 25)
        dm = DistanceMatrix(problem="classification", transformer=None, zoom=2, format="both")
        dm.fit(bar_df)
        dreg = dm.get_feature_regions()
        dmeta = dm.spatial_metadata_
        self.assertEqual(tuple(dreg.columns), FEATURE_REGIONS_COLUMNS)
        self.assertEqual(len(dreg), 10)
        self.assertFalse(dreg["exclusive_ownership"].any())
        self.assertEqual(dmeta["exported_shape"], (10, 10))
        out_dm = self.root / "t08_dm"
        dm.transform(bar_df.iloc[:1], str(out_dm))
        man_dm = pd.read_csv(out_dm / "image_exports.csv")
        arr_dm = np.load(out_dm / man_dm.iloc[0]["npy"])
        # Antisymmetry & diagonal 0.5 oracle
        for i in range(5):
            self.assertAlmostEqual(float(arr_dm[i * 2, i * 2]), 0.5, places=12)
            for j in range(5):
                self.assertAlmostEqual(float(arr_dm[i * 2, j * 2] + arr_dm[j * 2, i * 2]), 1.0, places=12)

        # 2. Supervised cBIE (precision=32 & 64, zoom=2) -> non-trivial learned order verified vs IEEE-754 bits
        for prec in (32, 64):
            cbie = BIE(problem="classification", transformer=None, precision=prec, zoom=2, correlated=True, format="both")
            cbie.fit(bie_df)
            breg = cbie.get_feature_regions()
            bmeta = cbie.spatial_metadata_
            self.assertEqual(len(breg), 5)
            self.assertEqual(bmeta["encoder_details"]["order_source"], "learned_pearson_greedy")
            self.assertEqual(int(breg.iloc[0]["feature_index"]), 4)  # v4 has highest |corr(v_i, y)|
            self.assertNotEqual(breg["feature_index"].tolist(), [0, 1, 2, 3, 4])

            out_b = self.root / f"t08_cbie_{prec}"
            cbie.transform(bie_df.iloc[:1], str(out_b))
            man_b = pd.read_csv(out_b / "image_exports.csv")
            arr_b = np.load(out_b / man_b.iloc[0]["npy"])
            self.assertEqual(arr_b.shape, (5 * 2, prec * 2))
            for _, rec in breg.iterrows():
                val = float(bie_df.iloc[0, int(rec["feature_index"])])
                bits = np.array([255 if ch == "1" else 0 for ch in bitstring.BitArray(float=val, length=prec).bin], dtype=np.uint8)
                exp_row = np.repeat(bits, 2)
                np.testing.assert_array_equal(arr_b[rec["row_start"], :], exp_row)
                np.testing.assert_array_equal(arr_b[rec["row_end"] - 1, :], exp_row)

        # 3. Uncorrelated BIE and unsupervised BIE preserve original order (including duplicate column names)
        dup_df = bie_df.copy()
        dup_df.columns = ["d", "d", "v2", "v3", "v4", "target"]
        bie_uncorr = BIE(problem="classification", transformer=None, precision=32, correlated=False)
        bie_uncorr.fit(dup_df)
        self.assertEqual(bie_uncorr.get_feature_regions()["feature_index"].tolist(), [0, 1, 2, 3, 4])

        bie_unsup = BIE(problem="unsupervised", transformer=None, precision=32, correlated=True)
        bie_unsup.fit(dup_df.drop(columns=["target"]))
        self.assertEqual(bie_unsup.get_feature_regions()["feature_index"].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(bie_unsup.spatial_metadata_["encoder_details"]["order_source"], "original_order")

        # Supervised cBIE with duplicate column names: fit succeeds historically, query rejects descriptively
        cbie_dup = BIE(problem="classification", transformer=None, precision=32, correlated=True)
        cbie_dup.fit(dup_df)
        with self.assertRaises(RuntimeError):
            cbie_dup.get_feature_regions()
        with self.assertRaises(RuntimeError):
            _ = cbie_dup.spatial_metadata_

    # ------------------------------------------------------------------
    # COORD-T09 (Phase 2: SuperTML-EF nominal & Family C exclusions)
    # ------------------------------------------------------------------
    def test_coord_api_t09_supertml_ef_nominal_and_family_c_exclusions(self):
        df = _load_fixture_df("synth_mapping_train_6x6.csv")
        df_u = df.drop(columns=["target"])

        # 1. SuperTML-EF: d=6 -> cols=3, rows=2, P=100 -> cell_w=33, cell_h=50, right_rem=1
        ef = SuperTML(problem="unsupervised", pixels=100, feature_importance=False, font_size=10, format="both")
        ef.fit(df_u)
        # Prove zero PIL/font access during query
        with patch.object(ImageFont, "truetype", side_effect=AssertionError("No font I/O on query")):
            reg = ef.get_feature_regions()
            meta = ef.spatial_metadata_
        self.assertEqual(tuple(reg.columns), FEATURE_REGIONS_COLUMNS)
        self.assertEqual(len(reg), 6)
        self.assertEqual(meta["encoder_details"]["grid_columns"], 3)
        self.assertEqual(meta["encoder_details"]["grid_rows"], 2)
        self.assertEqual(meta["encoder_details"]["cell_width"], 33)
        self.assertEqual(meta["encoder_details"]["cell_height"], 50)
        self.assertEqual(meta["encoder_details"]["remainder_right_pixels"], 1)
        self.assertEqual(meta["encoder_details"]["remainder_bottom_pixels"], 0)
        self.assertFalse(reg["exclusive_ownership"].any())

        out_ef = self.root / "t09_ef"
        ef.transform(df_u.iloc[:1], str(out_ef))
        # R1-F04 / R2-F05: accredit Pillow's resolved arial.ttf hash and persist compact receipt when configured
        resolved_font = ImageFont.truetype("arial.ttf", 10)
        resolved_path = Path(resolved_font.path).resolve(strict=True)
        resolved_sha = _sha256_file(resolved_path)
        allowed_arial = {s.strip() for s in os.environ.get("COORD_API_ALLOWED_ARIAL_SHAS", "").split(",") if s.strip()}
        if allowed_arial:
            self.assertIn(resolved_sha, allowed_arial)
        font_ev_out = os.environ.get("COORD_API_FONT_EVIDENCE_OUT", "")
        if font_ev_out:
            Path(font_ev_out).write_text(
                json.dumps(
                    {
                        "path": str(resolved_path),
                        "bytes": resolved_path.stat().st_size,
                        "sha256": resolved_sha,
                    },
                    indent=2,
                    sort_keys=True,
                ) + "\n",
                encoding="utf-8",
            )
        man = pd.read_csv(out_ef / "image_exports.csv")
        arr_ef = np.load(out_ef / man.iloc[0]["npy"])
        self.assertEqual(arr_ef.shape, (100, 100, 3))
        for _, rec in reg.iterrows():
            cell = arr_ef[rec["row_start"]:rec["row_end"], rec["col_start"]:rec["col_end"], :]
            self.assertGreater(int(np.count_nonzero(cell)), 0)

        # 2. SuperTML-VF: explicit NotImplementedError on both get_feature_regions() and spatial_metadata_
        vf = SuperTML(problem="classification", pixels=100, feature_importance=True, font_size=10, random_seed=1)
        with self.assertRaises(NotImplementedError):
            vf.get_feature_regions()
        with self.assertRaises(NotImplementedError):
            _ = vf.spatial_metadata_
        vf.fit(df)
        with self.assertRaises(NotImplementedError):
            vf.get_feature_regions()
        with self.assertRaises(NotImplementedError):
            _ = vf.spatial_metadata_

        # 3. FeatureWrap: explicitly excluded (no COORD API attributes)
        fw = FeatureWrap(problem="unsupervised", size=(8, 8), bins=10)
        fw.fit(df_u)
        for attr in ("coordinates_", "entity_coordinates_", "get_feature_regions", "spatial_metadata_"):
            self.assertFalse(hasattr(fw, attr))

    # ------------------------------------------------------------------
    # COORD-T10 (Lifecycle, real rollback, defensiveness, non-string/dup labels)
    # ------------------------------------------------------------------
    def test_coord_api_t10_lifecycle_rollback_defensive_copy_and_labels(self):
        df = _load_fixture_df("synth_mapping_train_6x6.csv")
        clu_df = _load_fixture_df("synth_clusters_train_18x6.csv")
        bie_df = _load_fixture_df("synth_bie_corr_8x5.csv")

        # 1. Pre-fit RuntimeError across A1, A2, B
        for fn in (
            lambda: TINTO().coordinates_,
            lambda: IGTD().spatial_metadata_,
            lambda: Clusters(algorithm="kmeans", n_clusters=3).entity_coordinates_,
            lambda: BarGraph().get_feature_regions(),
            lambda: DistanceMatrix().get_feature_regions(),
            lambda: Combination().get_feature_regions(),
            lambda: BIE().get_feature_regions(),
            lambda: SuperTML(feature_importance=False).get_feature_regions(),
        ):
            with self.assertRaises(RuntimeError):
                fn()

        # 2. Failed refit invalidates prior fitted state; failed transform preserves prior fit
        m = TINTO(problem="classification", pixels=10, blur=False, random_seed=1, relocate=None)
        m.fit(df)
        c_before = m.coordinates_.copy()
        # Failed transform (NaN input) preserves _fitted=True and coordinates_
        bad_tr = df.copy()
        bad_tr.iloc[0, 0] = np.nan
        with self.assertRaises(TypeError):
            m.transform(bad_tr, str(self.root / "t10_bad_tr"))
        pd.testing.assert_frame_equal(m.coordinates_, c_before)
        # Failed refit (NaN input) sets _fitted=False and blocks queries
        with self.assertRaises(TypeError):
            m.fit(bad_tr)
        with self.assertRaises(RuntimeError):
            _ = m.coordinates_

        # 3. Failed fit_transform with REAL dual-export rollback (row 0 writes PNG+NPY, row 1 fails with NaN)
        m_rb = BarGraph(
            problem="classification",
            transformer=_InjectNonFiniteOnRow1FitTransform(),
            pixel_width=2,
            gap=1,
            format="both",
            clip_bars=True,
        )
        rb_dir = self.root / "t10_real_rollback"
        with self.assertRaises(ValueError):
            m_rb.fit_transform(df.iloc[:2], str(rb_dir))
        self.assertFalse(m_rb._fitted)
        self.assertFalse(rb_dir.exists())  # real rollback unlinked sample 0 files and removed root
        with self.assertRaises(RuntimeError):
            m_rb.get_feature_regions()

        # 4. Successful refit updates coordinates_ & read-only assignment raises AttributeError
        m.fit(df)
        with self.assertRaises(AttributeError):
            m.coordinates_ = None
        with self.assertRaises(AttributeError):
            m.spatial_metadata_ = {}

        # 5. Defensive copy (DataFrame AND nested metadata dict/lists)
        c_mut = m.coordinates_
        c_mut.loc[0, "row"] = 999
        c_mut["extra"] = 1
        meta_mut = m.spatial_metadata_
        meta_mut["blur_parameters"]["distance"] = 999
        meta_mut["logical_shape"] = (999, 999)
        self.assertNotEqual(int(m.coordinates_.loc[0, "row"]), 999)
        self.assertNotIn("extra", m.coordinates_.columns)
        self.assertEqual(m.spatial_metadata_["logical_shape"], (10, 10))
        self.assertNotEqual(m.spatial_metadata_["blur_parameters"]["distance"], 999)

        # Nested defensive copy on Clusters.spatial_metadata_["channels"]
        mc = Clusters(problem="classification", algorithm="kmedoids", n_clusters=3, random_seed=1)
        mc.fit(clu_df)
        cm = mc.spatial_metadata_
        cm["channels"][0]["status"] = "corrupted"
        self.assertEqual(mc.spatial_metadata_["channels"][0]["status"], "active")

        # 6. Non-string (int, tuple) & duplicate column labels preserved verbatim without coercion
        df_int = df.drop(columns=["target"]).copy()
        df_int.columns = [10, 20, 30, 40, 50, 60]
        m_int = TINTO(problem="unsupervised", pixels=10, blur=False, random_seed=1, relocate=None)
        m_int.fit(df_int)
        self.assertEqual(m_int.coordinates_["feature"].tolist(), [10, 20, 30, 40, 50, 60])
        self.assertEqual(m_int.coordinates_["feature_index"].tolist(), [0, 1, 2, 3, 4, 5])

        df_dup = df.drop(columns=["target"]).copy()
        df_dup.columns = [("g", 0), ("g", 0), "z", "z", 7, 8]
        m_dup = DeepInsight(image_dim=4, problem="unsupervised", transformer=None, random_seed=1, relocate=None)
        m_dup.fit(df_dup)
        self.assertEqual(m_dup.coordinates_["feature"].tolist(), [("g", 0), ("g", 0), "z", "z", 7, 8])
        self.assertEqual(m_dup.coordinates_["feature_index"].tolist(), [0, 1, 2, 3, 4, 5])

        # Constant column fails cBIE refit cleanly
        c_const = bie_df.copy()
        c_const["v0"] = 1.0
        b_fail = BIE(problem="classification", correlated=True)
        b_fail.fit(bie_df)
        with self.assertRaises(ValueError):
            b_fail.fit(c_const)
        with self.assertRaises(RuntimeError):
            b_fail.get_feature_regions()

    # ------------------------------------------------------------------
    # COORD-T11 (Persistence, single pickle.load, overlay-safety, legacy)
    # ------------------------------------------------------------------
    def test_coord_api_t11_persistence_single_load_and_overlay_safety(self):
        df = _load_fixture_df("synth_mapping_train_6x6.csv")
        clu_df = _load_fixture_df("synth_clusters_train_18x6.csv")
        bar_df = _load_fixture_df("synth_bar_regions_4x5.csv")
        bie_df = _load_fixture_df("synth_bie_corr_8x5.csv")

        def _count_single_load(fn):
            orig = pickle.load
            calls = {"n": 0}
            def _spy(*a, **kw):
                calls["n"] += 1
                return orig(*a, **kw)
            with patch("pickle.load", side_effect=_spy):
                fn()
            self.assertEqual(calls["n"], 1, "loadHyperparameters must deserialize pickle exactly once")

        # 1. A1 roundtrip + incomplete pickle overlay on ALREADY-FITTED receiver
        m1 = TINTO(problem="classification", pixels=10, blur=False, random_seed=1, relocate=None)
        m1.fit(df)
        p1 = self.root / "t11_tinto.pkl"
        m1.saveHyperparameters(str(p1))
        m1_re = TINTO(problem="classification", pixels=10, relocate=None)
        _count_single_load(lambda: m1_re.loadHyperparameters(str(p1)))
        pd.testing.assert_frame_equal(m1.coordinates_, m1_re.coordinates_)

        # Stripped legacy pickle (missing _coord_layout_available, complete learned state) -> works!
        raw1 = pickle.loads(p1.read_bytes())
        raw1.pop("_coord_layout_available", None)
        p1_leg = self.root / "t11_tinto_legacy_complete.pkl"
        p1_leg.write_bytes(pickle.dumps(raw1))
        m1_leg = TINTO(problem="classification", pixels=10, relocate=None)
        _count_single_load(lambda: m1_leg.loadHyperparameters(str(p1_leg)))
        pd.testing.assert_frame_equal(m1.coordinates_, m1_leg.coordinates_)

        # Incomplete pickle (missing _features_mapping) overlaid onto ALREADY-FITTED receiver -> RuntimeError!
        raw1_inc = dict(raw1)
        raw1_inc.pop("_features_mapping", None)
        p1_inc = self.root / "t11_tinto_incomplete.pkl"
        p1_inc.write_bytes(pickle.dumps(raw1_inc))
        _count_single_load(lambda: m1_re.loadHyperparameters(str(p1_inc)))
        with self.assertRaises(RuntimeError):
            _ = m1_re.coordinates_

        # R1-F01 persistent veto chain (A1): save overlay with _coord_layout_available=False -> reload -> STILL blocked!
        p1_veto = self.root / "t11_tinto_veto_saved.pkl"
        m1_re.saveHyperparameters(str(p1_veto))
        m1_veto_re = TINTO(problem="classification", pixels=10, relocate=None)
        _count_single_load(lambda: m1_veto_re.loadHyperparameters(str(p1_veto)))
        with self.assertRaises(RuntimeError):
            _ = m1_veto_re.coordinates_

        # R1-F01 malformed marker ("true") must also block without crashing loadHyperparameters; valid complete load recovers
        raw1_mal = dict(raw1)
        raw1_mal["_coord_layout_available"] = "true"
        p1_mal = self.root / "t11_tinto_malformed_flag.pkl"
        p1_mal.write_bytes(pickle.dumps(raw1_mal))
        _count_single_load(lambda: m1_veto_re.loadHyperparameters(str(p1_mal)))
        with self.assertRaises(RuntimeError):
            _ = m1_veto_re.coordinates_
        # Recovery via valid complete pickle load
        _count_single_load(lambda: m1_veto_re.loadHyperparameters(str(p1)))
        pd.testing.assert_frame_equal(m1.coordinates_, m1_veto_re.coordinates_)

        # R1-F02 missing effective geometry key 'm' in TINTO pickle blocks query even on already-fitted receiver
        raw1_nom = dict(raw1)
        raw1_nom.pop("m", None)
        p1_nom = self.root / "t11_tinto_missing_m.pkl"
        p1_nom.write_bytes(pickle.dumps(raw1_nom))
        _count_single_load(lambda: m1_veto_re.loadHyperparameters(str(p1_nom)))
        with self.assertRaises(RuntimeError):
            _ = m1_veto_re.coordinates_

        # R1-F01 distinct-state previously fitted receiver (pixels=8, 4 features) overlaid with incomplete pixels=10 pickle
        m1_distinct = TINTO(problem="classification", pixels=8, blur=False, random_seed=7, relocate=None)
        m1_distinct.fit(df[["f0", "f1", "f2", "f3", "target"]])
        self.assertEqual(len(m1_distinct.coordinates_), 4)
        _count_single_load(lambda: m1_distinct.loadHyperparameters(str(p1_inc)))
        with self.assertRaises(RuntimeError):
            _ = m1_distinct.coordinates_
        p1_dist_veto = self.root / "t11_tinto_distinct_veto.pkl"
        m1_distinct.saveHyperparameters(str(p1_dist_veto))
        m1_dist_re = TINTO(problem="classification", pixels=10, relocate=None)
        _count_single_load(lambda: m1_dist_re.loadHyperparameters(str(p1_dist_veto)))
        with self.assertRaises(RuntimeError):
            _ = m1_dist_re.coordinates_
        # Recovery via complete pixels=10 pickle yields exact 6-feature m1 coordinates (no residual pixels=8 state)
        _count_single_load(lambda: m1_dist_re.loadHyperparameters(str(p1)))
        pd.testing.assert_frame_equal(m1.coordinates_, m1_dist_re.coordinates_)

        # 2. Clusters kmedoids roundtrip + stripped legacy overlay + R1-F01 veto chain + R1-F03 fractional medoid load
        mk = Clusters(problem="classification", algorithm="kmedoids", n_clusters=3, random_seed=1)
        mk.fit(clu_df)
        pk = self.root / "t11_kmedoids.pkl"
        mk.saveHyperparameters(str(pk))
        mk_re = Clusters(problem="classification", algorithm="kmedoids", n_clusters=3)
        _count_single_load(lambda: mk_re.loadHyperparameters(str(pk)))
        pd.testing.assert_frame_equal(mk.entity_coordinates_, mk_re.entity_coordinates_)

        # Strip _coord_medoid_indices and load onto ALREADY-FITTED mk_re -> must reset to NA (no stale leak!)
        rawk = pickle.loads(pk.read_bytes())
        rawk.pop("_coord_medoid_indices", None)
        rawk.pop("_coord_state_available", None)
        pk_leg = self.root / "t11_kmedoids_legacy.pkl"
        pk_leg.write_bytes(pickle.dumps(rawk))
        _count_single_load(lambda: mk_re.loadHyperparameters(str(pk_leg)))
        ec_leg = mk_re.entity_coordinates_
        self.assertTrue(ec_leg["train_row_position"].isna().all())
        self.assertTrue((ec_leg["instance_relation"] == "medoid_prototype_index_unavailable_legacy").all())

        # R1-F03: fractional medoid indices in pickle must NOT break historical load AND must NOT coerce 1.9->1!
        rawk_frac = dict(rawk)
        rawk_frac["_coord_medoid_indices"] = [0, 1.9, 2]
        pk_frac = self.root / "t11_kmedoids_frac.pkl"
        pk_frac.write_bytes(pickle.dumps(rawk_frac))
        _count_single_load(lambda: mk_re.loadHyperparameters(str(pk_frac)))
        with self.assertRaises(RuntimeError):
            _ = mk_re.entity_coordinates_

        # R2-F02: scaler stripped of n_samples_seen_ + huge medoid index loads cleanly (no historical break) and blocks query!
        rawk_noseen = copy.deepcopy(rawk)
        delattr(rawk_noseen["scale"], "n_samples_seen_")
        rawk_noseen["_coord_medoid_indices"] = [0, 1, 999999]
        pk_noseen = self.root / "t11_kmedoids_noseen_huge.pkl"
        pk_noseen.write_bytes(pickle.dumps(rawk_noseen))
        _count_single_load(lambda: mk_re.loadHyperparameters(str(pk_noseen)))
        with self.assertRaises(RuntimeError):
            _ = mk_re.entity_coordinates_
        # Restore valid complete state before subsequent overlay test
        _count_single_load(lambda: mk_re.loadHyperparameters(str(pk)))
        pd.testing.assert_frame_equal(mk.entity_coordinates_, mk_re.entity_coordinates_)

        # Incomplete Clusters pickle (missing ordenClusters) overlaid onto fitted receiver -> RuntimeError + persistent veto chain!
        rawk_inc = dict(rawk)
        rawk_inc.pop("ordenClusters", None)
        pk_inc = self.root / "t11_kmedoids_incomplete.pkl"
        pk_inc.write_bytes(pickle.dumps(rawk_inc))
        _count_single_load(lambda: mk_re.loadHyperparameters(str(pk_inc)))
        with self.assertRaises(RuntimeError):
            _ = mk_re.entity_coordinates_

        pk_veto = self.root / "t11_kmedoids_veto_saved.pkl"
        mk_re.saveHyperparameters(str(pk_veto))
        mk_veto_re = Clusters(problem="classification", algorithm="kmedoids", n_clusters=3)
        _count_single_load(lambda: mk_veto_re.loadHyperparameters(str(pk_veto)))
        with self.assertRaises(RuntimeError):
            _ = mk_veto_re.entity_coordinates_
        # Recovery via valid complete load
        _count_single_load(lambda: mk_veto_re.loadHyperparameters(str(pk)))
        pd.testing.assert_frame_equal(mk.entity_coordinates_, mk_veto_re.entity_coordinates_)

        # 3. Family B roundtrip + stripped legacy overlay + R1-F01 persistent veto chain on BarGraph & BIE
        for name, enc_cls, kwargs, fit_data in (
            ("bg", BarGraph, {"problem": "classification", "clip_bars": True}, bar_df),
            ("dm", DistanceMatrix, {"problem": "classification"}, bar_df),
            ("comb", Combination, {"problem": "classification", "clip_bars": True}, bar_df),
            ("bie", BIE, {"problem": "classification", "correlated": True}, bie_df),
            ("ef", SuperTML, {"problem": "unsupervised", "pixels": 96, "feature_importance": False}, df.drop(columns=["target"])),
        ):
            enc = enc_cls(**kwargs)
            enc.fit(fit_data)
            reg_orig = enc.get_feature_regions()
            pf = self.root / f"t11_{name}.pkl"
            enc.saveHyperparameters(str(pf))
            enc_re = enc_cls(**kwargs)
            _count_single_load(lambda: enc_re.loadHyperparameters(str(pf)))
            pd.testing.assert_frame_equal(reg_orig, enc_re.get_feature_regions())

            # Strip _coord_* keys and load onto ALREADY-FITTED enc_re -> stale metadata cleared -> RuntimeError!
            rawb = pickle.loads(pf.read_bytes())
            for k in list(rawb.keys()):
                if k.startswith("_coord_"):
                    rawb.pop(k, None)
            pf_leg = self.root / f"t11_{name}_legacy.pkl"
            pf_leg.write_bytes(pickle.dumps(rawb))
            _count_single_load(lambda: enc_re.loadHyperparameters(str(pf_leg)))
            with self.assertRaises(RuntimeError):
                enc_re.get_feature_regions()

            if name in ("bg", "bie"):
                # R1-F01: missing geometry key ('zoom') -> veto -> save -> reload -> STILL blocked -> recovery via valid fit
                rawb_nz = pickle.loads(pf.read_bytes())
                rawb_nz.pop("zoom", None)
                pf_nz = self.root / f"t11_{name}_nozoom.pkl"
                pf_nz.write_bytes(pickle.dumps(rawb_nz))
                _count_single_load(lambda: enc_re.loadHyperparameters(str(pf_nz)))
                with self.assertRaises(RuntimeError):
                    enc_re.get_feature_regions()
                pf_veto = self.root / f"t11_{name}_veto.pkl"
                enc_re.saveHyperparameters(str(pf_veto))
                enc_v2 = enc_cls(**kwargs)
                _count_single_load(lambda: enc_v2.loadHyperparameters(str(pf_veto)))
                with self.assertRaises(RuntimeError):
                    enc_v2.get_feature_regions()
                enc_v2.fit(fit_data)
                pd.testing.assert_frame_equal(reg_orig, enc_v2.get_feature_regions())

    # ------------------------------------------------------------------
    # COORD-T12 (Independent Base 78fd16a2 vs Candidate Parity Oracle + Persistent Evidence)
    # ------------------------------------------------------------------
    def test_coord_api_t12_independent_base_oracle_exact_raster_and_csv_parity(self):
        base_repo = os.environ.get("COORD_API_BASE_REPO")
        cand_repo = os.environ.get("COORD_API_CANDIDATE_REPO")
        fixtures_dir = os.environ.get("COORD01_FIXTURES_DIR")
        exp_aim_sha = os.environ.get("COORD_API_EXPECTED_AIM_SHA")
        exp_base_map_sha = os.environ.get("COORD_API_EXPECTED_BASE_MAPPING_SHA")
        exp_cand_map_sha = os.environ.get("COORD_API_EXPECTED_CAND_MAPPING_SHA")
        exp_cand_aim_sha = os.environ.get("COORD_API_EXPECTED_CAND_AIM_SHA")
        allowed_arial_shas = os.environ.get("COORD_API_ALLOWED_ARIAL_SHAS", "")
        parity_evidence_out = os.environ.get("COORD_API_PARITY_EVIDENCE_OUT", "")

        if not all((base_repo, cand_repo, fixtures_dir, exp_aim_sha, exp_base_map_sha, exp_cand_map_sha,
                    exp_cand_aim_sha)):
            raise AssertionError(
                "COORD-T12 requires authenticated COORD_API_BASE_REPO, COORD_API_CANDIDATE_REPO, "
                "COORD01_FIXTURES_DIR, and expected module SHA env vars from the GO launcher."
            )

        worker_script = self.root / "parity_worker.py"
        worker_script.write_text(_PARITY_WORKER_CODE, encoding="utf-8")

        expected_spec_counts = {
            "tinto_legacy": {"png": 4, "npy": 4, "csv": 3, "total": 11},
            "tinto_clip_blur": {"png": 4, "npy": 4, "csv": 3, "total": 11},
            "igtd_rect": {"png": 4, "npy": 4, "csv": 3, "total": 11},
            "refined_transform_only": {"png": 4, "npy": 4, "csv": 3, "total": 11},
            "di_rev": {"png": 4, "npy": 4, "csv": 3, "total": 11},
            "fotomics_avg": {"png": 4, "npy": 4, "csv": 3, "total": 11},
            "clusters_kmedoids": {"png": 4, "npy": 4, "csv": 2, "total": 10},
            "clusters_mix_rgb": {"png": 4, "npy": 4, "csv": 2, "total": 10},
            "bar_clip": {"png": 4, "npy": 4, "csv": 2, "total": 10},
            "dm_zoom2": {"png": 4, "npy": 4, "csv": 2, "total": 10},
            "comb_clip": {"png": 4, "npy": 4, "csv": 2, "total": 10},
            "cbie_32": {"png": 4, "npy": 4, "csv": 2, "total": 10},
            "supertml_ef": {"png": 2, "npy": 2, "csv": 2, "total": 6},
        }

        manifests = {}
        modes_attempted = []
        modes_completed = []
        discrepancies = []
        intentional_changes = []
        per_spec_comparisons = {}
        comparison_counts = {
            "candidate_unqueried_vs_base_files": 0,
            "candidate_queried_vs_base_files": 0,
            "png_comparisons": 0,
            "npy_comparisons": 0,
            "csv_comparisons": 0,
        }
        worker_errors = {}

        # R2-F03: unified process-group ownership (NO detached start_new_session) + global deadline
        # strictly inside the 300s external timeout, with bounded terminate/kill/wait cleanup.
        global_deadline = time.monotonic() + 260.0
        active_proc = {"proc": None, "mode": None, "manifest_file": None}

        def _terminate_child_bounded(proc_obj) -> tuple:
            try:
                proc_obj.terminate()
            except ProcessLookupError:
                pass
            try:
                return proc_obj.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    proc_obj.kill()
                except ProcessLookupError:
                    pass
                try:
                    return proc_obj.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    for pipe in (proc_obj.stdout, proc_obj.stderr):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except OSError:
                                pass
                    try:
                        proc_obj.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                    return ("", "WORKER_PIPE_UNCLOSED_AFTER_SIGKILL")

        def _flush_parity_evidence():
            if not parity_evidence_out:
                return
            ev_payload = {
                "schema_version": 2,
                "case_id": "COORD-T12",
                "modes_planned": ["base", "candidate_unqueried", "candidate_queried"],
                "modes_attempted": list(modes_attempted),
                "modes_completed": sorted(modes_completed),
                "expected_spec_counts": expected_spec_counts,
                "per_spec_comparisons": per_spec_comparisons,
                "worker_errors": worker_errors,
                "comparison_counts": comparison_counts,
                "discrepancies_count": len(discrepancies),
                "discrepancies": discrepancies,
                "intentional_changes_count": len(intentional_changes),
                "intentional_changes": intentional_changes,
                "option_b_oracle": _T12_OPTION_B_ORACLE,
                "manifests": manifests,
            }
            out_p = Path(parity_evidence_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = out_p.with_suffix(".json.tmp")
            tmp_p.write_text(json.dumps(ev_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_p, out_p)

        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _on_sigterm(signum, frame):
            p_act = active_proc.get("proc")
            if p_act is not None and p_act.poll() is None:
                _terminate_child_bounded(p_act)
            m_act = active_proc.get("mode")
            mf_act = active_proc.get("manifest_file")
            if m_act and mf_act is not None and mf_act.is_file():
                try:
                    manifests[m_act] = json.loads(mf_act.read_text(encoding="utf-8"))
                except Exception:
                    pass
            if m_act:
                worker_errors[m_act] = {"rc": -signum, "timeout": True, "reason": f"parent_received_signal_{signum}"}
            _flush_parity_evidence()
            raise KeyboardInterrupt(f"Received signal {signum} during COORD-T12")

        signal.signal(signal.SIGTERM, _on_sigterm)
        try:
            for mode, repo, map_sha, aim_sha in (
                ("base", base_repo, exp_base_map_sha, exp_aim_sha),
                ("candidate_unqueried", cand_repo, exp_cand_map_sha, exp_cand_aim_sha),
                ("candidate_queried", cand_repo, exp_cand_map_sha, exp_cand_aim_sha),
            ):
                modes_attempted.append(mode)
                mode_root = self.root / f"parity_{mode}"
                mode_out = mode_root / "out"
                mode_home = mode_root / "home"
                mode_tmp = mode_root / "tmp"
                mode_mpl = mode_root / "mpl"
                for d_p in (mode_out, mode_home, mode_tmp, mode_mpl):
                    d_p.mkdir(parents=True, exist_ok=True)
                manifest_file = mode_out / "parity_manifest.json"
                # Note: Python -I ignores PYTHON* env vars; determinism relies on explicit seeds and 1-thread BLAS/OMP/loky.
                mode_env = {
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "HOME": str(mode_home),
                    "TMPDIR": str(mode_tmp),
                    "MPLCONFIGDIR": str(mode_mpl),
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "VECLIB_MAXIMUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                    "LOKY_MAX_CPU_COUNT": "1",
                }
                remaining_s = global_deadline - time.monotonic()
                if remaining_s <= 5.0:
                    worker_errors[mode] = {"rc": -15, "timeout": True, "reason": "global_budget_exhausted"}
                    raise AssertionError(f"Global COORD-T12 budget exhausted before starting mode={mode}")
                worker_timeout_s = min(80.0, remaining_s)

                proc = subprocess.Popen(
                    [
                        sys.executable, "-I", "-B", str(worker_script),
                        repo, fixtures_dir, str(mode_out), mode, aim_sha, map_sha, allowed_arial_shas, str(manifest_file),
                    ],
                    env=mode_env,
                    cwd=str(mode_home),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=False,
                )
                active_proc["proc"] = proc
                active_proc["mode"] = mode
                active_proc["manifest_file"] = manifest_file
                try:
                    stdout, stderr = proc.communicate(timeout=worker_timeout_s)
                except subprocess.TimeoutExpired:
                    stdout, stderr = _terminate_child_bounded(proc)
                    if manifest_file.is_file():
                        try:
                            manifests[mode] = json.loads(manifest_file.read_text(encoding="utf-8"))
                        except Exception:
                            pass
                    worker_errors[mode] = {
                        "rc": -15,
                        "timeout": True,
                        "timeout_s": round(worker_timeout_s, 2),
                        "stdout": stdout,
                        "stderr": stderr,
                    }
                    raise AssertionError(
                        f"Parity worker timed out in mode={mode} after {worker_timeout_s:.1f}s:\n"
                        f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
                    )
                finally:
                    active_proc["proc"] = None
                    active_proc["mode"] = None
                    active_proc["manifest_file"] = None

                # R2-F05: always capture incrementally flushed manifest even on non-zero RC
                if manifest_file.is_file():
                    try:
                        manifests[mode] = json.loads(manifest_file.read_text(encoding="utf-8"))
                    except Exception:
                        pass

                if proc.returncode != 0:
                    worker_errors[mode] = {"rc": proc.returncode, "timeout": False, "stdout": stdout, "stderr": stderr}
                    raise AssertionError(
                        f"Parity worker failed in mode={mode} (rc={proc.returncode}):\n"
                        f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
                    )

                mode_man = manifests.get(mode, {})
                if mode_man.get("status") == "COMPLETED" and mode_man.get("specs_completed") == 13:
                    modes_completed.append(mode)
                else:
                    worker_errors[mode] = {"rc": proc.returncode, "timeout": False, "reason": "incomplete_manifest"}
                    raise AssertionError(f"Parity worker manifest incomplete for mode={mode}: status={mode_man.get('status')}")
                _flush_parity_evidence()

            # Base and candidate each load their own authenticated abstractImageMethod.py.
            self.assertEqual(manifests["base"]["aim_sha"], exp_aim_sha)
            self.assertEqual(manifests["candidate_unqueried"]["aim_sha"], exp_cand_aim_sha)
            self.assertEqual(manifests["candidate_queried"]["aim_sha"], exp_cand_aim_sha)
            self.assertNotEqual(manifests["base"]["map_sha"], manifests["candidate_unqueried"]["map_sha"])
            self.assertNotEqual(manifests["base"]["map_sha"], manifests["candidate_queried"]["map_sha"])
            # R2-F05: exact same resolved Arial SHA across all 3 modes
            arial_shas = {
                manifests[m]["arial_font_resolved"]["sha256"]
                for m in ("base", "candidate_unqueried", "candidate_queried")
            }
            self.assertEqual(len(arial_shas), 1, f"Arial font SHA differed across T12 modes: {arial_shas}")
            self.assertEqual(manifests["base"]["specs_completed"], 13)
            self.assertEqual(manifests["candidate_unqueried"]["specs_completed"], 13)
            self.assertEqual(manifests["candidate_queried"]["specs_completed"], 13)

            base_cases = manifests["base"]["cases"]
            self.assertEqual(set(base_cases.keys()), set(expected_spec_counts.keys()))
            for cand_mode, count_key in (
                ("candidate_unqueried", "candidate_unqueried_vs_base_files"),
                ("candidate_queried", "candidate_queried_vs_base_files"),
            ):
                cand_cases = manifests[cand_mode]["cases"]
                option_b_records = []
                per_spec_comparisons[cand_mode] = {}
                if set(base_cases.keys()) != set(cand_cases.keys()):
                    discrepancies.append({"mode": cand_mode, "error": "spec_key_mismatch"})
                    continue
                for slug, base_files in sorted(base_cases.items()):
                    cand_files = cand_cases[slug]
                    spec_rec = {"png": 0, "npy": 0, "csv": 0, "total": 0}
                    if set(base_files.keys()) != set(cand_files.keys()):
                        discrepancies.append({"mode": cand_mode, "spec": slug, "error": "file_set_drift"})
                        per_spec_comparisons[cand_mode][slug] = spec_rec
                        continue
                    for rel, binfo in sorted(base_files.items()):
                        cinfo = cand_files[rel]
                        comparison_counts[count_key] += 1
                        spec_rec["total"] += 1
                        expected = _T12_OPTION_B_EXPECTED.get(rel) if slug == _T12_OPTION_B_SPEC else None
                        # igtd_rect intensities are checked by their own oracle below, its CSV files here.
                        intensity_exempt = slug == "igtd_rect" and rel.endswith((".png", ".npy"))
                        if rel.endswith(".png"):
                            comparison_counts["png_comparisons"] += 1
                            spec_rec["png"] += 1
                            if expected is None and not intensity_exempt and (
                                binfo["png_shape"] != cinfo["png_shape"]
                                or binfo["png_dtype"] != cinfo["png_dtype"]
                                or binfo["png_pixels_sha256"] != cinfo["png_pixels_sha256"]
                            ):
                                discrepancies.append({"mode": cand_mode, "spec": slug, "file": rel, "kind": "png_drift"})
                        elif rel.endswith(".npy"):
                            comparison_counts["npy_comparisons"] += 1
                            spec_rec["npy"] += 1
                            if expected is None and not intensity_exempt and (
                                binfo["npy_shape"] != cinfo["npy_shape"]
                                or binfo["npy_dtype"] != cinfo["npy_dtype"]
                                or binfo["npy_values_sha256"] != cinfo["npy_values_sha256"]
                                or binfo["sha256"] != cinfo["sha256"]
                            ):
                                discrepancies.append({"mode": cand_mode, "spec": slug, "file": rel, "kind": "npy_drift"})
                        else:
                            comparison_counts["csv_comparisons"] += 1
                            spec_rec["csv"] += 1
                            if expected is None and binfo["sha256"] != cinfo["sha256"]:
                                discrepancies.append({"mode": cand_mode, "spec": slug, "file": rel, "kind": "csv_drift"})
                        if expected is not None:
                            record = {
                                "mode": cand_mode,
                                "spec": slug,
                                "file": rel,
                                "expected": expected,
                                "observed": {key: cinfo.get(key) for key in expected},
                                "base": {key: binfo.get(key) for key in expected},
                            }
                            option_b_records.append(record)
                    per_spec_comparisons[cand_mode][slug] = spec_rec
                    if spec_rec != expected_spec_counts[slug]:
                        discrepancies.append({
                            "mode": cand_mode,
                            "spec": slug,
                            "error": "per_spec_census_mismatch",
                            "got": spec_rec,
                            "expected": expected_spec_counts[slug],
                        })

                mode_out = self.root / f"parity_{cand_mode}" / "out"
                base_mode_out = self.root / "parity_base" / "out"
                discrepancies.extend(_t12_igtd_intensity_failures(
                    Path(fixtures_dir), base_mode_out / "igtd_rect", mode_out / "igtd_rect"))
                drift = [r for r in option_b_records if r["observed"] != r["expected"]]
                if not drift:
                    intentional_changes.extend(option_b_records)
                else:
                    tie_failures = _t12_option_b_tie_failures(
                        Path(fixtures_dir), base_mode_out / _T12_OPTION_B_SPEC, mode_out / _T12_OPTION_B_SPEC)
                    if tie_failures:
                        discrepancies.extend(dict(r, kind="option_b_expected_drift") for r in drift)
                        discrepancies.extend(dict(f, mode=cand_mode) for f in tie_failures)
                    else:
                        intentional_changes.extend(dict(r, kind="tie_between_optima") for r in option_b_records)

            discrepancies.extend(_t12_option_b_binding_failures(Path(fixtures_dir)))
            base_option_b = base_cases.get(_T12_OPTION_B_SPEC, {})
            if set(base_option_b) != set(_T12_OPTION_B_BASE_REFERENCE):
                discrepancies.append({"spec": _T12_OPTION_B_SPEC, "kind": "base_reference_file_set_drift"})
            for rel, reference in sorted(_T12_OPTION_B_BASE_REFERENCE.items()):
                observed = {key: base_option_b.get(rel, {}).get(key) for key in reference}
                if observed != reference:
                    discrepancies.append({"spec": _T12_OPTION_B_SPEC, "file": rel, "kind": "base_reference_drift",
                                          "expected": reference, "observed": observed})
            # Querying the coordinates must not change anything this spec writes.
            if (manifests["candidate_unqueried"]["cases"].get(_T12_OPTION_B_SPEC)
                    != manifests["candidate_queried"]["cases"].get(_T12_OPTION_B_SPEC)):
                discrepancies.append({"spec": _T12_OPTION_B_SPEC, "kind": "queried_vs_unqueried_drift"})

            self.assertEqual(discrepancies, [], f"Exact parity discrepancies detected: {discrepancies}")
            self.assertEqual(len(intentional_changes), 2 * len(_T12_OPTION_B_EXPECTED))
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
            _flush_parity_evidence()


if __name__ == "__main__":
    unittest.main()
