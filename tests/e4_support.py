"""Shared helpers for the 1.4.3 closing tests (synthetic data only)."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np

from e1_refined_common import fake_hill_climbing
from e1_support import CANDIDATE_DIR, arial_available, synthetic_frame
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

MAPPING = (TINTO, IGTD, REFINED, DeepInsight, Fotomics)
ALL_TWELVE = MAPPING + (Clusters, BarGraph, DistanceMatrix, Combination, BIE, FeatureWrap, SuperTML)
FORMATS = ("png", "npy", "both")

# Small deterministic settings; image_size keeps every canvas tiny.
SETTINGS = {
    TINTO: dict(image_size=(6, 6), random_seed=1),
    IGTD: dict(max_step=20, val_step=5, random_seed=1),
    REFINED: dict(hcIterations=1, n_processors=2, random_seed=1),
    DeepInsight: dict(image_size=(4, 4), random_seed=1),
    Fotomics: dict(image_size=(4, 4), random_seed=1),
    Clusters: dict(algorithm="kmeans", n_clusters=4, random_seed=1),
    BarGraph: {},
    DistanceMatrix: {},
    Combination: {},
    BIE: {},
    FeatureWrap: dict(bins=4),  # 8 features of 10 bins would not fit in 8x8
    SuperTML: dict(image_size=(64, 64), font_size=4, feature_importance=False),
}


def base_142_dir() -> Path:
    path = Path(os.environ.get("E4_BASE_142_DIR") or CANDIDATE_DIR.parent / "base_142")
    if not (path / "TINTOlib" / "__init__.py").is_file():
        raise unittest.SkipTest(f"HOLD_COVERAGE: 1.4.2 tree not available at {path}")
    return path.resolve()


def make(cls, **overrides):
    """An unsupervised encoder with the small settings above; overrides win."""
    kwargs = dict(problem="unsupervised")
    kwargs.update(SETTINGS[cls])
    kwargs.update(overrides)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return cls(**kwargs)


def refined_without_mpi():
    """Replace only the MPI hill climbing; MDS and everything else stay real."""
    return patch("TINTOlib.refined.subprocess.run", side_effect=fake_hill_climbing)


def require_arial(testcase, cls):
    if cls is SuperTML and not arial_available():
        testcase.skipTest("HOLD_COVERAGE: arial.ttf not available for SuperTML")


class Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="tintolib-e4-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self._count = 0

    def folder(self, label="out") -> Path:
        self._count += 1
        return self.root / f"{label}-{self._count}"

    def export(self, model, frame, label="out") -> Path:
        target = self.folder(label)
        model.transform(frame, str(target))
        return target


def samples(folder) -> dict:
    """(sample position, suffix) -> bytes for every exported image."""
    found = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix in (".png", ".npy") and path.stem.isdigit():
            key = (int(path.stem), path.suffix)
            assert key not in found, f"two images for {key} in {folder}"
            found[key] = path.read_bytes()
    return found


def outcome(factory, frame, folder):
    """What a fit_transform produces: the exported files, or the error type it raises."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = factory()
            model.fit_transform(frame, str(folder))
    except Exception as error:  # the comparison is between the two outcomes
        return ("error", type(error).__name__)
    files = {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file()
    }
    return ("files", files)


__all__ = [
    "ALL_TWELVE", "Base", "CANDIDATE_DIR", "FORMATS", "MAPPING", "SETTINGS", "arial_available",
    "base_142_dir", "make", "np", "outcome", "refined_without_mpi", "require_arial", "samples",
    "synthetic_frame",
]
