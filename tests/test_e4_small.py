"""IGTD distances, load_images, __version__ and Clusters states without ``format`` (1.4.3)."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import unittest
from importlib import metadata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e4_support import (  # noqa: E402
    Base, CANDIDATE_DIR, FORMATS, make, require_arial, samples, synthetic_frame,
)
from TINTOlib.clusters import Clusters  # noqa: E402
from TINTOlib.igtd import IGTD  # noqa: E402
from TINTOlib.supertml import SuperTML  # noqa: E402
from TINTOlib.utils.image_io import load_images, save_raster  # noqa: E402

FRAME = synthetic_frame(8, 6, 161)


class IGTDDistanceTests(Base):
    def test_every_documented_value_is_known_and_others_are_listed(self):
        with self.assertRaisesRegex(ValueError, "Allowed values are") as caught:
            make(IGTD, fea_dist_method="cosine").fit(FRAME)
        for name in ("Pearson", "Spearman", "Euclidean", "set", "Wasserstein", "Jensen",
                     "Geodesic", "Tropical"):
            self.assertIn(name, str(caught.exception))
            self.assertIn(f'"{name}"', IGTD.__doc__.replace("'", '"'))


class LoadImagesTests(Base):
    def paths(self, count, shape):
        rng = np.random.default_rng(162)
        folder = self.folder("rasters")
        folder.mkdir()
        arrays = [rng.integers(0, 256, size=shape, dtype=np.uint8) for _ in range(count)]
        layout = "HWC" if len(shape) == 3 else "HW"
        paths = [save_raster(a, folder / f"{i:06d}.npy", layout=layout) for i, a in enumerate(arrays)]
        return paths, arrays

    def test_more_than_111_rgb_images_and_stack_equality(self):
        paths, arrays = self.paths(130, (224, 224, 3))
        batch = load_images(paths, layout="HWC")
        expected = np.stack(arrays)
        self.assertEqual(batch.dtype, expected.dtype)
        self.assertEqual(batch.shape, expected.shape)
        self.assertTrue(np.array_equal(batch, expected))

    def test_memory_limit(self):
        paths, arrays = self.paths(5, (4, 4))
        with self.assertRaisesRegex(ValueError, "max_batch_bytes"):
            load_images(paths, max_batch_bytes=3 * 16, layout="HW")
        np.testing.assert_array_equal(load_images(paths, max_batch_bytes=5 * 16, layout="HW"),
                                      np.stack(arrays))
        np.testing.assert_array_equal(load_images(paths, max_batch_bytes=None, layout="HW"),
                                      np.stack(arrays))
        np.testing.assert_array_equal(load_images(iter(paths), layout="HW"), np.stack(arrays))

    def test_invalid_limit_and_mixed_shapes(self):
        paths, _ = self.paths(2, (4, 4))
        for value, error in ((0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)):
            with self.subTest(value=value):
                with self.assertRaises(error):
                    load_images(paths, max_batch_bytes=value, layout="HW")
        other, _ = self.paths(1, (5, 4))
        with self.assertRaises(ValueError):
            load_images(list(paths) + other, layout="HW")
        with self.assertRaises(ValueError):
            load_images([], layout="HW")


class VersionTests(Base):
    def version_in(self, code):
        env = dict(os.environ, PYTHONPATH=str(CANDIDATE_DIR), PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(self.root),
                              capture_output=True, text=True, check=True)
        return done.stdout.strip()

    def test_reads_the_installed_metadata(self):
        try:
            expected = metadata.version("TINTOlib")
        except metadata.PackageNotFoundError:
            expected = "unknown"
        self.assertEqual(self.version_in("import TINTOlib; print(TINTOlib.__version__)"), expected)

    def test_unknown_without_metadata_and_patched_metadata(self):
        missing = (
            "import importlib.metadata as m\n"
            "def absent(name): raise m.PackageNotFoundError(name)\n"
            "m.version = absent\n"
            "import TINTOlib; print(TINTOlib.__version__)"
        )
        self.assertEqual(self.version_in(missing), "unknown")
        present = ("import importlib.metadata as m\nm.version = lambda name: '9.9.9'\n"
                   "import TINTOlib; print(TINTOlib.__version__)")
        self.assertEqual(self.version_in(present), "9.9.9")

    def test_import_stays_light(self):
        heavy = ("import sys, TINTOlib\n"
                 "print([n for n in ('numpy', 'pandas', 'sklearn', 'matplotlib') if n in sys.modules])")
        self.assertEqual(self.version_in(heavy), "[]")


class ClustersStateWithoutFormatTests(Base):
    def test_uses_the_default_format(self):
        donor = make(Clusters, format="both")
        donor.fit(FRAME)
        path = self.root / "clusters.pkl"
        donor.saveHyperparameters(str(path))
        state = pickle.loads(path.read_bytes())
        state.pop("format")
        path.write_bytes(pickle.dumps(state))
        receiver = make(Clusters, format="npy")
        receiver.loadHyperparameters(str(path))
        self.assertEqual(receiver.format, "png")


class SuperTMLCanvasTests(Base):
    TRAIN = synthetic_frame(6, 4, 163)  # 4 features: a 2x2 cell grid

    def setUp(self):
        super().setUp()
        require_arial(self, SuperTML)

    def test_fit_rejects_a_canvas_smaller_than_the_cell_grid(self):
        for shape in ((1, 80), (80, 1), (1, 1)):
            for fmt in FORMATS:
                with self.subTest(shape=shape, format=fmt):
                    model = make(SuperTML, image_size=shape, format=fmt)
                    with self.assertRaisesRegex(ValueError, "too small"):
                        model.fit(self.TRAIN)
                    self.assertFalse(model._fitted)
                    out = self.folder()
                    with self.assertRaisesRegex(ValueError, "too small"):
                        model.fit_transform(self.TRAIN, str(out))
                    self.assertFalse(os.path.lexists(out))

    def test_transform_rejects_a_canvas_changed_after_fit(self):
        for shape in ((64, 64), (60, 100)):
            for fmt in FORMATS:
                with self.subTest(shape=shape, format=fmt):
                    model = make(SuperTML, image_size=shape, format=fmt)
                    model.fit(self.TRAIN)
                    model.image_pixels = 1
                    out = self.folder()
                    with self.assertRaisesRegex(ValueError, "too small"):
                        model.transform(self.TRAIN, str(out))
                    self.assertFalse(os.path.lexists(out))

    def test_valid_canvas_still_works_and_vf_is_not_affected(self):
        model = make(SuperTML, image_size=(60, 100), format="npy")
        out = self.folder()
        model.fit_transform(self.TRAIN, str(out))
        arrays = [np.load(path) for path in out.rglob("*.npy")]
        self.assertEqual([a.shape for a in arrays], [(60, 100, 3)] * len(self.TRAIN))

        labelled = synthetic_frame(12, 4, 164, target=True)
        variable = make(SuperTML, problem="classification", feature_importance=True,
                        image_size=(1, 80), format="npy")
        out = self.folder()
        with self.assertWarns(UserWarning):  # VF keeps omitting texts that do not fit
            variable.fit_transform(labelled, str(out))
        self.assertEqual(len(samples(out)), len(labelled))


if __name__ == "__main__":
    unittest.main()
