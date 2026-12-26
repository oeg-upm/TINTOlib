"""``png_channels=1`` and ``load_image(gray_from_rgba=True)`` (1.5.0, synthetic data only)."""

from __future__ import annotations

import os
import pickle
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import tree_bytes  # noqa: E402
from e4_support import (  # noqa: E402
    MAPPING, Base, make, np, refined_without_mpi, synthetic_frame,
)
from TINTOlib.bie import BIE  # noqa: E402
from TINTOlib.featureWrap import FeatureWrap  # noqa: E402
from TINTOlib.igtd import IGTD  # noqa: E402
from TINTOlib.refined import REFINED  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402
from TINTOlib.utils.image_io import load_image, load_images  # noqa: E402

BITS = (BIE, FeatureWrap)  # they always draw with the gray colormap
SEVEN = MAPPING + BITS


def gray(cls):
    """Arguments that make the PNG of ``cls`` gray."""
    return {} if cls in BITS else {"cmap": "gray"}


def configurations(cls):
    cases = [dict(gray(cls)), dict(gray(cls), zoom=3)]
    if cls not in BITS:
        for cmap in ("gray", "binary", "gray_r"):
            for clip in (None, "auto", (0.2, 0.7)):
                cases.append(dict(cmap=cmap, png_clip=clip, zoom=2))
    return cases


def pixels(path):
    with Image.open(path) as image:
        return image.mode, np.array(image)


class PngBase(Base):
    def setUp(self):
        super().setUp()
        patcher = refined_without_mpi()
        patcher.start()
        self.addCleanup(patcher.stop)

    def exported(self, model, frame) -> Path:
        out = self.folder()
        model.fit_transform(frame, str(out))
        return out

    def assert_single_channel(self, usual, single):
        """Same files; PNG in mode L with the R channel of the usual one; the rest identical."""
        before, after = tree_bytes(usual), tree_bytes(single)
        self.assertEqual(sorted(before), sorted(after))
        images = [name for name in before if name.endswith(".png")]
        self.assertTrue(images)
        for name in before:
            if name not in images:
                self.assertEqual(before[name], after[name], name)
                continue
            rgba_mode, rgba = pixels(Path(usual) / name)
            mode, plane = pixels(Path(single) / name)
            self.assertEqual((rgba_mode, mode, plane.dtype), ("RGBA", "L", np.uint8), name)
            np.testing.assert_array_equal(plane, rgba[..., 0], err_msg=name)


class PixelTests(PngBase):
    def test_same_pixels_as_the_r_channel(self):
        for problem in ("unsupervised", "classification"):
            frame = synthetic_frame(12, 8, 401, target=problem == "classification")
            for cls in SEVEN:
                for fmt in ("png", "both"):
                    for extra in configurations(cls):
                        with self.subTest(cls=cls.__name__, problem=problem, format=fmt, **extra):
                            settings = dict(problem=problem, format=fmt, **extra)
                            usual = self.exported(make(cls, **settings), frame)
                            single = self.exported(make(cls, png_channels=1, **settings), frame)
                            self.assert_single_channel(usual, single)
                            explicit = self.exported(make(cls, png_channels=None, **settings), frame)
                            self.assertEqual(tree_bytes(explicit), tree_bytes(usual))

    def test_default_colormap_of_tinto_keeps_its_polarity(self):
        frame = synthetic_frame(12, 8, 402)
        usual = self.exported(make(TINTO), frame)
        single = self.exported(make(TINTO, png_channels=1), frame)
        self.assert_single_channel(usual, single)

    def test_constant_images(self):
        for cls in SEVEN:
            for value in (0, 1):
                for clip in ((None,) if cls in BITS else (None, (0.0, 1.0))):
                    with self.subTest(cls=cls.__name__, value=value, png_clip=clip):
                        extra = dict(gray(cls)) if cls in BITS else dict(gray(cls), png_clip=clip)
                        dtype = np.uint8 if cls in BITS else np.float64
                        matrix = np.full((4, 5), value, dtype=dtype)
                        root = self.folder()
                        root.mkdir()
                        make(cls, **extra)._img_to_file(matrix, str(root / "usual.png"))
                        make(cls, png_channels=1, **extra)._img_to_file(matrix, str(root / "single.png"))
                        mode, plane = pixels(root / "single.png")
                        self.assertEqual(mode, "L")
                        np.testing.assert_array_equal(plane, pixels(root / "usual.png")[1][..., 0])
                        self.assertEqual(len(np.unique(plane)), 1)


class ValidationTests(PngBase):
    def test_values_and_types(self):
        for cls in SEVEN:
            for value in (0, 2, 3, 4, -1, np.int64(3)):
                with self.subTest(cls=cls.__name__, value=value):
                    with self.assertRaisesRegex(ValueError, "png_channels must be None or 1"):
                        make(cls, png_channels=value, **gray(cls))
            for value in (True, False, np.bool_(True), 1.0, "1", (1,)):
                with self.subTest(cls=cls.__name__, value=repr(value)):
                    with self.assertRaisesRegex(TypeError, "png_channels must be None or 1"):
                        make(cls, png_channels=value, **gray(cls))
            self.assertIs(type(make(cls, png_channels=np.int64(1), **gray(cls)).png_channels), int)
            self.assertIsNone(make(cls).png_channels)

    def test_npy_format(self):
        for cls in SEVEN:
            with self.subTest(cls=cls.__name__):
                with self.assertRaisesRegex(ValueError, "format='npy'"):
                    make(cls, png_channels=1, format="npy", **gray(cls))
                self.assertIsNone(make(cls, png_channels=None, format="npy").png_channels)

    def test_colormaps(self):
        for cls in MAPPING:
            for cmap, pattern in (("viridis", "'viridis' is not gray"), (None, "cmap=None")):
                with self.subTest(cls=cls.__name__, cmap=cmap):
                    with self.assertRaisesRegex(ValueError, pattern + ".*use cmap='gray'"):
                        make(cls, png_channels=1, cmap=cmap)
        with self.assertRaisesRegex(ValueError, "'viridis'"):  # its default colormap
            make(REFINED, png_channels=1)

    def test_attributes_changed_after_construction(self):
        frame = synthetic_frame(12, 8, 403)
        for cls in SEVEN:
            changes = [("png_channels", 3, ValueError), ("png_channels", True, TypeError),
                       ("png_channels", "1", TypeError), ("format", "npy", ValueError)]
            if cls in MAPPING:
                changes += [("cmap", "viridis", ValueError), ("cmap", None, ValueError)]
            for name, value, error in changes:
                with self.subTest(cls=cls.__name__, attribute=name, value=value):
                    # Without png_clip, so that png_channels is the only cause of the error.
                    extra = {"png_clip": None} if cls in MAPPING else {}
                    model = make(cls, png_channels=1, **gray(cls), **extra)
                    model.fit(frame)
                    setattr(model, name, value)
                    for call in (model.transform, model.fit_transform):
                        out = self.folder("rejected")
                        with self.assertRaisesRegex(error, "png_channels"):
                            call(frame, str(out))
                        self.assertFalse(os.path.lexists(out))

    def test_activated_after_fit(self):
        frame = synthetic_frame(12, 8, 404)
        for cls in SEVEN:
            with self.subTest(cls=cls.__name__):
                model = make(cls, **gray(cls))
                model.fit(frame)
                usual = self.export(model, frame)
                model.png_channels = 1
                self.assert_single_channel(usual, self.export(model, frame))

    def test_non_finite_values_write_no_file(self):
        for cls in MAPPING:
            for fmt in ("png", "both"):
                for value in (np.nan, np.inf):
                    with self.subTest(cls=cls.__name__, format=fmt, value=value):
                        model = make(cls, png_channels=1, format=fmt, **gray(cls))
                        matrix = np.linspace(0.0, 1.0, 20).reshape(4, 5)
                        matrix[1, 2] = value
                        root = self.folder()
                        root.mkdir()
                        with np.errstate(all="ignore"), self.assertRaises(ValueError):
                            model._img_to_file(matrix, str(root / "0.png"))
                        self.assertEqual(list(root.iterdir()), [])


class SavedStateTests(PngBase):
    def test_save_and_load(self):
        frame, probe = synthetic_frame(12, 8, 405), synthetic_frame(4, 8, 406)
        for cls in SEVEN:
            for fmt in ("png", "both"):
                with self.subTest(cls=cls.__name__, format=fmt):
                    model = make(cls, png_channels=1, format=fmt, **gray(cls))
                    model.fit(frame)
                    reference = tree_bytes(self.export(model, probe))
                    path = self.root / "state.pkl"
                    model.saveHyperparameters(str(path))
                    receiver = make(cls)
                    receiver.loadHyperparameters(str(path))
                    self.assertEqual(receiver.png_channels, 1)
                    self.assertEqual(tree_bytes(self.export(receiver, probe)), reference)

    def test_state_without_the_field_recovers_none(self):
        frame = synthetic_frame(12, 8, 407)
        for cls in SEVEN:
            with self.subTest(cls=cls.__name__):
                model = make(cls, **gray(cls))
                model.fit(frame)
                reference = tree_bytes(self.export(model, frame))
                path = self.root / "state.pkl"
                model.saveHyperparameters(str(path))
                state = pickle.loads(path.read_bytes())
                del state["png_channels"]
                path.write_bytes(pickle.dumps(state))
                receiver = make(cls, png_channels=1, **gray(cls))
                receiver.loadHyperparameters(str(path))
                self.assertIsNone(receiver.png_channels)
                self.assertEqual(tree_bytes(self.export(receiver, frame)), reference)

    def test_invalid_state_does_not_change_the_receiver(self):
        frame = synthetic_frame(12, 8, 408)
        for cls in SEVEN:
            # Without png_clip, so that png_channels is the only cause of the error.
            extra = {"png_clip": None} if cls in MAPPING else {}
            model = make(cls, png_channels=1, **gray(cls), **extra)
            model.fit(frame)
            path = self.root / "state.pkl"
            model.saveHyperparameters(str(path))
            state = pickle.loads(path.read_bytes())
            changes = [{"png_channels": 3}, {"png_channels": True}, {"format": "npy"}]
            if cls in MAPPING:
                changes.append({"cmap": "viridis"})
            for change in changes:
                with self.subTest(cls=cls.__name__, **change):
                    path.write_bytes(pickle.dumps(dict(state, **change)))
                    receiver = make(cls)
                    before = dict(vars(receiver))
                    with self.assertRaisesRegex((TypeError, ValueError), "png_channels"):
                        receiver.loadHyperparameters(str(path))
                    self.assertEqual(set(vars(receiver)), set(before))
                    self.assertTrue(all(vars(receiver)[k] is v for k, v in before.items()))


class LoadImageTests(PngBase):
    def pair(self, cls=IGTD):
        """The usual gray PNG files of an encoder and their mode L versions, in order."""
        frame = synthetic_frame(6, 8, 409)
        usual = self.exported(make(cls, zoom=2, **gray(cls)), frame)
        single = self.exported(make(cls, zoom=2, png_channels=1, **gray(cls)), frame)
        return sorted(usual.rglob("*.png")), sorted(single.rglob("*.png"))

    def save(self, name, array) -> Path:
        path = self.root / name
        if path.suffix == ".npy":
            np.save(path, array)
        else:
            Image.fromarray(array).save(path)
        return path

    def assert_same(self, first, second):
        self.assertEqual((first.dtype, first.shape), (second.dtype, second.shape))
        np.testing.assert_array_equal(first, second)

    def test_mode_l_files_load_with_one_channel(self):
        for cls in SEVEN:
            with self.subTest(cls=cls.__name__):
                usual, single = self.pair(cls)
                plane = pixels(usual[0])[1][..., 0]
                self.assert_same(load_image(single[0], channels=1), plane)
                self.assert_same(load_image(single[0], channels=1, output_layout="HWC"), plane[..., None])

    def test_gray_from_rgba_is_the_load_of_the_mode_l_file(self):
        options = ({}, {"channels": 1}, {"channels": 3}, {"output_layout": "HW"},
                   {"output_layout": "HWC"}, {"output_layout": "CHW"},
                   {"channels": 3, "output_layout": "CHW"}, {"padding": (2, 3)},
                   {"divisor": 255, "dtype": np.float32}, {"value_range": (0, 255)})
        for cls in SEVEN:
            usual, single = self.pair(cls)
            for kwargs in options:
                with self.subTest(cls=cls.__name__, **kwargs):
                    expected = load_image(single[0], **kwargs)
                    self.assert_same(load_image(usual[0], gray_from_rgba=True, **kwargs), expected)
                    self.assert_same(load_image(single[0], gray_from_rgba=True, **kwargs), expected)
            self.assertEqual(load_image(usual[0], gray_from_rgba=True).ndim, 2)
            self.assertEqual(load_image(usual[0]).shape[-1], 4)  # the default does not change

    def test_npy_layouts(self):
        plane = np.arange(20, dtype=np.uint8).reshape(4, 5)
        rgba = np.stack([plane, plane, plane, np.full_like(plane, 255)], axis=-1)
        chw = self.save("chw.npy", np.moveaxis(rgba, -1, 0))
        hwc = self.save("hwc.npy", rgba)
        self.assert_same(load_image(chw, layout="CHW", gray_from_rgba=True), plane)
        self.assert_same(load_image(hwc, layout="HWC", gray_from_rgba=True), plane)
        flat = self.save("hw.npy", plane.astype(np.float64))
        self.assert_same(load_image(flat, layout="HW", gray_from_rgba=True), plane.astype(np.float64))

    def test_errors(self):
        plane = np.arange(20, dtype=np.uint8).reshape(4, 5)
        opaque = np.full_like(plane, 255)
        clear = opaque.copy()
        clear[0, 0] = 254
        other = plane.copy()
        other[3, 4] += 1
        cases = (
            ("rgb.png", np.stack([plane] * 3, axis=-1), "RGBA"),
            ("alpha.png", np.stack([plane, plane, plane, clear], axis=-1), "opaque"),
            ("green.png", np.stack([plane, other, plane, opaque], axis=-1), "equal R, G and B"),
            ("blue.png", np.stack([plane, plane, other, opaque], axis=-1), "equal R, G and B"),
        )
        for name, array, pattern in cases:
            with self.subTest(image=name):
                with self.assertRaisesRegex(ValueError, pattern):
                    load_image(self.save(name, array), gray_from_rgba=True)
        floating = self.save("float.npy", np.stack([plane, plane, plane, opaque], axis=-1).astype(np.float64))
        with self.assertRaisesRegex(ValueError, "uint8 RGBA"):
            load_image(floating, layout="HWC", gray_from_rgba=True)
        rgba = self.save("rgba.png", np.stack([plane, plane, plane, opaque], axis=-1))
        with self.assertRaisesRegex(ValueError, "drop_opaque_alpha"):
            load_image(rgba, gray_from_rgba=True, drop_opaque_alpha=True)
        with self.assertRaises(TypeError):
            load_image(rgba, gray_from_rgba=1)
        with self.assertRaises(TypeError):
            load_image(rgba, None, None, None, None, None, False, (0, 0), None, True)

    def test_load_images_reads_a_mixed_folder(self):
        usual, single = self.pair()
        mixed = [pair[i % 2] for i, pair in enumerate(zip(usual, single))]
        expected = load_images(single)
        self.assertEqual(expected.ndim, 3)
        self.assert_same(load_images(mixed, gray_from_rgba=True), expected)
        with self.assertRaises(ValueError):
            load_images(mixed)


if __name__ == "__main__":
    unittest.main()
