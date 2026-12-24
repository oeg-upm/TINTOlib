"""File permissions, atomic writes, filesystems without hard links and parent folders (1.4.3)."""

from __future__ import annotations

import errno
import os
import stat
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e1_support import tree_bytes  # noqa: E402
from e4_support import ALL_TWELVE, Base, make, require_arial, refined_without_mpi, synthetic_frame  # noqa: E402
from TINTOlib.bie import BIE  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402
from TINTOlib.utils import image_io  # noqa: E402

FRAME = synthetic_frame(4, 6, 121)


@contextmanager
def umask(value):
    previous = os.umask(value)
    try:
        yield
    finally:
        os.umask(previous)


def modes(folder) -> dict:
    return {
        p.relative_to(folder).as_posix(): stat.S_IMODE(p.stat().st_mode)
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file()
    }


def no_hard_links(code):
    def link(src, dst):
        raise OSError(code, "hard links not supported (simulated)")

    return patch.object(image_io.os, "link", side_effect=link)


def fail_publication_of(name, message):
    """Make ``_publish_new`` fail for the destination ``name``, once it has published it."""
    real = image_io._publish_new

    def publish(tmp, p, published, **kwargs):
        real(tmp, p, published, **kwargs)
        if Path(p).name == name:
            raise OSError(message)

    return patch.object(image_io, "_publish_new", side_effect=publish)


def fail_copy_of(name, message="synthetic copy failure"):
    """Without hard links, stop the copy into ``name`` after its first bytes."""
    real_publish = image_io._publish_new

    def half(source, out, *args):
        out.write(source.read(7))  # still buffered when the copy fails
        raise OSError(message)

    def publish(tmp, p, published, **kwargs):
        if Path(p).name != name:
            return real_publish(tmp, p, published, **kwargs)
        with patch.object(image_io.shutil, "copyfileobj", side_effect=half):
            return real_publish(tmp, p, published, **kwargs)

    return patch.object(image_io, "_publish_new", side_effect=publish)


@unittest.skipIf(os.name == "nt", "HOLD_COVERAGE: POSIX permissions only")
class PermissionTests(Base):
    def test_usual_permissions_in_npy_and_both(self):
        for cls in ALL_TWELVE:
            for mask in (0o022, 0o027):
                for fmt in ("npy", "both"):
                    with self.subTest(cls=cls.__name__, umask=oct(mask), format=fmt):
                        require_arial(self, cls)
                        with umask(mask), refined_without_mpi():
                            model = make(cls, format=fmt)
                            out = self.folder()
                            model.fit_transform(FRAME, str(out))
                        found = modes(out)
                        self.assertTrue(found)
                        self.assertEqual(found, {name: 0o666 & ~mask for name in found})

    def test_existing_npy_keeps_its_mode(self):
        for cls in ALL_TWELVE:
            with self.subTest(cls=cls.__name__):
                require_arial(self, cls)
                with refined_without_mpi():
                    model = make(cls, format="npy")
                    out = self.folder()
                    model.fit_transform(FRAME, str(out))
                    for path in out.rglob("*"):
                        if path.is_file():
                            os.chmod(path, 0o640)
                    model.transform(FRAME, str(out))
                found = modes(out)
                self.assertEqual(found, {name: 0o640 for name in found})

    def test_same_permissions_without_hard_links(self):
        for cls in ALL_TWELVE:
            for mask in (0o022, 0o027):
                with self.subTest(cls=cls.__name__, umask=oct(mask)):
                    require_arial(self, cls)
                    with umask(mask), refined_without_mpi():
                        model = make(cls, format="both")
                        linked, unlinked = self.folder("linked"), self.folder("unlinked")
                        model.fit(FRAME)
                        model.transform(FRAME, str(linked))
                        with no_hard_links(errno.ENOTSUP):
                            model.transform(FRAME, str(unlinked))
                    self.assertEqual(modes(unlinked), modes(linked))
                    self.assertEqual(set(modes(unlinked).values()), {0o666 & ~mask})


class NoPartialFileTests(Base):
    def test_failed_standalone_write_keeps_previous_files(self):
        for cls in (TINTO, BIE):
            with self.subTest(cls=cls.__name__):
                model = make(cls, format="npy")
                out = self.folder()
                model.fit_transform(FRAME, str(out))
                before = tree_bytes(out)
                with patch("numpy.save", side_effect=OSError("synthetic disk error")):
                    with self.assertRaisesRegex(OSError, "synthetic disk error"):
                        model.transform(FRAME.iloc[::-1], str(out))
                self.assertEqual(tree_bytes(out), before)

    def test_standalone_writes_do_not_fsync(self):
        for cls in (TINTO, BIE):
            with self.subTest(cls=cls.__name__):
                model = make(cls, format="npy")
                out = self.folder()
                model.fit(FRAME)
                with patch.object(image_io.os, "fsync", side_effect=AssertionError("fsync")):
                    model.transform(FRAME, str(out))
                    model.transform(FRAME, str(out))
                self.assertTrue(tree_bytes(out))


class NoHardLinkTests(Base):
    CODES = (errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM)

    def test_same_result_without_hard_links(self):
        for cls in ALL_TWELVE:
            with self.subTest(cls=cls.__name__):
                require_arial(self, cls)
                with refined_without_mpi():
                    model = make(cls, format="both")
                    reference, fallback = self.folder("linked"), self.folder("unlinked")
                    model.fit(FRAME)
                    model.transform(FRAME, str(reference))
                    with no_hard_links(errno.ENOTSUP):
                        model.transform(FRAME, str(fallback))
                self.assertEqual(tree_bytes(fallback), tree_bytes(reference))

    def test_every_supported_errno(self):
        for code in self.CODES:
            with self.subTest(code=errno.errorcode[code]):
                target = self.folder("group")
                target.mkdir()
                pairs = [(target / name, lambda p, n=name: p.write_bytes(n.encode())) for name in ("a", "b")]
                with no_hard_links(code):
                    image_io._atomic_group(pairs, overwrite=False)
                self.assertEqual(tree_bytes(target), {"a": b"a", "b": b"b"})

    def test_other_errors_propagate(self):
        target = self.folder("group")
        target.mkdir()
        with no_hard_links(errno.EIO):
            with self.assertRaises(OSError) as caught:
                image_io._atomic_group([(target / "a", lambda p: p.write_bytes(b"a"))], overwrite=False)
        self.assertEqual(caught.exception.errno, errno.EIO)
        self.assertEqual(list(target.iterdir()), [])

    def test_existing_destination_is_never_replaced(self):
        target = self.folder("group")
        target.mkdir()
        (target / "b").write_bytes(b"foreign")
        pairs = [(target / name, lambda p: p.write_bytes(b"new")) for name in ("a", "b")]
        with no_hard_links(errno.ENOTSUP):
            with self.assertRaises(FileExistsError):
                image_io._atomic_group(pairs, overwrite=False)
        self.assertEqual(tree_bytes(target), {"b": b"foreign"})

    def test_failure_in_the_second_file_rolls_back_the_group(self):
        target = self.folder("group")
        target.mkdir()
        pairs = [(target / name, lambda p: p.write_bytes(b"new")) for name in ("a", "b")]
        with no_hard_links(errno.ENOTSUP), fail_publication_of("b", "synthetic second publication failure"):
            with self.assertRaisesRegex(OSError, "second publication"):
                image_io._atomic_group(pairs, overwrite=False)
        self.assertEqual(list(target.iterdir()), [])

    def test_export_rolls_back_without_hard_links(self):
        model = make(TINTO, format="both")
        model.fit(FRAME)
        out = self.folder()
        with no_hard_links(errno.ENOTSUP), fail_publication_of("image_exports.csv", "synthetic manifest failure"):
            with self.assertRaisesRegex(OSError, "synthetic manifest failure"):
                model.transform(FRAME, str(out))
        self.assertFalse(os.path.lexists(out))

    def test_destination_changed_by_another_process_is_left_alone(self):
        for label, foreign in (("replaced", b"foreign"), ("removed", None)):
            with self.subTest(label):
                target = self.folder("group")
                target.mkdir()
                real_copy = image_io.shutil.copyfileobj
                copies = []

                def copy_then_interfere(source, out, *args):
                    real_copy(source, out, *args)
                    copies.append(None)
                    if len(copies) == 2:  # the second file of the group, "b"
                        (target / "b").unlink()
                        if foreign is not None:
                            (target / "b").write_bytes(foreign)

                pairs = [(target / name, lambda p: p.write_bytes(b"new")) for name in ("a", "b")]
                with no_hard_links(errno.ENOTSUP), \
                        patch.object(image_io.shutil, "copyfileobj", side_effect=copy_then_interfere), \
                        patch.object(image_io.os, "replace", wraps=os.replace) as replace:
                    with self.assertRaisesRegex(OSError, "another process"):
                        image_io._atomic_group(pairs, overwrite=False)
                replace.assert_not_called()
                self.assertEqual(len(copies), 2)
                self.assertEqual(tree_bytes(target), {} if foreign is None else {"b": foreign})

    def test_failure_in_the_middle_of_a_copy_leaves_nothing_behind(self):
        target = self.folder("group")
        (target / "sub").mkdir(parents=True)
        (target / "keep").write_bytes(b"previous")
        pairs = [(target / name, lambda p: p.write_bytes(b"0123456789abcdef")) for name in ("a", "b")]
        with no_hard_links(errno.ENOTSUP), fail_copy_of("b"):
            with self.assertRaisesRegex(OSError, "synthetic copy failure"):
                image_io._atomic_group(pairs, overwrite=False)
        self.assertEqual(tree_bytes(target), {"keep": b"previous"})
        self.assertTrue((target / "sub").is_dir())

    def test_export_failing_in_the_middle_of_a_copy_keeps_previous_content(self):
        (self.root / "kept").mkdir()
        (self.root / "kept" / "file.txt").write_text("previous")
        model = make(TINTO, format="both")
        model.fit(FRAME)
        with no_hard_links(errno.ENOTSUP), fail_copy_of("image_exports.csv"):
            with self.assertRaisesRegex(OSError, "synthetic copy failure"):
                model.transform(FRAME, str(self.root / "kept" / "new" / "out"))
        self.assertEqual([p.relative_to(self.root).as_posix() for p in sorted(self.root.rglob("*"))],
                         ["kept", "kept/file.txt"])


class ParentFolderTests(Base):
    def fail_export(self, target):
        model = make(TINTO, format="both")
        model.fit(FRAME)
        with patch.object(type(model), "_img_to_files", side_effect=OSError("synthetic write failure")):
            with self.assertRaisesRegex(OSError, "synthetic write failure"):
                model.transform(FRAME, str(target))

    def test_own_empty_parents_are_removed(self):
        self.fail_export(self.root / "one" / "two" / "out")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_folders_and_foreign_content_stay(self):
        (self.root / "kept").mkdir()
        self.fail_export(self.root / "kept" / "new" / "out")
        self.assertEqual([p.relative_to(self.root).as_posix() for p in self.root.rglob("*")], ["kept"])

        def plant_and_fail(*args, **kwargs):
            (self.root / "kept" / "shared" / "foreign.txt").write_text("foreign")
            raise OSError("synthetic write failure")

        model = make(TINTO, format="both")
        model.fit(FRAME)
        with patch("numpy.save", side_effect=plant_and_fail):
            with self.assertRaises(OSError):
                model.transform(FRAME, str(self.root / "kept" / "shared" / "out"))
        self.assertEqual((self.root / "kept" / "shared" / "foreign.txt").read_text(), "foreign")
        self.assertFalse((self.root / "kept" / "shared" / "out").exists())


if __name__ == "__main__":
    unittest.main()
