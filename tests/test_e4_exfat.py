"""Real ``format='both'`` export on an exFAT volume (run by ``run_e4.sh ... exfat``)."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e4_support import Base, make, synthetic_frame  # noqa: E402
from test_e4_files import fail_copy_of, fail_publication_of  # noqa: E402
from TINTOlib.tinto import TINTO  # noqa: E402
from TINTOlib.utils import image_io  # noqa: E402

FRAME = synthetic_frame(5, 6, 171)


def contents(folder) -> dict:
    """Files under ``folder``; macOS keeps attributes in ``._*`` files on exFAT."""
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file() and not p.name.startswith("._")
    }


class ExfatTests(Base):
    def setUp(self):
        super().setUp()
        mount = os.environ.get("E4_EXFAT_DIR")
        if not mount:
            self.skipTest("HOLD_COVERAGE: E4_EXFAT_DIR not set (use run_e4.sh ... exfat)")
        self.volume = Path(tempfile.mkdtemp(prefix="e4-", dir=mount))
        self.addCleanup(shutil.rmtree, self.volume, ignore_errors=True)

    def model(self):
        model = make(TINTO, format="both")
        model.fit(FRAME)
        return model

    def test_volume_has_no_hard_links(self):
        source = self.volume / "source"
        source.write_bytes(b"x")
        with self.assertRaises(OSError) as caught:
            os.link(source, self.volume / "link")
        self.assertIn(caught.exception.errno, image_io._NO_HARDLINK_ERRNOS)

    def test_write_matches_a_volume_with_hard_links(self):
        model = self.model()
        reference = self.export(model, FRAME)
        model.transform(FRAME, str(self.volume / "out"))
        self.assertEqual(contents(self.volume / "out"), contents(reference))

    def test_existing_destination_is_not_replaced(self):
        (self.volume / "b").write_bytes(b"foreign")
        pairs = [(self.volume / name, lambda p: p.write_bytes(b"new")) for name in ("a", "b")]
        with self.assertRaises(FileExistsError):
            image_io._atomic_group(pairs, overwrite=False)
        self.assertEqual(contents(self.volume), {"b": b"foreign"})

    def test_rollback_removes_the_whole_export(self):
        model = self.model()
        out = self.volume / "new" / "out"
        with fail_publication_of("image_exports.csv", "synthetic manifest failure"):
            with self.assertRaisesRegex(OSError, "synthetic manifest failure"):
                model.transform(FRAME, str(out))
        self.assertEqual(contents(self.volume), {})

    def test_failure_in_the_middle_of_a_copy(self):
        (self.volume / "keep").write_bytes(b"previous")
        model = self.model()
        with fail_copy_of("image_exports.csv"):
            with self.assertRaisesRegex(OSError, "synthetic copy failure"):
                model.transform(FRAME, str(self.volume / "new" / "out"))
        self.assertEqual(contents(self.volume), {"keep": b"previous"})
        self.assertFalse((self.volume / "new").exists())


if __name__ == "__main__":
    unittest.main()
