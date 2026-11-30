#!/usr/bin/env python3
"""Tests for share watch-folder retention."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "letterbox_detector"
sys.path.insert(0, str(ROOT))

from watch_prune import prune_watch_folders  # noqa: E402


def _make_watch(root: Path, name: str, payload: bytes = b"x") -> Path:
    d = root / name
    d.mkdir()
    (d / "frame.jpg").write_bytes(payload)
    (d / "scores.jsonl").write_text("ok\n")
    return d


class PruneWatchFoldersTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_keeps_newest_n_and_all_files_inside(self) -> None:
        for name in (
            "20261101-010000",
            "20261102-010000",
            "20261103-010000",
            "20261104-010000",
            "20261105-010000",
            "20261106-010000",
        ):
            _make_watch(self.root, name, payload=b"keep-me")
        removed, freed = prune_watch_folders(self.root, keep=3)
        remaining = sorted(p.name for p in self.root.iterdir())
        self.assertEqual(
            remaining,
            ["20261104-010000", "20261105-010000", "20261106-010000"],
        )
        self.assertEqual(removed, 3)
        # Each deleted folder had "keep-me" + "ok\n"
        self.assertEqual(freed, 3 * (len(b"keep-me") + len("ok\n")))
        for name in remaining:
            self.assertEqual((self.root / name / "frame.jpg").read_bytes(), b"keep-me")
            self.assertEqual((self.root / name / "scores.jsonl").read_text(), "ok\n")

    def test_never_deletes_protected_in_progress_folder(self) -> None:
        # protect is the oldest, so it is not in the newest 3.
        for name in (
            "20261101-010000",
            "20261102-010000",
            "20261103-010000",
            "20261104-010000",
        ):
            _make_watch(self.root, name)
        removed, _ = prune_watch_folders(
            self.root, keep=3, protect="20261101-010000"
        )
        remaining = sorted(p.name for p in self.root.iterdir())
        self.assertEqual(
            remaining,
            [
                "20261101-010000",
                "20261102-010000",
                "20261103-010000",
                "20261104-010000",
            ],
        )
        self.assertEqual(removed, 0)

        # With keep=2, the oldest protected folder plus the two newest remain.
        removed, _ = prune_watch_folders(
            self.root, keep=2, protect="20261101-010000"
        )
        remaining = sorted(p.name for p in self.root.iterdir())
        self.assertEqual(
            remaining,
            ["20261101-010000", "20261103-010000", "20261104-010000"],
        )
        self.assertEqual(removed, 1)
        self.assertTrue((self.root / "20261101-010000" / "frame.jpg").exists())

    def test_only_deletes_timestamp_dirs_directly_under_watches(self) -> None:
        _make_watch(self.root, "20261101-010000")
        _make_watch(self.root, "20261102-010000")
        _make_watch(self.root, "20261103-010000")
        _make_watch(self.root, "20261104-010000")
        other_dir = self.root / "notes"
        other_dir.mkdir()
        (other_dir / "readme.txt").write_text("hi")
        (self.root / "2026-11-30").mkdir()
        (self.root / "readme.txt").write_text("leave me")
        # Nested timestamp-shaped folder must not be touched as a top-level candidate
        # and must survive because its parent is not a watch dir we delete.
        nested = other_dir / "20261100-000000"
        nested.mkdir()
        (nested / "x").write_text("y")

        removed, _ = prune_watch_folders(self.root, keep=2)
        remaining = sorted(p.name for p in self.root.iterdir())
        self.assertEqual(
            remaining,
            ["2026-11-30", "20261103-010000", "20261104-010000", "notes", "readme.txt"],
        )
        self.assertEqual(removed, 2)
        self.assertEqual((other_dir / "readme.txt").read_text(), "hi")
        self.assertEqual((nested / "x").read_text(), "y")
        self.assertEqual((self.root / "readme.txt").read_text(), "leave me")

    def test_sorts_by_name_not_mtime(self) -> None:
        older_name = _make_watch(self.root, "20261101-010000")
        newer_name = _make_watch(self.root, "20261102-010000")
        _make_watch(self.root, "20261103-010000")
        # Give the oldest name a newer mtime so mtime sort would keep it.
        older_name.touch()
        import time
        time.sleep(0.01)
        older_name.touch()
        # And the middle name an older mtime.
        import os
        os.utime(newer_name, (0, 0))

        prune_watch_folders(self.root, keep=2)
        remaining = sorted(p.name for p in self.root.iterdir())
        self.assertEqual(remaining, ["20261102-010000", "20261103-010000"])

    def test_keep_zero_deletes_all_except_protect(self) -> None:
        _make_watch(self.root, "20261101-010000")
        _make_watch(self.root, "20261102-010000")
        removed, _ = prune_watch_folders(
            self.root, keep=0, protect="20261102-010000"
        )
        remaining = sorted(p.name for p in self.root.iterdir())
        self.assertEqual(remaining, ["20261102-010000"])
        self.assertEqual(removed, 1)

    def test_missing_dir_is_noop(self) -> None:
        missing = self.root / "nope"
        removed, freed = prune_watch_folders(missing, keep=3)
        self.assertEqual((removed, freed), (0, 0))

    def test_empty_dir_is_noop(self) -> None:
        removed, freed = prune_watch_folders(self.root, keep=3)
        self.assertEqual((removed, freed), (0, 0))
        self.assertTrue(self.root.exists())

    def test_negative_keep_treated_as_zero(self) -> None:
        _make_watch(self.root, "20261101-010000")
        removed, _ = prune_watch_folders(self.root, keep=-5)
        self.assertEqual(removed, 1)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
