"""Capped candidate-frame folder."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "letterbox_detector"
sys.path.insert(0, str(ROOT))

from candidates import CandidateStore  # noqa: E402


def _frame(value: int = 0) -> np.ndarray:
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[:] = value
    return img


class CandidateStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_flush_writes_sidecar_with_null_label(self) -> None:
        store = CandidateStore(self.root, keep=10)
        store.consider(
            _frame(10),
            {"area": 100, "sharp": 1.5, "open_frame": False, "reasons": ["area"]},
        )
        store.consider(
            _frame(20),
            {
                "area": 400,
                "sharp": 6.0,
                "open_frame": True,
                "reasons": [],
                "classifier_p": 0.91,
                "classifier_open": True,
                "decision_mode": "hybrid",
            },
        )
        written = store.flush("20261201-101500")
        self.assertGreaterEqual(written, 2)
        side = json.loads((self.root / "20261201-101500-best-area.json").read_text())
        self.assertIsNone(side["label"])
        self.assertEqual(side["rules_area"], 400)
        self.assertEqual(side["classifier_p"], 0.91)
        self.assertTrue((self.root / "20261201-101500-best-area.jpg").exists())
        # An open frame is kept as well as the best-area / best-sharp pair.
        self.assertTrue((self.root / "20261201-101500-open-1.json").exists())

    def test_prune_keeps_newest_pairs_only(self) -> None:
        store = CandidateStore(self.root, keep=2, max_bytes=10_000_000)
        for name, area in (
            ("20261201-010000", 1),
            ("20261201-020000", 2),
            ("20261201-030000", 3),
        ):
            store.consider(_frame(area), {"area": area, "sharp": 0.1, "open_frame": False})
            store.flush(name)
        # Each watch writes a best-area pair and a best-sharp pair. keep=2
        # is two pairs, and the oldest stems are removed first, so only the
        # newest watch remains.
        remaining = sorted(p.name for p in self.root.glob("*.jpg"))
        self.assertEqual(
            remaining,
            [
                "20261201-030000-best-area.jpg",
                "20261201-030000-best-sharp.jpg",
            ],
        )

    def test_orphan_files_are_not_deleted(self) -> None:
        store = CandidateStore(self.root, keep=0)
        (self.root).mkdir(parents=True, exist_ok=True)
        (self.root / "notes.txt").write_text("leave me")
        (self.root / "only.json").write_text("{}")
        store.prune()
        self.assertEqual((self.root / "notes.txt").read_text(), "leave me")
        self.assertTrue((self.root / "only.json").exists())

    def test_keep_zero_writes_nothing(self) -> None:
        store = CandidateStore(self.root, keep=0)
        store.consider(_frame(), {"area": 5, "sharp": 1.0, "open_frame": True})
        self.assertEqual(store.flush("20261201-010000"), 0)
        self.assertEqual(list(self.root.glob("*")), [])


if __name__ == "__main__":
    unittest.main()
