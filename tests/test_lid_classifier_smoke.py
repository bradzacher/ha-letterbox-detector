"""The shipped ONNX file loads on CPU and stays inside a 3 fps budget."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "letterbox_detector"
sys.path.insert(0, str(ROOT))

from lid_classifier import LidClassifier, post_roi_jpeg  # noqa: E402
from lid_roi import INPUT_SIZE, crop_lid_roi, to_nchw  # noqa: E402


class LidClassifierSmokeTest(unittest.TestCase):
    def test_crop_and_tensor_shape(self) -> None:
        frame = np.zeros((1200, 1600, 3), dtype=np.uint8)
        frame[400:900, 900:1500] = (20, 20, 20)
        roi = crop_lid_roi(frame)
        self.assertEqual(roi.shape, (INPUT_SIZE, INPUT_SIZE, 3))
        tensor = to_nchw(roi)
        self.assertEqual(tensor.shape, (1, 3, INPUT_SIZE, INPUT_SIZE))
        self.assertEqual(tensor.dtype, np.float32)

    def test_model_loads_and_is_fast_on_two_threads(self) -> None:
        clf = LidClassifier(threads=2)
        self.assertTrue(clf.load(), clf.load_error)
        meta = json.loads((ROOT / "models" / "lid_open.json").read_text())
        self.assertEqual(clf.open_threshold, meta["open_threshold"])
        self.assertEqual(clf._session.get_providers(), ["CPUExecutionProvider"])
        frame = np.random.default_rng(0).integers(0, 255, size=(1200, 1600, 3), dtype=np.uint8)
        for _ in range(5):
            clf.predict(frame)
        samples = []
        for _ in range(20):
            verdict = clf.predict(frame)
            self.assertIsNotNone(verdict)
            self.assertGreaterEqual(verdict.p, 0.0)
            self.assertLessEqual(verdict.p, 1.0)
            self.assertEqual(verdict.source, "cpu")
            samples.append(verdict.latency_ms)
        mean = sum(samples) / len(samples)
        # 3 fps leaves ~330 ms. Two threads should be far under that.
        self.assertLess(mean, 30.0, f"mean latency {mean:.2f} ms")

    def test_explicit_threshold_beats_the_file(self) -> None:
        clf = LidClassifier(threads=1, open_threshold=0.42, near_threshold=0.2)
        self.assertTrue(clf.load(), clf.load_error)
        self.assertEqual(clf.open_threshold, 0.42)
        self.assertEqual(clf.near_threshold, 0.2)

    def test_endpoint_parses_p_and_rejects_a_bad_body(self) -> None:
        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"p": 0.25}'

        with mock.patch("lid_classifier.urllib.request.urlopen", return_value=_Resp()):
            p = post_roi_jpeg("http://127.0.0.1:9/lid", b"jpeg-bytes", token="secret", timeout=0.1)
        self.assertEqual(p, 0.25)
        with mock.patch("lid_classifier.urllib.request.urlopen", return_value=_Resp()):
            # Second response is still the mock's first class; swap the body.
            _Resp.read = lambda self: b'{"open": true}'
            with self.assertRaises(ValueError):
                post_roi_jpeg("http://127.0.0.1:9/lid", b"jpeg-bytes")


if __name__ == "__main__":
    unittest.main()
