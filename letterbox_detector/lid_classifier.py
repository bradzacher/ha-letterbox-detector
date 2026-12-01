"""Local lid classifier.

The shipped model is a tiny depthwise network on a 128x128 crop of the
letterbox mouth. Inference is ONNX Runtime on CPU, with the session
capped at two threads and spinning disabled so a 2-vCPU Home Assistant
VM is not pinned between the 3 fps frames.

The model is loaded only when a mode other than ``rules`` asks for it,
or when shadow logging is on. Default installs never import onnxruntime.

If ``endpoint`` is set, the crop JPEG is POSTed there first and the
local model is the fallback. The endpoint is optional and off unless
configured. See the add-on README for the request contract.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import numpy as np

from lid_roi import INPUT_SIZE, crop_lid_roi, to_nchw

log = logging.getLogger("letterbox")

_HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = _HERE / "models" / "lid_open.onnx"
DEFAULT_META = _HERE / "models" / "lid_open.json"
# Two intra-op threads matches the Home Assistant VM (2 vCPU). Spinning
# is disabled so those threads sleep between frames instead of burning
# the cores HA itself needs.
DEFAULT_THREADS = 2
DEFAULT_OPEN_THRESHOLD = 0.50
DEFAULT_NEAR_THRESHOLD = 0.35
DEFAULT_ENDPOINT_TIMEOUT = 0.15


@dataclass
class LidVerdict:
    p: float
    source: str
    latency_ms: float

    @property
    def open(self) -> bool:
        return self.p >= DEFAULT_OPEN_THRESHOLD


class LidClassifier:
    def __init__(
        self,
        model_path: Optional[os.PathLike] = None,
        threads: int = DEFAULT_THREADS,
        endpoint: str = "",
        endpoint_token: str = "",
        endpoint_timeout: float = DEFAULT_ENDPOINT_TIMEOUT,
        open_threshold: Optional[float] = None,
        near_threshold: Optional[float] = None,
    ):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL
        self.meta_path = self.model_path.with_suffix(".json")
        if not self.meta_path.exists() and DEFAULT_META.exists() and self.model_path == DEFAULT_MODEL:
            self.meta_path = DEFAULT_META
        self.threads = max(1, int(threads))
        self.endpoint = (endpoint or "").strip()
        self.endpoint_token = endpoint_token or ""
        self.endpoint_timeout = float(endpoint_timeout)
        self._threshold_from_caller = open_threshold is not None
        self._near_from_caller = near_threshold is not None
        self.open_threshold = DEFAULT_OPEN_THRESHOLD if open_threshold is None else float(open_threshold)
        self.near_threshold = DEFAULT_NEAR_THRESHOLD if near_threshold is None else float(near_threshold)
        self._session = None
        self._input_name = "image"
        self._output_name = "logit"
        self._ready = False
        self._endpoint_fail_log = 0.0
        self.load_error = ""

    @property
    def ready(self) -> bool:
        return self._ready or bool(self.endpoint)

    def load(self) -> bool:
        """Load the ONNX model. Returns False if the file or runtime is missing."""
        meta = _read_meta(self.meta_path)
        if meta:
            self._input_name = str(meta.get("input_name") or self._input_name)
            self._output_name = str(meta.get("output_name") or self._output_name)
            # Options and an explicit constructor argument win. Otherwise
            # use the threshold written next to the weights.
            if not self._threshold_from_caller and meta.get("open_threshold") is not None:
                self.open_threshold = float(meta["open_threshold"])
            if not self._near_from_caller and meta.get("near_threshold") is not None:
                self.near_threshold = float(meta["near_threshold"])
        if not self.model_path.exists():
            self.load_error = "model_missing"
            log.warning("lid classifier model missing at %s", self.model_path.name)
            return False
        # Set before the first onnxruntime import. A later change does
        # not shrink a pool that was already created.
        os.environ["OMP_NUM_THREADS"] = str(self.threads)
        os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
        try:
            import onnxruntime as ort
        except ImportError:
            self.load_error = "onnxruntime_missing"
            log.warning("onnxruntime is not installed; lid classifier disabled")
            return False
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = True
        so.enable_cpu_mem_arena = True
        # Don't spin between the 3 fps frames. HA shares these vCPUs.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        try:
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            self.load_error = type(exc).__name__
            log.warning("lid classifier failed to load: %s", type(exc).__name__)
            return False
        self._ready = True
        # Warm the arena so the first watched frame is not the slow one.
        try:
            dummy = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
            self._run_local(dummy)
        except Exception:
            pass
        log.info(
            "lid classifier loaded threads=%s endpoint=%s",
            self.threads,
            "set" if self.endpoint else "off",
        )
        return True

    def predict(self, bgr: np.ndarray) -> Optional[LidVerdict]:
        """Return the open probability, or None if nothing could run."""
        if bgr is None or getattr(bgr, "size", 0) == 0:
            return None
        try:
            roi = crop_lid_roi(bgr)
        except Exception:
            return None
        if self.endpoint:
            verdict = self._run_endpoint(roi)
            if verdict is not None:
                return verdict
        if self._session is None:
            return None
        t0 = time.perf_counter()
        p = self._run_local(roi)
        if p is None:
            return None
        return LidVerdict(p=p, source="cpu", latency_ms=(time.perf_counter() - t0) * 1000.0)

    def _run_local(self, roi_bgr: np.ndarray) -> Optional[float]:
        if self._session is None:
            return None
        try:
            tensor = to_nchw(roi_bgr)
            out = self._session.run([self._output_name], {self._input_name: tensor})
            logit = float(np.asarray(out[0]).reshape(-1)[0])
        except Exception as exc:
            log.warning("lid classifier inference failed: %s", type(exc).__name__)
            return None
        return _sigmoid(logit)

    def _run_endpoint(self, roi_bgr: np.ndarray) -> Optional[LidVerdict]:
        t0 = time.perf_counter()
        try:
            import cv2

            ok, buf = cv2.imencode(".jpg", roi_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return None
            p = post_roi_jpeg(
                self.endpoint,
                buf.tobytes(),
                token=self.endpoint_token,
                timeout=self.endpoint_timeout,
            )
        except Exception as exc:
            self._log_endpoint_failure(exc)
            return None
        return LidVerdict(p=p, source="endpoint", latency_ms=(time.perf_counter() - t0) * 1000.0)

    def _log_endpoint_failure(self, exc: BaseException) -> None:
        now = time.time()
        if now - self._endpoint_fail_log < 30:
            return
        self._endpoint_fail_log = now
        log.warning(
            "classifier endpoint %s failed (%s); using local model if loaded",
            _redact_endpoint(self.endpoint),
            type(exc).__name__,
        )


def post_roi_jpeg(url: str, jpeg: bytes, token: str = "", timeout: float = DEFAULT_ENDPOINT_TIMEOUT) -> float:
    """POST a lid-crop JPEG. The body comes back as JSON with a ``p`` field."""
    headers = {"Content-Type": "image/jpeg", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=jpeg, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
    except urllib.error.URLError:
        raise
    body = json.loads(payload.decode("utf-8"))
    if not isinstance(body, dict) or "p" not in body:
        raise ValueError("endpoint_missing_p")
    p = float(body["p"])
    if p < 0.0 or p > 1.0:
        raise ValueError("endpoint_p_out_of_range")
    return p


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    z = np.exp(x)
    return float(z / (1.0 + z))


def _read_meta(path: Path) -> dict:
    try:
        if path.exists():
            return json.loads(path.read_text())
    except Exception:
        return {}
    return {}


def _redact_endpoint(url: str) -> str:
    try:
        p = urlparse(url)
        return f"{p.scheme}://{p.netloc}{p.path}"
    except Exception:
        return "<endpoint>"


def classifier_from_options(opts: dict) -> Optional[LidClassifier]:
    """Build and load a classifier when this install is configured to use one.

    Returns None when detector_mode is rules and shadow logging is off
    and no endpoint is set, so the default install does not load the
    runtime or the weights.
    """
    mode = str(opts.get("detector_mode") or "rules").strip().lower()
    shadow = bool(opts.get("classifier_shadow"))
    endpoint = str(opts.get("classifier_endpoint") or "").strip()
    if mode == "rules" and not shadow and not endpoint:
        return None
    raw_model = str(opts.get("classifier_model") or "").strip()
    threads = int(opts.get("classifier_threads") or DEFAULT_THREADS)
    timeout = float(opts.get("classifier_endpoint_timeout") or DEFAULT_ENDPOINT_TIMEOUT)
    open_th = opts.get("classifier_threshold")
    near_th = opts.get("classifier_near_threshold")
    clf = LidClassifier(
        model_path=raw_model or None,
        threads=threads,
        endpoint=endpoint,
        endpoint_token=str(opts.get("classifier_endpoint_token") or ""),
        endpoint_timeout=timeout,
        open_threshold=None if open_th is None else float(open_th),
        near_threshold=None if near_th is None else float(near_th),
    )
    meta = _read_meta(clf.meta_path)
    if open_th is None and meta.get("open_threshold") is not None:
        clf.open_threshold = float(meta["open_threshold"])
    if near_th is None and meta.get("near_threshold") is not None:
        clf.near_threshold = float(meta["near_threshold"])
    if clf.model_path.exists():
        clf.load()
    elif not endpoint:
        log.warning("classifier requested but model file is missing; staying on rules")
    else:
        log.info("classifier endpoint configured without a local model")
    return clf
