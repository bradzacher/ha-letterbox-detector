"""Keep a small set of frames from each watch so the dataset can grow.

The add-on does not label them. Each saved JPEG gets a sidecar JSON
with the rule score and, when the classifier ran, its probability.
``label`` stays null until a person sets it. The trainer skips files
whose label is null.

Only a few frames are kept per watch (best residual, sharpest bar, and
up to two frames that looked open). The folder is capped by count and
by bytes. Oldest files go first.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

log = logging.getLogger("letterbox")

# A handful of full frames is enough to label. The cap is what keeps
# /data from growing the way the watch folders used to.
DEFAULT_KEEP = 80
DEFAULT_MAX_BYTES = 32 * 1024 * 1024


class CandidateStore:
    def __init__(
        self,
        root: Path,
        keep: int = DEFAULT_KEEP,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ):
        self.root = Path(root)
        self.keep = max(0, int(keep))
        self.max_bytes = max(0, int(max_bytes))
        self._best_area = -1
        self._best_area_frame = None
        self._best_area_meta: Optional[dict] = None
        self._best_sharp = -1.0
        self._best_sharp_frame = None
        self._best_sharp_meta: Optional[dict] = None
        self._opens: list[tuple[object, dict]] = []

    def reset(self) -> None:
        self._best_area = -1
        self._best_area_frame = None
        self._best_area_meta = None
        self._best_sharp = -1.0
        self._best_sharp_frame = None
        self._best_sharp_meta = None
        self._opens = []

    def consider(self, frame, result: dict) -> None:
        """Remember the frames from this watch that are worth labelling."""
        if frame is None or self.keep == 0:
            return
        area = int(result.get("area") or 0)
        sharp = float(result.get("sharp") or 0.0)
        meta = _meta_from_result(result)
        if area >= self._best_area:
            self._best_area = area
            self._best_area_frame = frame
            self._best_area_meta = meta
        if sharp >= self._best_sharp:
            self._best_sharp = sharp
            self._best_sharp_frame = frame
            self._best_sharp_meta = meta
        interesting = bool(result.get("open_frame")) or (
            result.get("classifier_p") is not None and float(result["classifier_p"]) >= 0.5
        )
        if interesting and len(self._opens) < 2:
            self._opens.append((frame, meta))

    def flush(self, watch_id: str) -> int:
        """Write the remembered frames and prune the folder. Returns files written."""
        if self.keep == 0 or not watch_id:
            self.reset()
            return 0
        items = []
        if self._best_area_frame is not None and self._best_area_meta is not None:
            items.append(("best-area", self._best_area_frame, self._best_area_meta))
        if self._best_sharp_frame is not None and self._best_sharp_meta is not None:
            items.append(("best-sharp", self._best_sharp_frame, self._best_sharp_meta))
        for i, (frame, meta) in enumerate(self._opens, start=1):
            items.append((f"open-{i}", frame, meta))
        written = 0
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            import cv2

            for kind, frame, meta in items:
                stem = f"{watch_id}-{kind}"
                jpg = self.root / f"{stem}.jpg"
                side = self.root / f"{stem}.json"
                cv2.imwrite(str(jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                payload = {
                    "watch": watch_id,
                    "kind": kind,
                    "label": None,
                    "file": jpg.name,
                    **meta,
                }
                side.write_text(json.dumps(payload, indent=2))
                written += 1
        except Exception as exc:
            log.warning("candidate save failed: %s", type(exc).__name__)
        self.reset()
        self.prune()
        if written:
            log.info("saved %s candidate frame(s) for %s", written, watch_id)
        return written

    def prune(self) -> tuple[int, int]:
        """Drop oldest candidate pairs until count and bytes are under the cap."""
        if not self.root.exists():
            return 0, 0
        pairs = _pairs(self.root)
        removed = 0
        freed = 0

        def _over() -> bool:
            if len(pairs) > self.keep:
                return True
            total = 0
            for jpg, side in pairs:
                total += _size(jpg) + _size(side)
                if total > self.max_bytes:
                    return True
            return False

        while pairs and _over():
            jpg, side = pairs.pop(0)
            freed += _size(jpg) + _size(side)
            for path in (jpg, side):
                try:
                    path.unlink()
                except OSError:
                    pass
            removed += 1
        if removed:
            log.info("pruned %s old candidate(s), freed %s bytes", removed, freed)
        return removed, freed


def _meta_from_result(result: dict) -> dict:
    p = result.get("classifier_p")
    return {
        "rules_open": bool(result.get("open_frame")),
        "rules_area": int(result.get("area") or 0),
        "rules_sharp": round(float(result.get("sharp") or 0.0), 3),
        "rules_reasons": result.get("reasons") or [],
        "classifier_p": None if p is None else round(float(p), 4),
        "classifier_open": result.get("classifier_open"),
        "decision_mode": result.get("decision_mode") or "rules",
    }


def _pairs(root: Path) -> list[tuple[Path, Path]]:
    """JPG/JSON pairs, oldest watch id first. Orphan files are left alone."""
    stems = {}
    for path in root.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".jpg", ".jpeg", ".json"}:
            continue
        stems.setdefault(path.stem, {})[path.suffix.lower()] = path
    pairs = []
    for stem in sorted(stems):
        files = stems[stem]
        jpg = files.get(".jpg") or files.get(".jpeg")
        side = files.get(".json")
        if jpg is not None and side is not None:
            pairs.append((jpg, side))
    return pairs


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0
