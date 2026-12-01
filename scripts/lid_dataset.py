"""Label layout for the lid classifier.

Two ways to point the trainer at pictures. Neither path is committed;
the package-camera frames show the front gate.

1. A folder of JPEGs laid out by hand::

       dataset/open/<event>/*.jpg
       dataset/closed/<event>/*.jpg
       dataset/labels.jsonl          # optional, one object per line

   ``labels.jsonl`` overrides the folder name. Each line is::

       {"path": "open/nov17/f022.jpg", "label": "open", "event": "nov17-1345",
        "split": "train", "note": ""}

   ``split`` is ``train``, ``eval`` (scored, never trained on), or
   ``exclude``. ``label`` is ``open`` or ``closed``. Files with
   ``"label": null`` are skipped. That is what the add-on's candidate
   folder writes until someone fills the label in.

2. The research dump this prototype was tuned on (misc/, delivery-27nov/,
   shadow-fp-1dec/). ``discover_dump`` knows those filenames. The 1 Dec
   shadow false positives are ``split=eval`` so they are not trained on.
   Street-camera stills, Protect thumbs, and the side-by-side composite
   are excluded. They are not the package camera.

The 27 Nov 13:11 satchel frames are not in that dump. The package stills
taken at 13:27 are the lid closed again, and the Protect thumb is the
street camera.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# filename -> (event, note, required)
# required events are the ones the eval must catch on the shipped model.
OPENS = {
    "delivery-20261117-134537-lid-open-f022.jpg": (
        "nov17-1345",
        "17 Nov 13:45 lid open",
        True,
    ),
    "delivery-20261117-134538-lid-open-f023.jpg": (
        "nov17-1345",
        "17 Nov 13:45 parcel over the open lid",
        True,
    ),
    "real-open-170723-acdt.jpg": (
        "nov16-1707",
        "16 Nov 17:07 AusPost satchel in the open box",
        True,
    ),
    "recorded-open-170723-acdt.jpg": (
        "nov16-1707",
        "16 Nov 17:07 satchel, second save of the same moment",
        True,
    ),
    "recorded-open-170724-acdt.jpg": (
        "nov16-1707",
        "16 Nov 17:07 lid open, satchel moving out",
        True,
    ),
    "recorded-opening-170722-acdt.jpg": (
        "nov16-1707",
        "16 Nov 17:07 lid swinging, parcel motion-blurred",
        True,
    ),
    "20261117_070142.jpg": ("nov17-0701", "17 Nov 07:01 lid open", True),
    "20261117_200446.jpg": (
        "nov17-2004",
        "17 Nov 20:04 lid open, finger over the lens",
        False,
    ),
    "20261118_133742.jpg": ("nov18-1337", "18 Nov cardboard box over the open lid", False),
    "20261121_193505.jpg": ("nov21-1935", "21 Nov lid open", False),
    "20261121_194940.jpg": ("nov21-1949", "21 Nov lid open with a parcel", False),
    "20261123_121457.jpg": ("nov23-1214", "23 Nov lid open, courier", False),
    "20261123_161310.jpg": ("nov23-1613", "23 Nov lid open with a box", False),
    "20261126_114422.jpg": ("nov26-1144", "26 Nov lid open", False),
    "20261126_184704.jpg": ("nov26-1847", "26 Nov lid open with a parcel", False),
    "20261127_143843.jpg": (
        "nov27-1438",
        "27 Nov 14:38 lid open. Not the 13:11 satchel miss; those frames were not kept",
        True,
    ),
    "20261130_105841.jpg": ("nov30-1058", "30 Nov lid open", False),
}

CLOSEDS = {
    "delivery-20261117-134528-closed-reference.jpg": ("closed-day", "17 Nov closed reference"),
    "delivery-20261117-134725-last-frame.jpg": ("closed-day", "17 Nov lid closed after the delivery"),
    "recorded-closed-170710-acdt.jpg": ("closed-day", "16 Nov closed"),
    "recorded-closed-170725-acdt.jpg": ("closed-day", "16 Nov closed"),
    "recorded-closed-170729-acdt.jpg": ("closed-day", "16 Nov closed"),
    "live-package-173135-acdt.jpg": ("closed-day", "afternoon closed"),
    "live-package-173142-acdt.jpg": ("closed-day", "afternoon closed"),
    "live-package-173149-acdt.jpg": ("closed-day", "afternoon closed"),
    "live-package-173156-acdt.jpg": ("closed-day", "afternoon closed"),
    "night-closed-220010-acdt.jpg": ("closed-night", "night closed"),
    "night-closed-220013-acdt.jpg": ("closed-night", "night closed"),
    "fp-headlights-203818-acdt.jpg": ("closed-headlight", "headlight wash, lid closed"),
    "fp-headlights-211514-acdt.jpg": ("closed-headlight", "headlight wash, lid closed"),
    "20261116_203818.jpg": ("closed-headlight", "notify copy of the headlight wash"),
    "20261116_211514.jpg": ("closed-headlight", "notify copy of the headlight wash"),
    "20261123_093932.jpg": ("closed-shadow-nov23", "23 Nov tree shadow, lid closed"),
    "20261123_142428.jpg": ("closed-person", "person at the box, lid closed"),
    "delivery-20261127-1311-now-package-20261127-132753.jpg": (
        "nov27-after",
        "27 Nov 13:27 package camera, lid closed again",
    ),
}


@dataclass
class Sample:
    path: Path
    label: str
    event: str
    split: str
    note: str = ""
    required: bool = False

    @property
    def y(self) -> int:
        return 1 if self.label == "open" else 0


def discover_dump(root: Path) -> list[Sample]:
    """Label the research dump. Unknown package frames are excluded."""
    root = Path(root)
    samples: list[Sample] = []
    for path in sorted(root.rglob("*.jpg")):
        sample = _label_dump_file(root, path)
        if sample is not None:
            samples.append(sample)
    return samples


def discover_folder(root: Path) -> list[Sample]:
    """Label dataset/open and dataset/closed, then apply labels.jsonl."""
    root = Path(root)
    samples: list[Sample] = []
    for label, folder in (("open", "open"), ("closed", "closed")):
        base = root / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.jpg")):
            event = path.parent.name if path.parent != base else "unspecified"
            samples.append(
                Sample(path=path, label=label, event=event, split="train", note="folder")
            )
    overrides = _read_jsonl(root / "labels.jsonl")
    by_path = {str(s.path.relative_to(root)): s for s in samples}
    for row in overrides:
        rel = str(row.get("path") or "")
        full = root / rel
        label = row.get("label")
        if label not in ("open", "closed"):
            by_path.pop(rel, None)
            continue
        sample = Sample(
            path=full,
            label=label,
            event=str(row.get("event") or "unspecified"),
            split=str(row.get("split") or "train"),
            note=str(row.get("note") or ""),
            required=bool(row.get("required")),
        )
        by_path[rel] = sample
    return [s for s in by_path.values() if s.path.exists() and s.split != "exclude"]


def _label_dump_file(root: Path, path: Path) -> Optional[Sample]:
    rel = path.relative_to(root).as_posix()
    name = path.name
    if name in OPENS:
        event, note, required = OPENS[name]
        return Sample(path, "open", event, "train", note, required)
    if "/20261201-" in f"/{rel}" or name.startswith("20261201_"):
        return Sample(
            path,
            "closed",
            "dec1-shadow",
            "eval",
            "1 Dec tree-shadow false positive, lid closed",
            False,
        )
    if name in CLOSEDS:
        event, note = CLOSEDS[name]
        return Sample(path, "closed", event, "train", note, False)
    if name.startswith("package-") and name.endswith(".jpg"):
        return Sample(path, "closed", "closed-thumb", "train", "low-res closed thumb", False)
    return None


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows
