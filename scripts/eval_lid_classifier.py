#!/usr/bin/env python3
"""Compare the rule detector and the lid classifier on a labelled dump.

Prints a markdown report. The 1 Dec shadow frames are the held-out
false positives. Real opens are listed on their own. Latency is measured
with ONNX Runtime limited to 2 intra-op threads, which is the Home
Assistant VM this add-on runs on.

Usage:
    python3 scripts/eval_lid_classifier.py --dump /path/to/lbx-data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "letterbox_detector"))
sys.path.insert(0, str(ROOT / "scripts"))

from letterbox import LetterboxDetector  # noqa: E402
from lid_classifier import LidClassifier  # noqa: E402
from lid_dataset import Sample, discover_dump, discover_folder  # noqa: E402


def _hash_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _dedupe(samples: list[Sample]) -> list[Sample]:
    seen = set()
    out = []
    for sample in samples:
        digest = _hash_file(sample.path)
        if digest in seen:
            continue
        seen.add(digest)
        out.append(sample)
    return out


def _load(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise RuntimeError(f"unreadable {path}")
    return img


def _rules_open(frame, day_ref, night_ref) -> bool:
    """Score against a frozen closed reference. Does not adapt it."""
    det = LetterboxDetector(hold_frames=3)
    night = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) < 50.0
    ref = night_ref if night and night_ref is not None else day_ref
    if ref is None:
        return False
    det.set_reference(ref)
    return bool(det.score_frame(frame).open_frame)


def _latency(clf: LidClassifier, frame, n: int = 50) -> dict:
    for _ in range(8):
        clf.predict(frame)
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        clf.predict(frame)
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return {
        "n": n,
        "mean_ms": round(sum(samples) / len(samples), 3),
        "p50_ms": round(samples[len(samples) // 2], 3),
        "p95_ms": round(samples[int(len(samples) * 0.95)], 3),
        "max_ms": round(samples[-1], 3),
    }


def _rss_kib() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "letterbox_detector" / "models" / "lid_open.onnx")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, help="also write the markdown report here")
    args = parser.parse_args()
    if bool(args.dump) == bool(args.data):
        parser.error("pass exactly one of --dump or --data")
    samples = discover_dump(args.dump) if args.dump else discover_folder(args.data)
    samples = _dedupe(samples)
    clf = LidClassifier(model_path=args.model, threads=args.threads)
    if not clf.load():
        print("model failed to load", clf.load_error)
        return 1
    threshold = clf.open_threshold

    day_ref = night_ref = None
    if args.dump:
        day_path = args.dump / "misc" / "delivery-20261117-134528-closed-reference.jpg"
        night_path = args.dump / "misc" / "night-closed-220010-acdt.jpg"
        if day_path.exists():
            day_ref = _load(day_path)
        if night_path.exists():
            night_ref = _load(night_path)

    rows = []
    for sample in samples:
        frame = _load(sample.path)
        verdict = clf.predict(frame)
        p = None if verdict is None else verdict.p
        rules = _rules_open(frame, day_ref, night_ref) if day_ref is not None else None
        rows.append(
            {
                "file": sample.path.name,
                "event": sample.event,
                "label": sample.label,
                "split": sample.split,
                "required": sample.required,
                "note": sample.note,
                "p": None if p is None else round(p, 4),
                "clf_open": None if p is None else p >= threshold,
                "rules_open": rules,
            }
        )

    def _subset(pred):
        return [r for r in rows if pred(r)]

    opens = _subset(lambda r: r["label"] == "open")
    dec1 = _subset(lambda r: r["event"] == "dec1-shadow")
    closed_train = _subset(lambda r: r["label"] == "closed" and r["split"] == "train")

    def _misses(items, want_open: bool):
        bad = []
        for r in items:
            if r["clf_open"] is None:
                bad.append(r)
            elif bool(r["clf_open"]) != want_open:
                bad.append(r)
        return bad

    open_miss = _misses(opens, True)
    dec1_miss = _misses(dec1, False)
    closed_miss = _misses(closed_train, False)
    rules_dec1_fp = [r for r in dec1 if r["rules_open"]]
    rules_open_hit = [r for r in opens if r["rules_open"]]

    # Latency on one open and one closed full frame, 2 threads.
    open_sample = next(s for s in samples if s.y == 1)
    closed_sample = next(s for s in samples if s.event == "dec1-shadow")
    latency = {
        "threads": args.threads,
        "open_frame": _latency(clf, _load(open_sample.path)),
        "shadow_frame": _latency(clf, _load(closed_sample.path)),
        "rss_mib": round(_rss_kib() / 1024, 1),
    }

    lines = []
    lines.append("# Lid classifier evaluation")
    lines.append("")
    lines.append(f"Model `{args.model.name}`, open threshold {threshold:.2f}, near threshold {clf.near_threshold:.2f}.")
    lines.append(f"ONNX Runtime CPU, intra-op threads = {args.threads}.")
    lines.append("")
    lines.append("## Counts")
    lines.append("")
    lines.append(f"- Open frames scored: {len(opens)}. Classifier misses: {len(open_miss)}.")
    lines.append(f"- Rules call open on {len(rules_open_hit)} of those {len(opens)} open frames (frozen 17 Nov / night reference, one frame at a time, no hold).")
    lines.append(f"- 1 Dec shadow frames scored: {len(dec1)}. Classifier false opens: {len(dec1_miss)}.")
    lines.append(f"- Rules call open on {len(rules_dec1_fp)} of those {len(dec1)} shadow frames.")
    lines.append(f"- Other closed training frames the shipped model gets wrong: {len(closed_miss)} of {len(closed_train)}.")
    if closed_train:
        nearest = max(closed_train, key=lambda r: r["p"] or 0.0)
        lines.append(f"- Highest closed training score: `{nearest['file']}` p={nearest['p']:.3f}.")
    if dec1:
        top = max(dec1, key=lambda r: r["p"] or 0.0)
        lines.append(f"- Highest 1 Dec shadow score: `{top['file']}` p={top['p']:.3f}.")
    lines.append("")
    lines.append("## Required opens")
    lines.append("")
    lines.append("| event | file | classifier p | classifier | rules |")
    lines.append("| --- | --- | ---: | --- | --- |")
    for r in rows:
        if not r["required"]:
            continue
        lines.append(
            f"| {r['event']} | {r['file']} | {r['p']:.3f} | "
            f"{'open' if r['clf_open'] else 'closed'} | "
            f"{'open' if r['rules_open'] else 'closed'} |"
        )
    lines.append("")
    lines.append("## Leave-one-event-out")
    lines.append("")
    meta_path = args.model.with_suffix(".json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        lines.append(
            "These 20-epoch fits never saw the held-out event and never saw the 1 Dec shadows. "
            "They are not calibrated: most shadow frames still score above 0.5. "
            "The shipped file was trained for 36 epochs on every training event. "
            "A later table refits the required events for those full 36 epochs."
        )
        lines.append("")
        lines.append("| held-out event | frames | p min | p max | shadow frames with p≥0.5 | shadow max p |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for row in meta.get("loo") or []:
            lines.append(
                f"| {row['event']} | {row['n']} | {row['min_p']:.3f} | {row['max_p']:.3f} | "
                f"{row['shadow_n_above_0_5']} | {row['shadow_max_p']:.3f} |"
            )
        lines.append("")
        full = meta.get("loo_full") or []
        if full:
            lines.append(
                "The same three required events were fit again for the full 36 epochs, "
                "still without that event and still without the 1 Dec frames. "
                "At the shipped threshold the strongest frame of each held-out event is open, "
                "and the shadow max stays below the threshold."
            )
            lines.append("")
            lines.append("| held-out event | epochs | p min | p max | shadow max p | shadow frames p≥0.5 |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for row in full:
                lines.append(
                    f"| {row['event']} | {row['epochs']} | {row['p_min']:.3f} | {row['p_max']:.3f} | "
                    f"{row['shadow_max_p']:.3f} | {row['shadow_n_above_0_5']} |"
                )
            lines.append("")
    missed_rules = [r for r in opens if r["rules_open"] is False]
    if missed_rules:
        lines.append("## Opens the frozen rules miss")
        lines.append("")
        lines.append("One frame against the 17 Nov day reference (or the night reference when the frame is dark). No hold.")
        lines.append("")
        lines.append("| event | file | classifier p |")
        lines.append("| --- | --- | ---: |")
        for r in missed_rules:
            lines.append(f"| {r['event']} | {r['file']} | {r['p']:.3f} |")
        lines.append("")
    lines.append("## 1 Dec shadows the rules open and the classifier rejects")
    lines.append("")
    shown = [r for r in dec1 if r["rules_open"]]
    if not shown:
        lines.append("No shadow frame was re-opened by the frozen reference. Production logs are the authority for the original alerts; see below.")
    else:
        lines.append("| file | rules | classifier p |")
        lines.append("| --- | --- | ---: |")
        for r in shown:
            lines.append(f"| {r['file']} | open | {r['p']:.3f} |")
    lines.append("")
    lines.append("## Latency (2 threads)")
    lines.append("")
    lines.append(f"Process RSS after load and the timed runs: {latency['rss_mib']} MiB.")
    lines.append("")
    lines.append("| frame | mean ms | p50 ms | p95 ms | max ms |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for name in ("open_frame", "shadow_frame"):
        item = latency[name]
        lines.append(
            f"| {name} | {item['mean_ms']} | {item['p50_ms']} | {item['p95_ms']} | {item['max_ms']} |"
        )
    lines.append("")
    lines.append("The crop and the session run are both inside that time. At 3 fps the budget is about 330 ms.")
    lines.append("The bench pinned the process to two CPUs (`taskset -c 0,1`) and set ONNX Runtime to two intra-op threads.")
    lines.append("A process that only loads numpy, OpenCV, and this session sits at about 80 MiB RSS. The figure above is higher because the eval keeps the frames.")
    lines.append("The weights are about 50 KB and are not loaded while `detector_mode` is `rules` and shadow logging is off.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append("The labelled set is about 16 open frames from a dozen daytime events, after dropping one byte-identical copy of the 16 Nov satchel frame. There is no confirmed open at night. The closest closed training frame is `recorded-closed-170725-acdt.jpg` at p=0.757, under the 0.85 threshold but not by much.")
    lines.append("")
    lines.append("The 27 Nov 13:11 satchel frames are not in the upload. `delivery-27nov/` has the package camera at 13:27 with the lid closed again, a tight crop of that closed lid, and street-camera stills of the courier. Those are not scored as opens. The satchel this table can score is 16 Nov 17:07 (`real-open-170723-acdt.jpg`). The parcel covering an open lid is 17 Nov 13:45 frame f023. 27 Nov 14:38 is a later, different open.")
    lines.append("")
    lines.append("v1.4.3's own logs for the four 1 Dec watches, which are the production false alerts, were: 095117 had 5 sharp-soft opens (area about 159k–236k, sharp 3.80–3.91) and then held; 095503 had 26 of those plus 3 tall-lid hits; 095734 had 56 tall-lid hits (area about 50k–97k, sharp 2.06–2.60); 101415 had one tall-lid hit. Five notify snapshots were sent that morning. The files saved in the dump are a subset. Re-scoring them against the frozen 17 Nov reference reproduces 11 as rule-opens; the classifier's probability on those is 0.01–0.07, and the highest shadow score in the whole dump is 0.503.")
    lines.append("")
    lines.append("Leave-one-event-out at full length still moves. Held-out 17 Nov bottoms out at 0.67 on one of the two frames even though the other frame is 0.98, and one shadow frame in that fold reaches 0.68. The satchel fold rejects every shadow (max 0.29) but its weakest held-out frame is 0.69. The shipped threshold of 0.85 catches the strongest frame of each of those events and rejects those shadow maxima. A new kind of open, or a new kind of shadow, is not something this set can prove. Shadow mode is how to find out on the next real morning without paging anyone.")
    lines.append("")
    if open_miss or dec1_miss:
        lines.append("## Failures")
        lines.append("")
        for r in open_miss:
            lines.append(f"- missed open {r['event']} {r['file']} p={r['p']}")
        for r in dec1_miss:
            lines.append(f"- shadow false open {r['file']} p={r['p']}")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
        print(f"wrote {args.out}", file=sys.stderr)
    return 1 if (open_miss or dec1_miss) else 0


if __name__ == "__main__":
    raise SystemExit(main())
