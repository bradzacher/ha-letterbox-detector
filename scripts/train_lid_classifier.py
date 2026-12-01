#!/usr/bin/env python3
"""Train the lid-open classifier and export it to ONNX.

The network is intentionally small: a few depthwise layers on a 128x128
crop. With about a dozen open events, a large pretrained backbone mostly
memorizes who was standing at the gate. This one is biased toward the
thing that is stable across deliveries: the mouth of the box is either
the usual plants and pavers, or it is filled by the lid or a parcel.

Augmentation does the work the missing frames cannot. Closed frames get
synthetic tree shadows, brightness swings, and blur. Open frames are
also pasted onto other closed backgrounds so the model cannot key off
one courier's clothes or one time of day.

The 1 Dec shadow frames are not in the training split. Leave-one-event-out
is printed before the shipped weights are fit, so a held-out delivery can
be compared with the in-sample numbers.

Usage:
    python3 scripts/train_lid_classifier.py --dump /path/to/lbx-data --out letterbox_detector/models
    python3 scripts/train_lid_classifier.py --data /path/to/dataset --out letterbox_detector/models
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "letterbox_detector"))
sys.path.insert(0, str(ROOT / "scripts"))

from lid_dataset import Sample, discover_dump, discover_folder  # noqa: E402
from lid_roi import INPUT_SIZE, crop_lid_roi, to_nchw  # noqa: E402

import torch
import torch.nn as nn


class LidNet(nn.Module):
    """Depthwise stack. About 20k parameters, one logit."""

    def __init__(self) -> None:
        super().__init__()

        def dw(cin: int, cout: int, stride: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False),
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=False),
            )

        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=False),
            dw(24, 40, 2),
            dw(40, 64, 2),
            dw(64, 96, 2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(96, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        return self.fc(h.flatten(1)).squeeze(1)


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


def _load(samples: list[Sample]) -> list[tuple[Sample, np.ndarray]]:
    loaded = []
    for sample in samples:
        img = cv2.imread(str(sample.path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            print(f"skip unreadable {sample.path}", flush=True)
            continue
        # The network only sees a 128px crop. Augmenting the full
        # 1600x1200 frame is wasted work on a CPU train.
        h, w = img.shape[:2]
        if w > 640:
            img = cv2.resize(img, (640, max(1, int(round(h * 640 / w)))), interpolation=cv2.INTER_AREA)
        loaded.append((sample, img))
    return loaded


def _shadow(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Multiplicative dappled shade. Texture stays; a solid lid would not."""
    h, w = img.shape[:2]
    gh = int(rng.integers(8, 18))
    gw = int(rng.integers(10, 22))
    field = rng.random((gh, gw), dtype=np.float32)
    field = cv2.GaussianBlur(field, (0, 0), float(rng.uniform(0.5, 1.6)))
    field = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
    field -= field.min()
    field /= float(field.max() + 1e-6)
    if rng.random() < 0.5:
        yy, xx = np.mgrid[0:h, 0:w]
        ang = float(rng.uniform(0, np.pi))
        proj = xx * np.cos(ang) + yy * np.sin(ang)
        period = float(rng.uniform(16, 80))
        stripes = 0.55 + 0.45 * np.sin(proj / period).astype(np.float32)
        field = np.clip(0.5 * field + 0.5 * stripes, 0, 1)
    dark = float(rng.uniform(0.28, 0.75))
    gain = (dark + (1.0 - dark) * field).astype(np.float32)
    out = np.clip(img.astype(np.float32) * gain[..., None], 0, 255)
    return out.astype(np.uint8)


def _photometric(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float32)
    x *= float(rng.uniform(0.55, 1.45))
    mean = float(x.mean())
    x = (x - mean) * float(rng.uniform(0.75, 1.30)) + mean
    shift = rng.normal(0, 8, size=(1, 1, 3)).astype(np.float32)
    x = x + shift
    x = np.clip(x, 0, 255)
    gamma = float(rng.uniform(0.65, 1.55))
    x = 255.0 * np.power(x / 255.0, gamma)
    if rng.random() < 0.35:
        x += rng.normal(0, float(rng.uniform(2, 10)), size=x.shape).astype(np.float32)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        k = int(rng.choice([3, 5]))
        x = cv2.GaussianBlur(x, (k, k), 0)
    return x


def _paste_mouth(closed: np.ndarray, opened: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Drop the right-hand mouth of an open frame onto a closed one."""
    h, w = closed.shape[:2]
    src = opened if opened.shape[:2] == (h, w) else cv2.resize(opened, (w, h), interpolation=cv2.INTER_AREA)
    x = int(w * float(rng.uniform(0.56, 0.72)))
    out = closed.copy()
    strip_w = w - x
    alpha = np.ones((h, strip_w), dtype=np.float32)
    feather = max(6, int(w * 0.025))
    alpha[:, :feather] = np.linspace(0.0, 1.0, feather, dtype=np.float32)[None, :]
    # The raised lid does not always reach the top of the frame.
    top = int(h * float(rng.uniform(0.0, 0.18)))
    if top > 1:
        alpha[:top, :] *= np.linspace(0.0, 1.0, top, dtype=np.float32)[:, None]
    blended = out[:, x:].astype(np.float32) * (1.0 - alpha[..., None])
    blended += src[:, x:].astype(np.float32) * alpha[..., None]
    out[:, x:] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _jitter(rng: np.random.Generator) -> tuple[float, float, float, float]:
    return (
        float(rng.uniform(-0.06, 0.06)),
        float(rng.uniform(-0.06, 0.08)),
        float(rng.uniform(-0.02, 0.0)),
        float(rng.uniform(-0.02, 0.0)),
    )


def _make_view(
    img: np.ndarray,
    label: int,
    rng: np.random.Generator,
    closed_pool: list[np.ndarray],
    open_pool: list[np.ndarray],
) -> np.ndarray:
    view = img
    if label == 1 and open_pool and closed_pool and rng.random() < 0.35:
        view = _paste_mouth(closed_pool[int(rng.integers(0, len(closed_pool)))], img, rng)
    roi = crop_lid_roi(view, jitter=_jitter(rng))
    # Shadows and exposure land on the crop. A real shadow multiplies
    # texture; it does not replace the mouth with a smooth lid.
    if label == 0 and rng.random() < 0.65:
        roi = _shadow(roi, rng)
    elif label == 1 and rng.random() < 0.25:
        roi = _shadow(roi, rng)
    roi = _photometric(roi, rng)
    return to_nchw(roi)


def _batch(
    rows: list[tuple[Sample, np.ndarray]],
    closed_pool: list[np.ndarray],
    open_pool: list[np.ndarray],
    rng: np.random.Generator,
    batch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    opens = [r for r in rows if r[0].y == 1]
    closeds = [r for r in rows if r[0].y == 0]
    xs = []
    ys = []
    half = batch // 2
    for _ in range(half):
        sample, img = opens[int(rng.integers(0, len(opens)))]
        xs.append(_make_view(img, 1, rng, closed_pool, open_pool))
        ys.append(1.0)
        sample, img = closeds[int(rng.integers(0, len(closeds)))]
        xs.append(_make_view(img, 0, rng, closed_pool, open_pool))
        ys.append(0.0)
    x = torch.from_numpy(np.concatenate(xs, axis=0))
    y = torch.tensor(ys, dtype=torch.float32)
    return x, y


def _score_images(model: LidNet, rows: list[tuple[Sample, np.ndarray]]) -> list[float]:
    model.eval()
    probs = []
    with torch.no_grad():
        for _sample, img in rows:
            roi = crop_lid_roi(img)
            tensor = torch.from_numpy(to_nchw(roi))
            logit = model(tensor)
            probs.append(float(torch.sigmoid(logit)[0]))
    return probs


# Night, headlight wash, and a real tree-shadow closed frame are the
# lookalikes. Repeat them so a random batch actually contains one.
_HARD_CLOSED = {"closed-night", "closed-headlight", "closed-shadow-nov23", "closed-person"}


def _emphasize(rows: list[tuple[Sample, np.ndarray]]) -> list[tuple[Sample, np.ndarray]]:
    out: list[tuple[Sample, np.ndarray]] = []
    for sample, img in rows:
        reps = 4 if sample.y == 0 and sample.event in _HARD_CLOSED else 1
        out.extend([(sample, img)] * reps)
    return out


def _fit(
    rows: list[tuple[Sample, np.ndarray]],
    *,
    epochs: int,
    steps: int,
    batch: int,
    seed: int,
) -> LidNet:
    rng = np.random.default_rng(seed)
    fit_rows = _emphasize(rows)
    closed_pool = [img for sample, img in fit_rows if sample.y == 0]
    open_pool = [img for sample, img in fit_rows if sample.y == 1]
    rows = fit_rows
    model = LidNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for epoch in range(epochs):
        # Cosine decay down to 1e-4. Short runs still move off the start.
        lr = 1e-4 + 0.5 * (1e-3 - 1e-4) * (1 + np.cos(np.pi * epoch / max(1, epochs)))
        for group in opt.param_groups:
            group["lr"] = float(lr)
        total = 0.0
        for _ in range(steps):
            xb, yb = _batch(rows, closed_pool, open_pool, rng, batch)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.detach())
        if epoch == 0 or epoch == epochs - 1 or (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch + 1}/{epochs} loss {total / steps:.4f} lr {lr:.5f}", flush=True)
    model.eval()
    return model


def _split_events(rows: list[tuple[Sample, np.ndarray]]) -> list[str]:
    events = []
    for sample, _img in rows:
        if sample.y == 1 and sample.event not in events:
            events.append(sample.event)
    return events


def _loo(
    train_rows: list[tuple[Sample, np.ndarray]],
    eval_rows: list[tuple[Sample, np.ndarray]],
    epochs: int,
    steps: int,
    batch: int,
) -> list[dict]:
    """Fit one model per open event, holding that event out of training."""
    report = []
    events = _split_events(train_rows)
    for event in events:
        held = [r for r in train_rows if r[0].event == event]
        fit_rows = [r for r in train_rows if r[0].event != event]
        if not any(r[0].y == 1 for r in fit_rows) or not any(r[0].y == 0 for r in fit_rows):
            continue
        print(f"loo hold out {event} ({len(held)} frame(s))", flush=True)
        model = _fit(fit_rows, epochs=epochs, steps=steps, batch=batch, seed=1000 + len(event))
        probs = _score_images(model, held)
        # A slice of the shadow eval, not used to train this fold either.
        shadow_probs = _score_images(model, eval_rows) if eval_rows else []
        report.append(
            {
                "event": event,
                "n": len(held),
                "min_p": min(probs) if probs else None,
                "max_p": max(probs) if probs else None,
                "probs": [round(p, 4) for p in probs],
                "notes": [r[0].note for r in held],
                "shadow_max_p": max(shadow_probs) if shadow_probs else None,
                "shadow_n_above_0_5": sum(1 for p in shadow_probs if p >= 0.5),
            }
        )
    return report


def _export(model: LidNet, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "lid_open.onnx"
    model.eval()
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["image"],
        output_names=["logit"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return path


def _choose_threshold(open_p: list[float], closed_p: list[float]) -> float:
    """Pick a threshold from the training scores only.

    Prefer 0.50 when every training open sits above it and every training
    closed sits below it. Otherwise sit halfway in the gap, or just under
    the weakest open if the two clouds overlap.
    """
    if not open_p or not closed_p:
        return 0.50
    lo_open = min(open_p)
    hi_closed = max(closed_p)
    if lo_open >= 0.50 >= hi_closed or (lo_open > 0.50 and hi_closed < 0.50):
        return 0.50
    if lo_open > hi_closed:
        return float(round((lo_open + hi_closed) / 2.0, 2))
    # Overlap. Keep every training open, and accept the closed frames
    # that scored above that. The eval report shows the cost.
    return float(max(0.05, round(lo_open - 0.02, 2)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, help="research dump root (misc/, shadow-fp-1dec/, ...)")
    parser.add_argument("--data", type=Path, help="dataset/open and dataset/closed folder")
    parser.add_argument("--out", type=Path, default=ROOT / "letterbox_detector" / "models")
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--loo-epochs", type=int, default=20)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--skip-loo", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if not args.dump and not args.data:
        parser.error("pass --dump or --data")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)

    if args.dump:
        samples = discover_dump(args.dump)
    else:
        samples = discover_folder(args.data)
    samples = _dedupe(samples)
    train = [s for s in samples if s.split == "train"]
    ev = [s for s in samples if s.split == "eval"]
    print(
        f"samples train={len(train)} "
        f"(open={sum(s.y for s in train)} closed={sum(1 for s in train if s.y == 0)}) "
        f"eval={len(ev)}"
    )
    if not any(s.y == 1 for s in train) or not any(s.y == 0 for s in train):
        print("need both open and closed training frames")
        return 1

    train_rows = _load(train)
    eval_rows = _load(ev)
    loo_report: list[dict] = []
    if not args.skip_loo:
        loo_report = _loo(train_rows, eval_rows, args.loo_epochs, max(12, args.steps // 2), args.batch)
        print("leave-one-event-out (threshold 0.50, shadow frames never trained):", flush=True)
        for row in loo_report:
            shadow_max = row["shadow_max_p"]
            shadow_txt = "n/a" if shadow_max is None else f"{shadow_max:.3f}"
            print(
                f"  {row['event']}: n={row['n']} p={row['min_p']:.3f}..{row['max_p']:.3f} "
                f"shadow_max={shadow_txt} shadow_ge_0.5={row['shadow_n_above_0_5']}",
                flush=True,
            )

    print("fit shipped model on the full training split")
    model = _fit(train_rows, epochs=args.epochs, steps=args.steps, batch=args.batch, seed=args.seed)
    train_probs = _score_images(model, train_rows)
    open_p = [p for p, (s, _) in zip(train_probs, train_rows) if s.y == 1]
    closed_p = [p for p, (s, _) in zip(train_probs, train_rows) if s.y == 0]
    threshold = _choose_threshold(open_p, closed_p)
    near = float(max(0.05, round(threshold - 0.15, 2)))
    print(
        f"train open p {min(open_p):.3f}..{max(open_p):.3f} "
        f"closed p {min(closed_p):.3f}..{max(closed_p):.3f} "
        f"threshold {threshold:.2f} near {near:.2f}"
    )

    onnx_path = _export(model, args.out)
    events = sorted({s.event for s, _ in train_rows})
    meta = {
        "input_name": "image",
        "output_name": "logit",
        "input_size": INPUT_SIZE,
        "opset": 17,
        "open_threshold": threshold,
        "near_threshold": near,
        "threads_default": 2,
        "providers": ["CPUExecutionProvider"],
        "roi": [0.48, 0.12, 1.0, 1.0],
        "mean": [0.5, 0.5, 0.5],
        "std": [0.25, 0.25, 0.25],
        "train_events": events,
        "train_open": len(open_p),
        "train_closed": len(closed_p),
        "eval_held_out": "dec1-shadow" if any(s.event == "dec1-shadow" for s in ev) else "",
        "train_open_p_min": round(min(open_p), 4),
        "train_closed_p_max": round(max(closed_p), 4),
        "loo": [
            {k: v for k, v in row.items() if k != "notes"}
            for row in loo_report
        ],
        "note": (
            "CPU ONNX model for a 2-vCPU Home Assistant VM. "
            "1 Dec shadow frames are not in the training split. "
            "Leave-one-event-out numbers are from shorter fits and are "
            "the honest check; the shipped file has seen every training event."
        ),
    }
    meta_path = args.out / "lid_open.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size} bytes)")
    print(f"wrote {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
