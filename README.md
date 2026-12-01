# Letterbox Detector

A Home Assistant add-on that watches a UniFi Protect package camera for
the letterbox lid opening. It stays idle until a person, face, package,
lock, or motion event, then scores frames from the package camera and
turns on `binary_sensor.letterbox_opened` when the lid is held open for
about a second (three frames at 3 fps).

The default detector is deterministic: a closed-lid reference image plus
the lid's dark vertical residual, with guards so headlights and global
lighting washes are rejected. v1.5.0-beta can also run a small local
classifier on a crop of the lid. That path stays off until
`detector_mode` or `classifier_shadow` is turned on.

It was written for a G6 Pro Entry package camera (channel 3, 1600x1200
at 3 fps). `binary_sensor.letterbox_detector_watching` shows whether a
watch window is active. Each window writes scores and a few frames under
`/data/watches/` and copies them to `/share/letterbox/watches/` so misses
can be diagnosed later.

## Install

This repository is a Home Assistant add-on repository.

1. In Home Assistant, go to **Settings → Add-ons → Add-on Store**.
2. Open the three-dot menu and choose **Repositories**.
3. Add `https://github.com/bradzacher/ha-letterbox-detector`.
4. Find **Letterbox Detector** in the store, install it, configure the
   options below, and start the add-on.

The add-on uses the Home Assistant API. For a live stream, set `rtsp_url`
(or a UniFi Protect host that can be turned into a stream URL). Without
an RTSP URL it falls back to Home Assistant camera snapshots.

## Options

Defaults match the original Front Gate install.

- `camera_entity` — package camera used for snapshots (default
  `camera.front_gate_package_camera`)
- `protect_host` — UniFi Protect host, used when building a stream URL
- `rtsp_url` — explicit RTSP or RTSPS URL
- `hold_frames` — consecutive open frames required before the sensor
  turns on (default 3). From 1.4.2, after a true open frame, near-open
  frames also count toward this hold.
- `min_area`, `sharp_min` — detection thresholds
- `watch_seconds` — watch window length (default 90), extended while a
  level trigger stays on
- `trigger_entities` — entities that start a watch (person, motion,
  smart detection, lock access, package, and `is_dark`)
- `log_level`
- `keep_watches` — how many finished watch folders to keep under
  `/share/letterbox/watches/` (default 3). Older timestamped folders
  are deleted after each watch, on startup, and hourly. An in-progress
  watch is never deleted.
- `detector_mode` — `rules` (default), `classifier`, or `hybrid`.
  `rules` is the v1.4.3 detector. `classifier` uses the lid model
  instead of the residual rules. `hybrid` lets the rules propose and
  the model veto. A missing model falls back to `rules`.
- `classifier_shadow` — when true, with `detector_mode: rules`, the
  model still scores every watched frame and the probability is written
  to the watch log and the sensor attributes. Alerts do not change.
- `classifier_threads` — ONNX Runtime intra-op threads (default 2, the
  Home Assistant VM's vCPU count). Spinning is disabled so the cores
  are free between the 3 fps frames.
- `classifier_threshold`, `classifier_near_threshold` — optional
  overrides. Unset uses the values stored with the model (0.85 and 0.70
  for this beta).
- `classifier_endpoint` — optional `http://` URL. When the classifier
  runs, the 128×128 lid crop is POSTed as `image/jpeg` and the response
  must be JSON `{"p": 0.0}` to `{"p": 1.0}`. `classifier_endpoint_token`
  is sent as a bearer token. Timeout defaults to 0.15 s
  (`classifier_endpoint_timeout`). On failure the local CPU model is
  used. Leave the URL empty.
- `save_candidates` — keep a few frames from each watch for labelling
  (default on). `candidate_keep` caps how many JPEG/JSON pairs stay
  under `/data/candidates` (default 80, also a 32 MB ceiling). Copies
  land in `/share/letterbox/candidates/`. The sidecar `label` is null
  until someone sets `open` or `closed`.

## Local classifier (1.5.0-beta)

The model is a small depthwise network on a fixed crop of the letterbox
mouth (the right-hand side, from just above the plants to the bottom of
the frame, resized to 128×128). It is about 50 KB of ONNX. Inference is
ONNX Runtime on CPU only. The session asks for `CPUExecutionProvider`,
two intra-op threads, and no spin, which matches a Home Assistant VM
with 2 vCPUs and 4 GiB of RAM. The weights are not loaded at all while
`detector_mode` is `rules` and shadow logging is off, so a default
install does not pay for the runtime.

Why this and not a pretrained MobileNet or a CLIP embedding: the
labelled set is about 16 open frames across a dozen daytime events, plus
closed frames. A large backbone mostly memorizes who was standing at the
gate. The stable signal is geometric. The mouth is either the usual
pavers and plants, or it is filled by the lid or a parcel. Training uses
heavy brightness, blur, synthetic dappled shadows, and pasting the open
mouth onto other closed backgrounds. The 1 Dec shadow frames were not
in that training split.

The 27 Nov 13:11 satchel frames were not in the upload. The package
stills from that folder are the lid closed again at 13:27, and the
Protect thumb is the street camera. The satchel the eval can actually
score is the 16 Nov 17:07 AusPost bag in the open box, and the parcel
over the lid is the 17 Nov 13:45 frame. Numbers are in
`docs/classifier-eval.md`.

### The GPU

The host iGPU is an AMD Radeon 780M (Phoenix, gfx1103) on a Ryzen 7 255.
It is not passed through to the Home Assistant VM, and it should not be:
the device is shared with Jellyfin, reset bugs make passthrough fragile,
and ROCm does not officially support gfx1103. This beta does not look
for CUDA, OpenVINO, or DirectML, and it does not open `/dev/dri`.

A later, heavier model could run on the host instead. Give an LXC on
the Proxmox host `/dev/dri` (the 780M stays shared with Jellyfin via the
render node; do not PCI-passthrough the GPU into the HA VM). Serve the
contract above over HTTP on the LAN. Vulkan through Mesa RADV is the
realistic API on gfx1103. ROCm and MIGraphX are not a plan for this
chip. For the 50 KB model in this beta, that hop is slower than the
local CPU session (about 2 ms). The endpoint option is only worth using
if a bigger model shows up later.

Train and score a new export with:

```bash
pip install -r scripts/requirements-train.txt
python3 scripts/train_lid_classifier.py --dump /path/to/lbx-data --out letterbox_detector/models
python3 scripts/eval_lid_classifier.py --dump /path/to/lbx-data
```

`--data` reads `open/` and `closed/` plus an optional `labels.jsonl`.
See `dataset/README.md`. Do not commit the package-camera frames.

A test event `letterbox_detector_test` with `action: watch` or
`action: replay` can start a window or replay a clip or JPEGs under
`/share/letterbox/`. Replay never turns `binary_sensor.letterbox_opened`
on.

## Changelog

### 1.5.0-beta (1 Dec 2026)

Optional local lid classifier, off by default. `detector_mode` is
`rules` (unchanged alerts), `classifier`, or `hybrid` (rules propose,
the model vetoes). `classifier_shadow` logs the model next to the rules
without changing `binary_sensor.letterbox_opened`. Inference is ONNX
Runtime on CPU, two threads, on a 128×128 crop of the lid. An optional
`classifier_endpoint` can POST that crop to another machine; nothing
here talks to the host GPU. `save_candidates` keeps a capped set of
frames per watch for labelling. The 1 Dec shadow false positives are
rejected by the shipped threshold and the labelled opens are detected.
The labelled set is small, there is no night-time open in it, and the
27 Nov 13:11 satchel frames were not available to score. Treat the mode
switch as a trial. See `docs/classifier-eval.md`.

### 1.4.3 (1 Dec 2026)

Adds watch-folder retention. `/share/letterbox/watches/` kept every past
window and grew by about 2 GB a day. The add-on now keeps only the newest
`keep_watches` folders (default 3), pruning after each watch, on startup,
and hourly. Only directories named `YYYYMMDD-HHMMSS` directly under that
path are removed. The folder of an in-progress watch is never deleted,
and files inside retained folders are left intact.


### 1.4.2 (27 Nov 2026)

Fixes a delivery miss where the lid was open in one clear frame, then
covered by a satchel. After a true open frame, near-open frames (area
≥ 30,000, sharpness ≥ 2.0, still inside the localization and left-area
guards) count toward the three-frame hold. The tall-lid area floor is
30,000. Logs include the near-open count and why a tall-lid decision
failed.

### 1.4.1 (19 Nov 2026)

Fixes a delivery miss where a parcel held over the lid was learned as
the closed scene. The closed reference is only learned when the frame
barely differs from it in either direction. A tall, narrow dark residual
reaching the bottom of the frame (the lid seen edge-on behind a parcel)
counts as open.
