# Lid-classifier labels

Pictures stay out of git. The package camera looks at the front gate.

Lay files out like this and point the trainer at the folder:

```
dataset/open/<event>/*.jpg
dataset/closed/<event>/*.jpg
dataset/labels.jsonl          # optional
```

`labels.jsonl` is one JSON object per line:

```json
{"path": "open/nov17-1345/f022.jpg", "label": "open", "event": "nov17-1345", "split": "train", "note": ""}
```

`split` is `train`, `eval`, or `exclude`. A null `label` is skipped. That
is the shape of the sidecars the add-on writes under
`/share/letterbox/candidates/` while it is waiting for a person to label
a frame.

```bash
python3 scripts/train_lid_classifier.py --data /path/to/dataset --out letterbox_detector/models
python3 scripts/eval_lid_classifier.py --data /path/to/dataset
```

`--dump` instead of a hand-built folder reads the research layout
(`misc/`, `delivery-27nov/`, `shadow-fp-1dec/`). In that layout the
1 Dec shadow false positives are an eval split and are not trained on.

The add-on option `save_candidates` (default on, cap `candidate_keep`)
copies a few frames per watch into `/data/candidates` and
`/share/letterbox/candidates`. Set `"label"` to `"open"` or `"closed"`
in the sidecar, then train with `--data /share/letterbox/candidates`
only after those files have been sorted into `open/` and `closed/`, or
pass a `labels.jsonl` that points at them. The trainer will not treat a
null label as closed.
