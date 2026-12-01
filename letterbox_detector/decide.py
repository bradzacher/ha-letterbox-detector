"""Combine the OpenCV rules with an optional lid-classifier probability.

Modes
-----
rules
    Today's detector. A probability, when one was computed for shadow
    logging, is stored on the score and does not change the decision.
classifier
    The probability replaces the rule decision. A mid-range probability
    counts as near-open so the existing hold can still bridge a brief
    lid and a parcel over it.
hybrid
    The rules propose and the classifier disposes. A rule hit below
    ``open_threshold`` is vetoed. A confidently closed frame cannot
    extend a near-open streak. A rule miss is not promoted, so the
    classifier cannot invent a new way to alert.

A missing probability leaves the rule score untouched. That is the
fallback when the model is not loaded or a remote endpoint times out
and there is no local model.
"""

from __future__ import annotations

from typing import Optional

from letterbox import FrameScore


def apply_detector_mode(
    score: FrameScore,
    mode: str,
    probability: Optional[float],
    *,
    open_threshold: float = 0.5,
    near_threshold: float = 0.35,
) -> FrameScore:
    """Attach the classifier result and, unless mode is rules, gate the score.

    Mutates and returns ``score``.
    """
    mode = (mode or "rules").strip().lower()
    if mode not in ("rules", "classifier", "hybrid"):
        mode = "rules"
    score.decision_mode = mode
    if probability is None:
        score.classifier_p = None
        score.classifier_open = None
        return score

    p = float(probability)
    if p < 0.0:
        p = 0.0
    elif p > 1.0:
        p = 1.0
    score.classifier_p = p
    score.classifier_open = p >= open_threshold
    if mode == "rules":
        return score

    if mode == "classifier":
        score.open_frame = p >= open_threshold
        score.force_near = near_threshold <= p < open_threshold
        score.suppress_near = p < near_threshold
        if score.open_frame:
            score.reasons = ["classifier"]
        else:
            score.reasons = list(score.reasons) + [f"classifier {p:.2f}<{open_threshold:.2f}"]
        return score

    # hybrid: veto rule positives the classifier does not support.
    if score.open_frame and p < open_threshold:
        score.open_frame = False
        score.reasons = list(score.reasons) + ["classifier_reject"]
    if p < near_threshold:
        score.suppress_near = True
    return score
