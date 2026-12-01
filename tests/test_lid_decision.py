"""Detector-mode gating. No camera frames required."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "letterbox_detector"
sys.path.insert(0, str(ROOT))

from decide import apply_detector_mode  # noqa: E402
from letterbox import FrameScore, LetterboxDetector  # noqa: E402


# The 27 Nov 13:11 logged scores. v1.4.2 holds at frame 13 on rules alone.
NOV27 = [
    dict(i=9, open_frame=False, area=25382, roi_frac=0.035, left_area=10869, sharp=1.97),
    dict(i=10, open_frame=False, area=25382, roi_frac=0.035, left_area=10869, sharp=1.97),
    dict(i=11, open_frame=True, area=183925, roi_frac=0.252, left_area=16512, sharp=5.09),
    dict(i=12, open_frame=False, area=33810, roi_frac=0.046, left_area=10831, sharp=4.08),
    dict(i=13, open_frame=False, area=36312, roi_frac=0.050, left_area=11051, sharp=2.47),
    dict(i=14, open_frame=False, area=36261, roi_frac=0.050, left_area=15865, sharp=1.90),
]


def _score(**kwargs) -> FrameScore:
    return FrameScore(**kwargs)


def test_rules_mode_ignores_a_high_probability() -> None:
    score = _score(open_frame=False, area=1000, sharp=1.0)
    apply_detector_mode(score, "rules", 0.99, open_threshold=0.85, near_threshold=0.70)
    assert score.open_frame is False
    assert score.classifier_p == 0.99
    assert score.classifier_open is True
    assert score.suppress_near is False


def test_missing_probability_leaves_the_rules_alone() -> None:
    score = _score(open_frame=True, area=180000, sharp=5.0)
    apply_detector_mode(score, "hybrid", None)
    assert score.open_frame is True
    assert score.classifier_p is None


def test_classifier_mode_replaces_the_rule_bit() -> None:
    score = _score(open_frame=False, area=1000, sharp=1.0, reasons=["area"])
    apply_detector_mode(score, "classifier", 0.97, open_threshold=0.85, near_threshold=0.70)
    assert score.open_frame is True
    assert score.reasons == ["classifier"]
    soft = _score(open_frame=True, area=180000, sharp=5.0)
    apply_detector_mode(soft, "classifier", 0.75, open_threshold=0.85, near_threshold=0.70)
    assert soft.open_frame is False
    assert soft.force_near is True
    closed = _score(open_frame=True, area=180000, sharp=5.0)
    apply_detector_mode(closed, "classifier", 0.20, open_threshold=0.85, near_threshold=0.70)
    assert closed.suppress_near is True


def test_hybrid_vetoes_and_does_not_promote() -> None:
    hit = _score(open_frame=True, area=200000, sharp=3.9, reasons=[])
    apply_detector_mode(hit, "hybrid", 0.20, open_threshold=0.85, near_threshold=0.70)
    assert hit.open_frame is False
    assert "classifier_reject" in hit.reasons
    assert hit.suppress_near is True
    miss = _score(open_frame=False, area=2000, sharp=1.2)
    apply_detector_mode(miss, "hybrid", 0.99, open_threshold=0.85, near_threshold=0.70)
    assert miss.open_frame is False
    assert miss.suppress_near is False


def test_hybrid_blocks_the_dec1_style_streak() -> None:
    """A rule hit with a low probability must not start the hold."""
    det = LetterboxDetector(hold_frames=3)
    held = False
    for _ in range(5):
        score = _score(open_frame=True, area=180000, roi_frac=0.25, left_area=1000, sharp=3.85)
        apply_detector_mode(score, "hybrid", 0.04, open_threshold=0.85, near_threshold=0.70)
        result = det.consider_score(score)
        held = held or result["state"]
    assert held is False
    assert det.state is False


def test_rules_still_hold_on_the_27_nov_scores_when_no_classifier_ran() -> None:
    det = LetterboxDetector(hold_frames=3)
    held_at = None
    for row in NOV27:
        score = _score(
            open_frame=row["open_frame"],
            area=row["area"],
            roi_frac=row["roi_frac"],
            left_area=row["left_area"],
            sharp=row["sharp"],
        )
        apply_detector_mode(score, "rules", None)
        result = det.consider_score(score)
        if result["state"] and held_at is None:
            held_at = row["i"]
    assert held_at == 13


def test_hybrid_keeps_the_27_nov_hold_when_the_classifier_agrees() -> None:
    """The open frame is confident and the satchel frames sit in the near band."""
    det = LetterboxDetector(hold_frames=3)
    probs = {11: 0.97, 12: 0.78, 13: 0.76}
    held_at = None
    for row in NOV27:
        score = _score(
            open_frame=row["open_frame"],
            area=row["area"],
            roi_frac=row["roi_frac"],
            left_area=row["left_area"],
            sharp=row["sharp"],
        )
        apply_detector_mode(
            score,
            "hybrid",
            probs.get(row["i"], 0.10),
            open_threshold=0.85,
            near_threshold=0.70,
        )
        result = det.consider_score(score)
        if result["state"] and held_at is None:
            held_at = row["i"]
    assert held_at == 13


def test_unknown_mode_falls_back_to_rules() -> None:
    score = _score(open_frame=True, area=10, sharp=1.0)
    apply_detector_mode(score, "nope", 0.01)
    assert score.open_frame is True
    assert score.decision_mode == "rules"


import unittest


class LidDecisionTest(unittest.TestCase):
    def test_rules_mode_ignores_a_high_probability(self) -> None:
        test_rules_mode_ignores_a_high_probability()

    def test_missing_probability_leaves_the_rules_alone(self) -> None:
        test_missing_probability_leaves_the_rules_alone()

    def test_classifier_mode_replaces_the_rule_bit(self) -> None:
        test_classifier_mode_replaces_the_rule_bit()

    def test_hybrid_vetoes_and_does_not_promote(self) -> None:
        test_hybrid_vetoes_and_does_not_promote()

    def test_hybrid_blocks_the_dec1_style_streak(self) -> None:
        test_hybrid_blocks_the_dec1_style_streak()

    def test_rules_still_hold_on_the_27_nov_scores_when_no_classifier_ran(self) -> None:
        test_rules_still_hold_on_the_27_nov_scores_when_no_classifier_ran()

    def test_hybrid_keeps_the_27_nov_hold_when_the_classifier_agrees(self) -> None:
        test_hybrid_keeps_the_27_nov_hold_when_the_classifier_agrees()

    def test_unknown_mode_falls_back_to_rules(self) -> None:
        test_unknown_mode_falls_back_to_rules()


if __name__ == "__main__":
    unittest.main()
