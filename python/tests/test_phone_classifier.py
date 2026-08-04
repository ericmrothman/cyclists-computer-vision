"""Tests for vision/phone_classifier.py — Phase 7 phone-use inference
integration (docs/SPEC.md §2.4, §2.4.1).

Covers the aggregation policy and version loading — with no ultralytics
import, no real weights, and no video decoding anywhere in this file.

The decision path around these pieces (which frames get judged, the
threshold comparison, the `flag is None` never-a-fake-negative contract)
moved to vision/phone_judgment.py when judgment moved off the encoded
evidence clip and onto the live frame buffer (docs/SPEC.md §2.4) — see
test_phone_judgment.py for those.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config
from vision.phone_classifier import PhoneClassifier, aggregate_probability


# --- aggregate_probability ----------------------------------------------

def test_aggregate_takes_the_kth_highest():
    # Sorted desc: 0.9, 0.8, 0.4, 0.1 -> 2nd highest is 0.8.
    assert aggregate_probability([0.4, 0.9, 0.1, 0.8], top_k=2) == 0.8


def test_aggregate_ignores_a_single_confident_outlier():
    """The reason this isn't max(): one spuriously confident frame — a hand
    near a face, a dark blob in the right place — must not be able to flag
    a whole crossing on its own (§2.4 favors precision)."""
    probs = [0.99, 0.02, 0.03, 0.01]
    assert aggregate_probability(probs, top_k=2) == 0.03
    assert aggregate_probability(probs, top_k=2) < config.PHONE_DECISION_THRESHOLD


def test_aggregate_does_not_dilute_a_brief_real_positive():
    """The reason this isn't mean(): phone use is momentary, so a real one
    may only be clear in 2 of 8 frames. The mean here is ~0.28, which no
    useful threshold would flag; the 2nd-highest is 0.88, which is the
    right answer."""
    probs = [0.95, 0.88, 0.05, 0.04, 0.03, 0.02, 0.15, 0.10]
    assert sum(probs) / len(probs) < 0.5
    assert aggregate_probability(probs, top_k=2) == 0.88


def test_aggregate_returns_none_for_no_frames():
    # "Couldn't judge", which the caller must not treat as "judged False".
    assert aggregate_probability([]) is None


def test_aggregate_falls_back_when_fewer_frames_than_k():
    # A 1-frame clip is judged on that frame rather than skipped.
    assert aggregate_probability([0.7], top_k=2) == 0.7


def test_aggregate_defaults_to_the_config_k():
    assert config.PHONE_AGGREGATE_TOP_K >= 2
    probs = [0.9, 0.5, 0.1]
    assert aggregate_probability(probs) == aggregate_probability(
        probs, top_k=config.PHONE_AGGREGATE_TOP_K,
    )


# --- load_latest --------------------------------------------------------

def test_load_latest_returns_none_when_nothing_is_trained(tmp_path):
    """The state this project is actually in until enough positives are
    marked to build a v1 dataset — must be None, not an exception."""
    assert PhoneClassifier.load_latest(models_dir=tmp_path, prefix="phone_classifier_") is None


def test_load_latest_returns_none_when_the_version_has_no_weights(tmp_path):
    (tmp_path / "phone_classifier_v1").mkdir()
    assert PhoneClassifier.load_latest(models_dir=tmp_path, prefix="phone_classifier_") is None


def test_load_latest_picks_the_highest_version(tmp_path):
    for n in (1, 2, 3):
        version = tmp_path / f"phone_classifier_v{n}"
        version.mkdir()
        (version / "weights.pt").touch()
    clf = PhoneClassifier.load_latest(models_dir=tmp_path, prefix="phone_classifier_")
    assert clf.version_name == "phone_classifier_v3"
    # Pinned at construction so a long batch run's threshold can't shift
    # underneath it if config changes.
    assert clf.threshold == config.PHONE_DECISION_THRESHOLD
