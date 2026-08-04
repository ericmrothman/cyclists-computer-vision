"""Tests for vision/promotion.py — §6.2's model promotion gate.

All of it is pure dict/filesystem logic, so no model, no weights, no
ultralytics. The expensive half (re-evaluating the previous model on the
candidate's val split) lives in training/promote_model.py and is not
unit-tested here by design — what's testable without a GPU is the decision,
and the decision is what §6.2 actually specifies.

Two properties get the most attention because they're the ones that would
silently un-deploy or wrongly deploy a model: the highest-N fallback when
nothing has been gated yet, and comparing against the PROMOTED version
rather than N-1.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config
from vision.promotion import (
    compare_versions,
    is_promoted,
    previous_promoted_version_dir,
    production_version_dir,
    read_metrics,
    read_promotion_marker,
    write_promotion_marker,
)

PREFIX = "phone_classifier_"


def _metrics(per_class, threshold=0.7, accuracy=0.9):
    return {
        "labels": list(per_class),
        "per_class": {
            label: {"precision": p, "recall": r, "f1": 0.0, "support": 10}
            for label, (p, r) in per_class.items()
        },
        "accuracy": accuracy,
        "threshold": threshold,
        "n_samples": 20,
    }


def _version(tmp_path, n, promoted=False, weights=True, metrics=None):
    d = tmp_path / f"{PREFIX}v{n}"
    d.mkdir(parents=True, exist_ok=True)
    if weights:
        (d / "weights.pt").touch()
    if metrics is not None:
        (d / "metrics.json").write_text(json.dumps(metrics))
    if promoted:
        write_promotion_marker(d, {"promote": True})
    return d


# --- compare_versions: the §6.2 rule --------------------------------------

def test_first_version_is_promoted_with_a_recorded_reason():
    verdict = compare_versions(None, _metrics({"true": (0.5, 0.5)}))
    assert verdict["promote"] is True
    assert "first trained version" in verdict["reason"]


def test_strict_improvement_promotes():
    prev = _metrics({"true": (0.70, 0.60), "false": (0.90, 0.95)})
    cand = _metrics({"true": (0.80, 0.65), "false": (0.92, 0.96)})
    verdict = compare_versions(prev, cand)
    assert verdict["promote"] is True
    assert verdict["blockers"] == []


def test_any_recall_drop_blocks():
    """Recall gets zero tolerance: an event never surfaced is never
    reviewed, so nothing downstream can recover it."""
    prev = _metrics({"true": (0.70, 0.60)})
    cand = _metrics({"true": (0.99, 0.59)})  # precision way up, recall down a hair
    verdict = compare_versions(prev, cand)
    assert verdict["promote"] is False
    assert any("recall" in b for b in verdict["blockers"])


def test_small_precision_drop_is_tolerated():
    prev = _metrics({"true": (0.70, 0.60)})
    cand = _metrics({"true": (0.69, 0.62)})
    verdict = compare_versions(prev, cand, precision_tolerance=0.02)
    assert verdict["promote"] is True


def test_large_precision_drop_blocks():
    prev = _metrics({"true": (0.70, 0.60)})
    cand = _metrics({"true": (0.60, 0.62)})
    verdict = compare_versions(prev, cand, precision_tolerance=0.02)
    assert verdict["promote"] is False
    assert any("precision" in b for b in verdict["blockers"])


def test_a_rare_class_regression_is_not_masked_by_aggregate_accuracy():
    """§6.2's core warning: never swap on one aggregate number. Overall
    accuracy improves here while the rare positive class collapses."""
    prev = _metrics({"true": (0.60, 0.55), "false": (0.90, 0.92)}, accuracy=0.80)
    cand = _metrics({"true": (0.60, 0.10), "false": (0.95, 0.99)}, accuracy=0.94)
    verdict = compare_versions(prev, cand)
    assert verdict["candidate_accuracy"] > verdict["previous_accuracy"]
    assert verdict["promote"] is False
    assert any("true" in b and "recall" in b for b in verdict["blockers"])


def test_threshold_mismatch_blocks():
    """Precision/recall are not comparable across operating points — a
    threshold change would otherwise read as a model change."""
    prev = _metrics({"true": (0.70, 0.60)}, threshold=0.7)
    cand = _metrics({"true": (0.95, 0.90)}, threshold=0.4)
    verdict = compare_versions(prev, cand)
    assert verdict["promote"] is False
    assert any("threshold" in b for b in verdict["blockers"])


def test_label_set_mismatch_blocks():
    prev = _metrics({"true": (0.7, 0.6), "false": (0.9, 0.9)})
    cand = _metrics({"true": (0.8, 0.7)})
    verdict = compare_versions(prev, cand)
    assert verdict["promote"] is False
    assert any("label sets differ" in b for b in verdict["blockers"])


def test_missing_candidate_metrics_blocks():
    verdict = compare_versions(_metrics({"true": (0.7, 0.6)}), None)
    assert verdict["promote"] is False


def test_per_class_deltas_are_reported_for_inspection():
    prev = _metrics({"true": (0.70, 0.60)})
    cand = _metrics({"true": (0.75, 0.70)})
    m = compare_versions(prev, cand)["per_class"]["true"]
    assert round(m["recall_delta"], 5) == 0.1
    assert round(m["precision_delta"], 5) == 0.05


# --- production_version_dir: which model actually serves ------------------

def test_falls_back_to_highest_when_nothing_is_gated(tmp_path):
    """The migration property: a models dir predating the gate keeps working
    exactly as before, so landing this doesn't un-deploy a classifier that's
    been prefilling correctly for weeks."""
    _version(tmp_path, 1)
    _version(tmp_path, 2)
    assert production_version_dir(tmp_path, prefix=PREFIX).name == f"{PREFIX}v2"


def test_promoted_version_wins_over_a_higher_unpromoted_one(tmp_path):
    """Once anything is gated, an ungated newer version is NOT served — the
    whole point of the gate."""
    _version(tmp_path, 1)
    _version(tmp_path, 2, promoted=True)
    _version(tmp_path, 3)  # failed the gate, so never marked
    assert production_version_dir(tmp_path, prefix=PREFIX).name == f"{PREFIX}v2"


def test_highest_promoted_wins_among_several(tmp_path):
    _version(tmp_path, 1, promoted=True)
    _version(tmp_path, 2, promoted=True)
    _version(tmp_path, 3)
    assert production_version_dir(tmp_path, prefix=PREFIX).name == f"{PREFIX}v2"


def test_none_when_no_versions_exist(tmp_path):
    assert production_version_dir(tmp_path, prefix=PREFIX) is None


def test_other_prefixes_are_ignored(tmp_path):
    (tmp_path / "bike_type_classifier_v9").mkdir()
    write_promotion_marker(tmp_path / "bike_type_classifier_v9", {"promote": True})
    _version(tmp_path, 1)
    assert production_version_dir(tmp_path, prefix=PREFIX).name == f"{PREFIX}v1"


# --- previous_promoted_version_dir: what the bar is ----------------------

def test_compares_against_the_promoted_version_not_n_minus_one(tmp_path):
    """If v3 was refused, v4's bar must still be v2 — the model actually in
    production. Comparing against v3 would let a slow slide pass one step at
    a time."""
    _version(tmp_path, 1)
    _version(tmp_path, 2, promoted=True)
    _version(tmp_path, 3)  # refused
    candidate = _version(tmp_path, 4)
    previous = previous_promoted_version_dir(tmp_path, prefix=PREFIX, exclude=candidate)
    assert previous.name == f"{PREFIX}v2"


def test_falls_back_to_the_highest_below_the_candidate_when_none_promoted(tmp_path):
    _version(tmp_path, 1)
    _version(tmp_path, 2)
    candidate = _version(tmp_path, 3)
    previous = previous_promoted_version_dir(tmp_path, prefix=PREFIX, exclude=candidate)
    assert previous.name == f"{PREFIX}v2"


def test_no_previous_for_a_lone_first_version(tmp_path):
    candidate = _version(tmp_path, 1)
    assert previous_promoted_version_dir(tmp_path, prefix=PREFIX, exclude=candidate) is None


# --- markers -------------------------------------------------------------

def test_marker_round_trips_the_verdict(tmp_path):
    """The marker's contents are the audit trail for "why is this in
    production", readable off disk months later."""
    version = _version(tmp_path, 1)
    verdict = {"promote": True, "blockers": [], "per_class": {"true": {"recall_delta": 0.1}}}
    path = write_promotion_marker(version, verdict)
    assert path.name == config.PROMOTION_MARKER_FILENAME
    assert is_promoted(version)
    assert read_promotion_marker(version) == verdict


def test_unmarked_version_reads_as_not_promoted(tmp_path):
    version = _version(tmp_path, 1)
    assert not is_promoted(version)
    assert read_promotion_marker(version) is None


def test_read_metrics_returns_none_when_absent(tmp_path):
    version = _version(tmp_path, 1)
    assert read_metrics(version) is None
    version2 = _version(tmp_path, 2, metrics={"accuracy": 0.5})
    assert read_metrics(version2)["accuracy"] == 0.5
