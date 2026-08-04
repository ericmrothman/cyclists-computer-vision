"""Tests for vision/threshold_sweep.py — the per-CROSSING threshold sweep
(docs/SPEC.md §5.3).

The failure this module exists to prevent: picking
PHONE_DECISION_THRESHOLD off metrics.json's per-FRAME sweep, which
measures a different distribution than the per-crossing aggregate the
pipeline actually thresholds (measured divergence on v1: per-frame P=.558
vs per-crossing P=.317 at 0.7). These tests pin the sweep math, the
external-labels join, and the honesty features (coverage + unmatched
counts) that make its numbers trustworthy — or visibly untrustworthy.
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config  # noqa: E402
from vision.threshold_sweep import (  # noqa: E402
    dense_thresholds,
    read_probability_pairs,
    sweep,
    sweep_events_csv,
)


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=config.CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in config.CSV_FIELDNAMES})


def _row(event_id, prob="", flag="False", status="reviewed"):
    return {
        "event_id": event_id,
        "video_source": "vid",
        "phone_flag": flag,
        "phone_flag_prob": prob,
        "review_status": status,
    }


# --- dense_thresholds ------------------------------------------------------

def test_grid_contains_every_metrics_json_anchor():
    """Row-for-row comparability with the per-frame table requires the
    per-crossing table to contain the exact same operating points."""
    grid = dense_thresholds()
    for anchor in config.PHONE_THRESHOLD_SWEEP:
        assert round(anchor, 3) in grid
    assert grid == sorted(grid)


# --- read_probability_pairs: same-file truth -------------------------------

def test_pairs_from_the_events_csvs_own_reviewed_rows(tmp_path):
    events = tmp_path / "events.csv"
    _write_csv(events, [
        _row("vid_bike1", prob="0.95", flag="True"),
        _row("vid_bike2", prob="0.10", flag="False"),
        _row("vid_bike3", prob="0.80", flag="False", status="pending"),  # unreviewed
        _row("vid_bike4", prob="", flag="True"),                          # no probability
        _row("vid_bike5", prob="0.50", flag="maybe??"),                   # non-answer
    ])

    pairs, excluded = read_probability_pairs(events)

    assert sorted(pairs) == [(0.1, "false"), (0.95, "true")]
    assert excluded["unreviewed"] == 1
    assert excluded["no_probability"] == 1
    assert excluded["non_answer"] == 1
    assert excluded["unmatched_label_rows"] == 0
    assert excluded["unmatched_event_rows"] == 0


def test_pairs_tolerate_true_false_spelling_variants(tmp_path):
    """phone_flag is written as a Python bool, a JSON bool, and by hand —
    all spellings must normalize rather than silently dropping rows."""
    events = tmp_path / "events.csv"
    _write_csv(events, [
        _row("vid_bike1", prob="0.9", flag="true"),
        _row("vid_bike2", prob="0.9", flag="True"),
        _row("vid_bike3", prob="0.1", flag="false"),
    ])
    pairs, _ = read_probability_pairs(events)
    assert [t for _p, t in sorted(pairs)] == ["false", "true", "true"]


# --- read_probability_pairs: external labels join --------------------------

def test_labels_csv_supplies_truth_and_events_csv_supplies_probability(tmp_path):
    """The fresh-run case this was built for: predictions in the live
    file, human labels in a backup — the truth side must come from the
    labels file even where the live file's own phone_flag disagrees."""
    events = tmp_path / "events.csv"
    labels = tmp_path / "labels.csv"
    # Live file: model flagged bike1 True; its own review_status is pending.
    _write_csv(events, [_row("vid_bike1", prob="0.95", flag="True", status="pending")])
    # Backup: the human said False.
    _write_csv(labels, [_row("vid_bike1", flag="False")])

    pairs, excluded = read_probability_pairs(events, labels_csv_path=labels)

    assert pairs == [(0.95, "false")]
    assert excluded["unreviewed"] == 0


def test_unmatched_event_ids_are_counted_both_ways(tmp_path):
    """event_id embeds the tracker's bike id; a run that didn't reproduce
    tracking makes the join invalid — the counts are what say so."""
    events = tmp_path / "events.csv"
    labels = tmp_path / "labels.csv"
    _write_csv(events, [
        _row("vid_bike1", prob="0.9", flag="True"),
        _row("vid_bike7", prob="0.2", flag="False"),   # not in labels
    ])
    _write_csv(labels, [
        _row("vid_bike1", flag="True"),
        _row("vid_bike99", flag="False"),              # not in events
    ])

    pairs, excluded = read_probability_pairs(events, labels_csv_path=labels)

    assert pairs == [(0.9, "true")]
    assert excluded["unmatched_event_rows"] == 1
    assert excluded["unmatched_label_rows"] == 1


# --- sweep -----------------------------------------------------------------

def test_sweep_math_on_a_hand_checkable_set():
    # 2 real positives (0.9, 0.6), 2 negatives (0.7, 0.1).
    pairs = [(0.9, "true"), (0.6, "true"), (0.7, "false"), (0.1, "false")]
    report = sweep(pairs, thresholds=[0.5, 0.8], min_precision=0.9)

    by_threshold = {row["threshold"]: row for row in report["thresholds"]}
    # At 0.5: flags 0.9/0.6/0.7 -> TP=2 FP=1 FN=0.
    assert by_threshold[0.5]["precision"] == 2 / 3
    assert by_threshold[0.5]["recall"] == 1.0
    assert by_threshold[0.5]["n_flagged"] == 3
    # At 0.8: flags only 0.9 -> TP=1 FP=0 FN=1.
    assert by_threshold[0.8]["precision"] == 1.0
    assert by_threshold[0.8]["recall"] == 0.5
    assert by_threshold[0.8]["n_flagged"] == 1

    assert report["n_positive"] == 2
    # Only 0.8 clears the 0.9 precision floor.
    assert report["recommended"] == 0.8


def test_sweep_recommends_nothing_when_no_threshold_is_precision_viable():
    """`recommended: None` is a finding, not a failure — the model needs
    data/training work, not threshold tuning (§2.4)."""
    pairs = [(0.9, "false"), (0.8, "false"), (0.7, "true")]
    report = sweep(pairs, thresholds=[0.5, 0.85], min_precision=0.9)
    assert report["recommended"] is None


def test_sweep_recommendation_prefers_recall_within_the_floor():
    # Both thresholds are precision-perfect; the lower one catches more.
    pairs = [(0.95, "true"), (0.6, "true"), (0.1, "false")]
    report = sweep(pairs, thresholds=[0.5, 0.9], min_precision=0.9)
    assert report["recommended"] == 0.5


# --- sweep_events_csv ------------------------------------------------------

def test_end_to_end_report_carries_coverage(tmp_path):
    events = tmp_path / "events.csv"
    _write_csv(events, [
        _row("vid_bike1", prob="0.95", flag="True"),
        _row("vid_bike2", prob="", flag="False"),  # judged nothing -> excluded
    ])
    report = sweep_events_csv(events, thresholds=[0.5])
    assert report["n_pairs"] == 1
    assert report["reviewed_rows"] == 2
    assert report["coverage"] == 0.5
    assert report["excluded"]["no_probability"] == 1
