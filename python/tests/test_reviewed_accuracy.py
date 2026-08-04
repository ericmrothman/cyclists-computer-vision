"""Tests for vision/reviewed_accuracy.py — §5.3's reviewed-slice cross-check.

Pure CSV reading, so these build small events.csv files in tmp_path. The
property with the most tests is COVERAGE accounting: this check is
structurally partial (rows reviewed before the `_pred` columns existed can
never contribute), and a report that quietly averaged over whatever it could
see would be worse than no report.
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config
from vision.reviewed_accuracy import (
    normalize_bool_label,
    read_prediction_pairs,
    summarize_bike_type,
    summarize_phone_use,
)


def _events_csv(tmp_path, rows):
    path = tmp_path / "events.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=config.CSV_FIELDNAMES)
        writer.writeheader()
        for overrides in rows:
            row = {field: "" for field in config.CSV_FIELDNAMES}
            row["review_status"] = "reviewed"
            row.update(overrides)
            writer.writerow(row)
    return path


# --- read_prediction_pairs: the exclusion accounting ---------------------

def test_pairs_are_read_from_pred_against_published(tmp_path):
    path = _events_csv(tmp_path, [
        {"bike_type_pred": "scooter", "bike_type": "scooter"},
        {"bike_type_pred": "scooter", "bike_type": "other_ebike"},
    ])
    pairs, excluded = read_prediction_pairs(path, "bike_type")
    assert pairs == [("scooter", "scooter"), ("scooter", "other_ebike")]
    assert excluded == {"unreviewed": 0, "no_prediction": 0, "non_answer": 0}


def test_unreviewed_rows_are_excluded(tmp_path):
    path = _events_csv(tmp_path, [
        {"review_status": "pending", "bike_type_pred": "scooter", "bike_type": "scooter"},
    ])
    pairs, excluded = read_prediction_pairs(path, "bike_type")
    assert pairs == []
    assert excluded["unreviewed"] == 1


def test_rows_predating_the_pred_column_are_counted_not_dropped(tmp_path):
    """The load-bearing accounting: a reviewed row with a blank guess is the
    signature of a row reviewed before *_pred existed. It must show up as a
    coverage gap, not vanish."""
    path = _events_csv(tmp_path, [
        {"bike_type_pred": "", "bike_type": "scooter"},
        {"bike_type_pred": "scooter", "bike_type": "scooter"},
    ])
    pairs, excluded = read_prediction_pairs(path, "bike_type")
    assert len(pairs) == 1
    assert excluded["no_prediction"] == 1


def test_unsure_is_not_scored_against_a_prediction(tmp_path):
    """"unsure" means the reviewer declined to make a call (§2.5.3) — not a
    label the model got wrong."""
    path = _events_csv(tmp_path, [
        {"bike_type_pred": "scooter", "bike_type": "unsure"},
    ])
    pairs, excluded = read_prediction_pairs(path, "bike_type")
    assert pairs == []
    assert excluded["non_answer"] == 1


def test_missing_csv_returns_empty_rather_than_raising(tmp_path):
    pairs, excluded = read_prediction_pairs(tmp_path / "nope.csv", "bike_type")
    assert pairs == []
    assert excluded["unreviewed"] == 0


# --- summarize: metrics + coverage + disagreements -----------------------

def test_bike_type_summary_scores_against_the_reviewer(tmp_path):
    path = _events_csv(tmp_path, [
        {"bike_type_pred": "scooter", "bike_type": "scooter"},
        {"bike_type_pred": "scooter", "bike_type": "scooter"},
        {"bike_type_pred": "scooter", "bike_type": "other_ebike"},
    ])
    report = summarize_bike_type(path)
    assert report["n_pairs"] == 3
    assert report["coverage"] == 1.0
    # 2 of 3 scooter predictions were right.
    assert round(report["per_class"]["scooter"]["precision"], 3) == round(2 / 3, 3)


def test_coverage_reflects_the_reviewed_slice_it_could_see(tmp_path):
    path = _events_csv(tmp_path, [
        {"bike_type_pred": "scooter", "bike_type": "scooter"},
        {"bike_type_pred": "", "bike_type": "scooter"},
        {"bike_type_pred": "", "bike_type": "other_ebike"},
        {"bike_type_pred": "", "bike_type": "other_ebike"},
    ])
    report = summarize_bike_type(path)
    assert report["n_pairs"] == 1
    assert report["reviewed_rows"] == 4
    assert report["coverage"] == 0.25


def test_disagreements_are_ranked_and_actionable(tmp_path):
    path = _events_csv(tmp_path, [
        {"bike_type_pred": "regular_citibike", "bike_type": "electric_citibike"},
        {"bike_type_pred": "regular_citibike", "bike_type": "electric_citibike"},
        {"bike_type_pred": "scooter", "bike_type": "other_ebike"},
        {"bike_type_pred": "scooter", "bike_type": "scooter"},
    ])
    report = summarize_bike_type(path)
    top = report["disagreements"][0]
    assert (top["predicted"], top["actual"], top["count"]) == (
        "regular_citibike", "electric_citibike", 2,
    )
    # The one correct row isn't in the list.
    assert sum(d["count"] for d in report["disagreements"]) == 3


def test_phone_flag_summary_normalizes_bool_spellings(tmp_path):
    """phone_flag is written as a Python bool by the pipeline, a JSON bool by
    the review tool, and is hand-editable — so all these spellings really do
    occur in one file."""
    path = _events_csv(tmp_path, [
        {"phone_flag_pred": "True", "phone_flag": "true"},
        {"phone_flag_pred": "False", "phone_flag": "False"},
        {"phone_flag_pred": "True", "phone_flag": "False"},
    ])
    report = summarize_phone_use(path)
    assert report["n_pairs"] == 3
    assert report["labels"] == config.PHONE_CLASSES
    # 1 of 2 positive predictions was confirmed.
    assert report["per_class"][config.PHONE_CLASS_POSITIVE]["precision"] == 0.5
    assert report["per_class"][config.PHONE_CLASS_POSITIVE]["recall"] == 1.0


def test_empty_reviewed_slice_does_not_crash(tmp_path):
    """Exactly the state right after the *_pred columns land: every reviewed
    row predates them, so there is nothing to score."""
    path = _events_csv(tmp_path, [
        {"bike_type_pred": "", "bike_type": "scooter"},
    ])
    report = summarize_bike_type(path)
    assert report["n_pairs"] == 0
    assert report["coverage"] == 0.0
    assert report["accuracy"] == 0.0
    assert report["disagreements"] == []


def test_normalize_bool_label_rejects_unparseable_values():
    assert normalize_bool_label("True") == config.PHONE_CLASS_POSITIVE
    assert normalize_bool_label("0") == config.PHONE_CLASS_NEGATIVE
    assert normalize_bool_label("maybe") is None
