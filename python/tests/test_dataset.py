"""Tests for vision/dataset.py — Phase 6 bike-type training dataset
builder (docs/SPEC.md §2.5.4).

Covers the three pure decision steps (which rows count, the min-images
guardrail, the stratified split) plus the two filesystem-touching helpers
(materialize_dataset, next_version_dir), all against tmp_path fixtures —
no dependency on any real events.csv/crop from an actual pipeline run.
"""

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config
from vision.dataset import (
    build_dataset_plan,
    latest_version_dir,
    materialize_dataset,
    next_version_dir,
    read_reviewed_bike_type_rows,
)



def _write_events_csv(path, rows):
    """Write a minimal events.csv containing exactly `rows` (each a dict
    with whatever subset of config.CSV_FIELDNAMES the test cares about —
    missing columns are filled blank, same as a real DictWriter would
    produce for any column a caller didn't set)."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=config.CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            full_row = {field: row.get(field, "") for field in config.CSV_FIELDNAMES}
            writer.writerow(full_row)


def _make_row(event_id, label, review_status="reviewed", crop_path=None):
    return {
        "event_id": event_id,
        "video_source": "test_video",
        "bike_type": label,
        "review_status": review_status,
        "crop_path": crop_path or "",
    }


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-jpg-bytes")
    return str(path)


# --- read_reviewed_bike_type_rows -------------------------------------

def test_read_reviewed_rows_skips_unreviewed(tmp_path):
    events_csv = tmp_path / "events.csv"
    crop = _touch(tmp_path / "crop1.jpg")
    _write_events_csv(events_csv, [
        _make_row("e1", "electric_citibike", review_status="pending", crop_path=crop),
    ])

    rows, skipped = read_reviewed_bike_type_rows(events_csv)

    assert rows == []
    assert skipped["unreviewed"] == 1
    assert skipped["blank_or_unsure"] == 0
    assert skipped["missing_crop"] == 0


def test_read_reviewed_rows_skips_blank_and_unsure(tmp_path):
    events_csv = tmp_path / "events.csv"
    crop = _touch(tmp_path / "crop1.jpg")
    _write_events_csv(events_csv, [
        _make_row("e1", "", crop_path=crop),
        _make_row("e2", "unsure", crop_path=crop),
    ])

    rows, skipped = read_reviewed_bike_type_rows(events_csv)

    assert rows == []
    assert skipped["blank_or_unsure"] == 2


def test_read_reviewed_rows_skips_missing_crop_file(tmp_path):
    events_csv = tmp_path / "events.csv"
    missing_crop = str(tmp_path / "does_not_exist.jpg")
    _write_events_csv(events_csv, [
        _make_row("e1", "electric_citibike", crop_path=missing_crop),
    ])

    rows, skipped = read_reviewed_bike_type_rows(events_csv)

    assert rows == []
    assert skipped["missing_crop"] == 1


def test_read_reviewed_rows_keeps_valid_rows(tmp_path):
    events_csv = tmp_path / "events.csv"
    crop = _touch(tmp_path / "crop1.jpg")
    _write_events_csv(events_csv, [
        _make_row("e1", "electric_citibike", crop_path=crop),
    ])

    rows, skipped = read_reviewed_bike_type_rows(events_csv)

    assert len(rows) == 1
    assert rows[0]["event_id"] == "e1"
    assert rows[0]["label"] == "electric_citibike"
    assert rows[0]["crop_path"] == crop
    assert sum(skipped.values()) == 0


def test_read_reviewed_rows_missing_events_csv_returns_empty(tmp_path):
    rows, skipped = read_reviewed_bike_type_rows(tmp_path / "nope.csv")

    assert rows == []
    assert skipped == {"unreviewed": 0, "blank_or_unsure": 0, "missing_crop": 0}


# --- build_dataset_plan -------------------------------------------------

def _events_csv_with_n_per_class(tmp_path, counts_by_label):
    """Build an events.csv with `counts_by_label[label]` reviewed, valid
    rows for each label, each pointing at its own real (touched) crop
    file. Returns the events_csv path."""
    events_csv = tmp_path / "events.csv"
    rows = []
    i = 0
    for label, count in counts_by_label.items():
        for _ in range(count):
            crop = _touch(tmp_path / "crops" / f"crop_{i}.jpg")
            rows.append(_make_row(f"e{i}", label, crop_path=crop))
            i += 1
    _write_events_csv(events_csv, rows)
    return events_csv


def test_build_dataset_plan_reports_no_data_and_insufficient_classes(tmp_path):
    events_csv = _events_csv_with_n_per_class(tmp_path, {
        "electric_citibike": 25,
        "regular_citibike": 5,
        # other_ebike / other_road_bike / scooter: zero rows at all
    })

    plan = build_dataset_plan(events_csv, min_per_class=20, val_ratio=0.2, seed=1)

    assert "electric_citibike" in plan["splits"]
    assert plan["insufficient_classes"] == {"regular_citibike": 5}
    assert set(plan["no_data_classes"]) == {"other_ebike", "other_road_bike", "scooter"}


def test_build_dataset_plan_stratified_split_sizes(tmp_path):
    events_csv = _events_csv_with_n_per_class(tmp_path, {"electric_citibike": 20})

    plan = build_dataset_plan(events_csv, min_per_class=20, val_ratio=0.25, seed=1)

    split = plan["splits"]["electric_citibike"]
    assert len(split["train"]) + len(split["val"]) == 20
    assert len(split["val"]) == 5  # 25% of 20


def test_build_dataset_plan_no_usable_classes_yields_empty_splits(tmp_path):
    events_csv = _events_csv_with_n_per_class(tmp_path, {"electric_citibike": 3})

    plan = build_dataset_plan(events_csv, min_per_class=20)

    assert plan["splits"] == {}
    assert plan["insufficient_classes"] == {"electric_citibike": 3}


def test_build_dataset_plan_is_deterministic_for_same_seed(tmp_path):
    events_csv = _events_csv_with_n_per_class(tmp_path, {"electric_citibike": 20})

    plan_a = build_dataset_plan(events_csv, min_per_class=20, val_ratio=0.25, seed=7)
    plan_b = build_dataset_plan(events_csv, min_per_class=20, val_ratio=0.25, seed=7)

    val_ids_a = sorted(r["event_id"] for r in plan_a["splits"]["electric_citibike"]["val"])
    val_ids_b = sorted(r["event_id"] for r in plan_b["splits"]["electric_citibike"]["val"])
    assert val_ids_a == val_ids_b


# --- materialize_dataset -------------------------------------------------

def test_materialize_dataset_writes_expected_layout(tmp_path):
    events_csv = _events_csv_with_n_per_class(tmp_path, {"electric_citibike": 20})
    plan = build_dataset_plan(events_csv, min_per_class=20, val_ratio=0.25, seed=1)

    out_dir = tmp_path / "training_out"
    counts = materialize_dataset(plan, out_dir)

    assert counts["train"]["electric_citibike"] == 15
    assert counts["val"]["electric_citibike"] == 5

    train_files = list((out_dir / "train" / "electric_citibike").glob("*.jpg"))
    val_files = list((out_dir / "val" / "electric_citibike").glob("*.jpg"))
    assert len(train_files) == 15
    assert len(val_files) == 5


def test_materialize_dataset_copies_do_not_disturb_source_crop(tmp_path):
    events_csv = _events_csv_with_n_per_class(tmp_path, {"electric_citibike": 20})
    plan = build_dataset_plan(events_csv, min_per_class=20, val_ratio=0.25, seed=1)
    out_dir = tmp_path / "training_out"

    materialize_dataset(plan, out_dir)

    # Every original crop file (in tmp_path/crops/) must still exist
    # untouched — materialize_dataset copies, never moves.
    original_crops = list((tmp_path / "crops").glob("*.jpg"))
    assert len(original_crops) == 20


# --- next_version_dir -------------------------------------------------

def test_next_version_dir_starts_at_v1_for_empty_base(tmp_path):
    base = tmp_path / "bike_type"
    result = next_version_dir(base)
    assert result == base / "v1"


def test_next_version_dir_increments_past_existing_versions(tmp_path):
    base = tmp_path / "bike_type"
    (base / "v1").mkdir(parents=True)
    (base / "v2").mkdir(parents=True)

    result = next_version_dir(base)

    assert result == base / "v3"


def test_next_version_dir_ignores_non_matching_dirs(tmp_path):
    base = tmp_path / "bike_type"
    (base / "v1").mkdir(parents=True)
    (base / "not_a_version").mkdir(parents=True)

    result = next_version_dir(base)

    assert result == base / "v2"


def test_next_version_dir_with_prefix_matches_prefixed_versions_only(tmp_path):
    base = tmp_path / "models"
    (base / "bike_type_classifier_v1").mkdir(parents=True)
    (base / "bike_type_classifier_v2").mkdir(parents=True)
    (base / "v1").mkdir(parents=True)  # unrelated bare-v1, must not count

    result = next_version_dir(base, prefix="bike_type_classifier_")

    assert result == base / "bike_type_classifier_v3"


def test_next_version_dir_with_prefix_starts_at_v1(tmp_path):
    base = tmp_path / "models"
    result = next_version_dir(base, prefix="bike_type_classifier_")
    assert result == base / "bike_type_classifier_v1"


# --- latest_version_dir -------------------------------------------------

def test_latest_version_dir_returns_none_for_empty_base(tmp_path):
    base = tmp_path / "bike_type"
    assert latest_version_dir(base) is None


def test_latest_version_dir_returns_none_for_missing_base(tmp_path):
    base = tmp_path / "does_not_exist"
    assert latest_version_dir(base) is None


def test_latest_version_dir_returns_highest_existing_version(tmp_path):
    base = tmp_path / "bike_type"
    (base / "v1").mkdir(parents=True)
    (base / "v3").mkdir(parents=True)
    (base / "v2").mkdir(parents=True)

    assert latest_version_dir(base) == base / "v3"


def test_latest_version_dir_with_prefix(tmp_path):
    base = tmp_path / "models"
    (base / "bike_type_classifier_v1").mkdir(parents=True)
    (base / "bike_type_classifier_v2").mkdir(parents=True)

    result = latest_version_dir(base, prefix="bike_type_classifier_")

    assert result == base / "bike_type_classifier_v2"

