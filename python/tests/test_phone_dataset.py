"""Tests for vision/phone_dataset.py — Phase 7 phone-use dataset builder
(docs/SPEC.md §2.4.1).

Covers the pure decision layers (which rows count, which frame timestamps
get sampled, the positives floor, the negative:positive cap, and the
grouped-by-crossing split) against tmp_path fixtures, plus one end-to-end
materialize test against a real generated mp4 — no dependency on any
actual pipeline output.

The grouped-split test is the load-bearing one: if frames from a single
crossing ever land in both train and val, val precision/recall stop
measuring anything (the model can score by recognizing the rider), and
those are the numbers §6.2's promotion gate trusts.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config
from vision.phone_dataset import (
    build_dataset_plan,
    crossing_offset_in_clip,
    crossing_window_in_clip,
    filter_marks_to_crossing_window,
    materialize_dataset,
    parse_evidence_times,
    plan_frame_times,
    read_reviewed_phone_rows,
)


def _write_events_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=config.CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in config.CSV_FIELDNAMES})


def _clip(tmp_path, name, seconds=4.0, fps=30, size=(96, 128), sharp=True):
    """Write a real playable mp4 so the materialize path can be exercised.

    `sharp=True` writes high-contrast noise (high variance-of-Laplacian, so
    it clears the blur floor); `sharp=False` writes a flat gray frame (near
    zero variance — the quality gate should reject it)."""
    import cv2

    path = tmp_path / name
    h, w = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(0)
    for _ in range(int(seconds * fps)):
        if sharp:
            frame = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        else:
            frame = np.full((h, w, 3), 128, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("cv2 could not encode an mp4 in this environment")
    return path


def _row(event_id, label, clip_path, marks=""):
    return {
        "event_id": event_id,
        "video_source": "vid",
        "phone_flag": "True" if label == "true" else "False",
        "phone_evidence_times": marks,
        "clip_path": str(clip_path),
        "review_status": "reviewed",
    }


# ---- parse_evidence_times ------------------------------------------------


@pytest.mark.parametrize("raw,expected", [
    ("", []),
    (None, []),
    ("2.5", [2.5]),
    ("4.25;1.5", [1.5, 4.25]),          # sorted on the way out
    ("1.5;;2.5", [1.5, 2.5]),           # tolerates an empty element
    ("1.5;garbage;2.5", [1.5, 2.5]),    # one bad element doesn't kill the row
    ("-1;2.5", [2.5]),                  # negatives dropped
])
def test_parse_evidence_times(raw, expected):
    assert parse_evidence_times(raw) == expected


# ---- read_reviewed_phone_rows -------------------------------------------


def test_read_skips_unusable_rows_with_a_full_accounting(tmp_path):
    clip = _clip(tmp_path, "ok.mp4")
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _row("keep_pos", "true", clip, marks="2.0"),
        _row("keep_neg", "false", clip),
        dict(_row("pending", "false", clip), review_status="pending"),
        dict(_row("no_flag", "false", clip), phone_flag=""),
        _row("gone", "false", tmp_path / "does_not_exist.mp4"),
        _row("pos_unmarked", "true", clip),  # the unplayable-clip escape hatch
    ])

    rows, skipped = read_reviewed_phone_rows(csv_path)

    assert [r["event_id"] for r in rows] == ["keep_pos", "keep_neg"]
    assert skipped == {
        "unreviewed": 1,
        "blank_phone_flag": 1,
        "missing_clip": 1,
        "positive_without_marks": 1,
        "positive_all_marks_outside_window": 0,
        "marks_outside_window": 0,
    }


def test_read_returns_empty_when_csv_absent(tmp_path):
    rows, skipped = read_reviewed_phone_rows(tmp_path / "nope.csv")
    assert rows == []
    assert all(v == 0 for v in skipped.values())


def test_read_ignores_marks_on_negatives(tmp_path):
    """A negative shouldn't carry an anchor (api_save blanks the column), but
    a hand-edited row might — negatives free-sample regardless, so any marks
    are dropped rather than quietly changing how the row is sampled."""
    clip = _clip(tmp_path, "ok.mp4")
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [_row("neg", "false", clip, marks="2.0;3.5")])

    rows, _ = read_reviewed_phone_rows(csv_path)
    assert rows[0]["marks"] == []


# ---- the crossing window (§2.4's at-the-crossing policy) ----------------


def test_crossing_offset_is_nominal_for_a_mid_video_crossing():
    # Crossing at 100s into the video: the clip starts CLIP_SECONDS_BEFORE
    # earlier, so the crossing sits exactly that far into the clip.
    assert crossing_offset_in_clip(100.0) == config.CLIP_SECONDS_BEFORE


def test_crossing_offset_handles_a_start_truncated_clip():
    """A crossing 2.1s into the VIDEO starts its clip at video time 0, so
    the crossing sits at clip time 2.1, not CLIP_SECONDS_BEFORE."""
    assert crossing_offset_in_clip(2.1) == 2.1


def test_crossing_offset_falls_back_on_unparseable_input():
    assert crossing_offset_in_clip("") == config.CLIP_SECONDS_BEFORE
    assert crossing_offset_in_clip(None) == config.CLIP_SECONDS_BEFORE
    assert crossing_offset_in_clip("junk") == config.CLIP_SECONDS_BEFORE


def test_crossing_window_clamps_to_the_clip():
    lo, hi = crossing_window_in_clip(100.0, clip_duration_sec=3.5)
    assert lo == config.CLIP_SECONDS_BEFORE - config.PHONE_JUDGE_WINDOW_BEFORE_SEC
    assert hi == 3.5  # after-side truncated at the clip's real end


def test_filter_marks_keeps_at_crossing_marks_and_drops_distant_ones():
    """Marks near the crossing (with half-a-sample-window slack) survive;
    a mark seconds away — the stopped-to-phone case the policy exists
    for — is dropped."""
    center = float(config.CLIP_SECONDS_BEFORE)
    slack = config.PHONE_EVIDENCE_WINDOW_SEC / 2.0
    near = center + config.PHONE_JUDGE_WINDOW_AFTER_SEC + slack - 0.01
    far = center + config.PHONE_JUDGE_WINDOW_AFTER_SEC + slack + 0.5

    kept, dropped = filter_marks_to_crossing_window([center, near, far], 100.0)
    assert kept == [center, near]
    assert dropped == [far]


def test_read_excludes_a_positive_whose_every_mark_is_off_crossing(tmp_path):
    """All marks outside the window -> the row is EXCLUDED (not converted
    to a negative — an old-policy True label is not a safe negative), and
    both counters report it."""
    clip = _clip(tmp_path, "ok.mp4")
    csv_path = tmp_path / "events.csv"
    far_mark = config.CLIP_SECONDS_BEFORE + config.PHONE_JUDGE_WINDOW_AFTER_SEC + 1.5
    _write_events_csv(csv_path, [
        dict(_row("pos_off_crossing", "true", clip, marks=str(far_mark)),
             crossed_time_sec="100.0"),
    ])

    rows, skipped = read_reviewed_phone_rows(csv_path)
    assert rows == []
    assert skipped["positive_all_marks_outside_window"] == 1
    assert skipped["marks_outside_window"] == 1


def test_read_drops_only_the_off_crossing_marks_of_a_mixed_positive(tmp_path):
    clip = _clip(tmp_path, "ok.mp4")
    csv_path = tmp_path / "events.csv"
    near_mark = float(config.CLIP_SECONDS_BEFORE)
    far_mark = config.CLIP_SECONDS_BEFORE + config.PHONE_JUDGE_WINDOW_AFTER_SEC + 1.5
    _write_events_csv(csv_path, [
        dict(_row("pos_mixed", "true", clip, marks=f"{near_mark};{far_mark}"),
             crossed_time_sec="100.0"),
    ])

    rows, skipped = read_reviewed_phone_rows(csv_path)
    assert rows[0]["marks"] == [near_mark]
    assert skipped["marks_outside_window"] == 1
    assert skipped["positive_all_marks_outside_window"] == 0


def test_negative_frames_sample_only_the_crossing_window():
    """The training half of train/inference consistency: negative frames
    must come from the same window PhoneCrossingJudge actually judges,
    not the whole 6s clip."""
    row = {"label": "false", "marks": [], "crossed_time_sec": "100.0"}
    times = plan_frame_times(row, clip_duration_sec=6.0, negative_frames=6)

    lo, hi = crossing_window_in_clip("100.0", clip_duration_sec=6.0)
    assert times
    assert all(lo <= t <= hi for t in times)


def test_negative_frames_without_crossed_time_free_sample_the_clip():
    """Rows built without the key (older callers, hand-built tests) keep
    the pre-policy whole-clip behavior rather than guessing a center."""
    row = {"label": "false", "marks": []}
    times = plan_frame_times(row, clip_duration_sec=6.0, negative_frames=6)
    assert times[0] < config.CLIP_SECONDS_BEFORE - config.PHONE_JUDGE_WINDOW_BEFORE_SEC
    assert times[-1] > config.CLIP_SECONDS_BEFORE + config.PHONE_JUDGE_WINDOW_AFTER_SEC


# ---- plan_frame_times ---------------------------------------------------


def test_positive_frames_stay_inside_the_window_around_each_mark():
    row = {"label": "true", "marks": [2.0]}
    times = plan_frame_times(row, clip_duration_sec=6.0, frames_per_mark=4)

    half = config.PHONE_EVIDENCE_WINDOW_SEC / 2
    assert len(times) == 4
    assert all(2.0 - half <= t <= 2.0 + half for t in times), times


def test_positive_window_clamps_at_clip_bounds():
    """A mark near the start yields a lopsided-but-valid window, never a
    negative timestamp cv2 would refuse to seek to."""
    row = {"label": "true", "marks": [0.05]}
    times = plan_frame_times(row, clip_duration_sec=6.0, frames_per_mark=4)

    assert times, "a mark near t=0 should still produce frames"
    assert all(t >= 0 for t in times)
    assert all(t <= 6.0 for t in times)


def test_negative_frames_spread_across_the_clip_without_hitting_the_edges():
    row = {"label": "false", "marks": []}
    times = plan_frame_times(row, clip_duration_sec=6.0, negative_frames=6)

    assert len(times) == 6
    assert times[0] > 0.0, "first encoded frame is the most artifact-prone"
    assert times[-1] < 6.0
    # Evenly spaced — no clustering
    gaps = [round(b - a, 3) for a, b in zip(times, times[1:])]
    assert len(set(gaps)) == 1, gaps


def test_multiple_marks_produce_frames_around_each():
    row = {"label": "true", "marks": [1.0, 4.0]}
    times = plan_frame_times(row, clip_duration_sec=6.0, frames_per_mark=3)

    near_first = [t for t in times if abs(t - 1.0) <= config.PHONE_EVIDENCE_WINDOW_SEC]
    near_second = [t for t in times if abs(t - 4.0) <= config.PHONE_EVIDENCE_WINDOW_SEC]
    assert len(near_first) == 3
    assert len(near_second) == 3


def test_frames_are_capped_and_deduped():
    """Many marks would blow past the per-crossing ceiling; duplicate
    timestamps would be byte-identical training images."""
    row = {"label": "true", "marks": [1.0, 1.0, 2.0, 3.0, 4.0, 5.0]}
    times = plan_frame_times(row, clip_duration_sec=6.0, frames_per_mark=4, max_frames=5)

    assert len(times) == 5
    assert len(set(times)) == len(times)


def test_zero_duration_clip_yields_no_frames():
    row = {"label": "false", "marks": []}
    assert plan_frame_times(row, clip_duration_sec=0.0) == []


# ---- build_dataset_plan -------------------------------------------------


def test_plan_blocks_below_the_positives_floor(tmp_path):
    clip = _clip(tmp_path, "ok.mp4")
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _row("p1", "true", clip, marks="2.0"),
        *[_row(f"n{i}", "false", clip) for i in range(10)],
    ])

    plan = build_dataset_plan(csv_path, min_positives=5)

    assert plan["insufficient"] == {"true": 1}
    assert plan["splits"] == {}, "nothing should be split while the rare class is short"


def test_split_is_grouped_by_crossing(tmp_path):
    """The correctness property: an event_id appears in train or val, never
    both. Frames are generated per row downstream, so a row landing on one
    side is what keeps its frames from leaking across the split."""
    clip = _clip(tmp_path, "ok.mp4")
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        *[_row(f"p{i}", "true", clip, marks="2.0") for i in range(8)],
        *[_row(f"n{i}", "false", clip) for i in range(8)],
    ])

    plan = build_dataset_plan(csv_path, min_positives=2, max_negative_ratio=0)

    for label, split in plan["splits"].items():
        train_ids = {r["event_id"] for r in split["train"]}
        val_ids = {r["event_id"] for r in split["val"]}
        assert not (train_ids & val_ids), f"{label}: {train_ids & val_ids} in both splits"
        assert train_ids and val_ids, f"{label} split left a side empty"


def test_split_is_deterministic_for_a_given_seed(tmp_path):
    clip = _clip(tmp_path, "ok.mp4")
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        *[_row(f"p{i}", "true", clip, marks="2.0") for i in range(6)],
        *[_row(f"n{i}", "false", clip) for i in range(6)],
    ])

    def val_ids(seed):
        plan = build_dataset_plan(csv_path, min_positives=2, seed=seed, max_negative_ratio=0)
        return {lbl: sorted(r["event_id"] for r in s["val"])
                for lbl, s in plan["splits"].items()}

    assert val_ids(42) == val_ids(42)
    assert val_ids(42) != val_ids(7), "different seeds should shuffle differently"


def test_negative_cap_subsamples_whole_crossings_and_reports_the_drop(tmp_path):
    """Positives are rare, so an uncapped split runs heavily negative. The
    cap drops whole crossings (never part of one) and says how many."""
    clip = _clip(tmp_path, "ok.mp4")
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        *[_row(f"p{i}", "true", clip, marks="2.0") for i in range(3)],
        *[_row(f"n{i}", "false", clip) for i in range(60)],
    ])

    plan = build_dataset_plan(csv_path, min_positives=2, max_negative_ratio=2.0)

    assert plan["dropped_negatives"] > 0
    kept = len(plan["splits"]["false"]["train"]) + len(plan["splits"]["false"]["val"])
    assert kept == 60 - plan["dropped_negatives"]
    assert plan["estimated_frames"]["false"] <= plan["estimated_frames"]["true"] * 2.0


def test_negative_cap_disabled_keeps_every_negative(tmp_path):
    clip = _clip(tmp_path, "ok.mp4")
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        *[_row(f"p{i}", "true", clip, marks="2.0") for i in range(2)],
        *[_row(f"n{i}", "false", clip) for i in range(20)],
    ])

    plan = build_dataset_plan(csv_path, min_positives=2, max_negative_ratio=0)

    assert plan["dropped_negatives"] == 0
    kept = len(plan["splits"]["false"]["train"]) + len(plan["splits"]["false"]["val"])
    assert kept == 20


# ---- materialize_dataset (decodes real video) ---------------------------


def test_materialize_writes_frames_into_class_folders(tmp_path):
    clip = _clip(tmp_path, "ok.mp4", seconds=4.0)
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        *[_row(f"p{i}", "true", clip, marks="2.0") for i in range(4)],
        *[_row(f"n{i}", "false", clip) for i in range(4)],
    ])
    plan = build_dataset_plan(csv_path, min_positives=2, max_negative_ratio=0)

    out = tmp_path / "v1"
    result = materialize_dataset(plan, out)

    assert result["counts"], "expected frames in at least one split"
    written = list(out.rglob("*.jpg"))
    assert written, "no frames written"
    # Every frame is filed under its split and class, and named by event_id
    # so two videos' clips can't collide.
    for jpg in written:
        assert jpg.parent.name in ("true", "false")
        assert jpg.parent.parent.name in ("train", "val")
        assert jpg.stem.split("_f")[0].startswith(("p", "n"))


def test_materialize_quality_gate_drops_flat_frames(tmp_path):
    """A flat gray clip has near-zero variance-of-Laplacian — every frame
    should be rejected rather than contributing its least-bad smear."""
    blurry = _clip(tmp_path, "flat.mp4", seconds=4.0, sharp=False)
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        *[_row(f"p{i}", "true", blurry, marks="2.0") for i in range(2)],
        *[_row(f"n{i}", "false", blurry) for i in range(2)],
    ])
    plan = build_dataset_plan(csv_path, min_positives=2, max_negative_ratio=0)

    result = materialize_dataset(plan, tmp_path / "v1")

    assert result["dropped_blurry"] > 0
    assert not list((tmp_path / "v1").rglob("*.jpg"))


def test_materialize_reports_unreadable_clip_without_raising(tmp_path):
    """One corrupt mp4 shouldn't abort a build with hundreds of good ones."""
    good = _clip(tmp_path, "ok.mp4")
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not actually a video")

    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        *[_row(f"p{i}", "true", good, marks="2.0") for i in range(3)],
        _row("p_bad", "true", bad, marks="2.0"),
        *[_row(f"n{i}", "false", good) for i in range(3)],
    ])
    plan = build_dataset_plan(csv_path, min_positives=2, max_negative_ratio=0)

    result = materialize_dataset(plan, tmp_path / "v1")

    assert "p_bad" in result["unreadable_clips"]
    assert list((tmp_path / "v1").rglob("*.jpg")), "good clips should still contribute"
