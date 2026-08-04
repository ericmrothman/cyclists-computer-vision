"""Tests for vision/events.py's end-of-run dirty-row reconciliation
(docs/SPEC.md §2.7, 2026-07-25 redesign), and the Phase 6 bike-type
classifier inference integration (docs/SPEC.md §2.5.6).

The critical property under test for reconciliation: `reconcile_dirty_
rows` must NEVER clobber a row a human reviewer has already finalized
(`review_status == "reviewed"`), and even for a still-`pending` row it
must only ever correct `config.EVENT_RECONCILABLE_FIELDS`
(`phone_flag`/`clip_path`) — never `direction`/`bike_type`/
`review_status`/`reviewed_by`/`reviewed_at`. A previous version of this
method copied the ENTIRE in-memory record back over the disk row, which
would silently overwrite a reviewer's corrections and review bookkeeping
with this run's stale in-memory values the next time the same video was
re-processed (e.g. after a detector fix landed).

The critical property under test for the classifier integration: a
crossing's finalized row must be prefilled with whatever `(label,
source)` an injected `bike_type_classifier` returns, using the exact
same in-memory `bike_crop` that's already computed for the crop/thumb
save — and must degrade to today's blank `("", "")` when no classifier
is wired in at all (the default), exactly as before this feature
existed.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config  # noqa: E402
from vision.events import (  # noqa: E402
    EventLogger,
    count_pending_reviews,
    is_pending,
    reset_video_source_outputs,
)



def _write_events_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=config.CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _read_events_csv(path):
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def _blank_row(**overrides):
    row = {field: "" for field in config.CSV_FIELDNAMES}
    row.update({
        "event_id": "vid_bike1",
        "video_source": "vid",
        "track_id": "1",
        "crossed_frame": "100",
        "crossed_time_sec": "4.0",
        "direction": "correct",
        "claimed_by_line": "main_flow",
        "phone_flag": "False",
        "clip_path": "",
        "review_status": "pending",
        "reviewed_by": "",
        "reviewed_at": "",
        "bike_type": "",
        "bike_type_source": "",
        "created_at": "2026-07-25T10:00:00",
    })
    row.update(overrides)
    return row


def _make_logger_with_dirty_row(tmp_path, event_id="vid_bike1", bike_id=1):
    """Build an EventLogger already primed with a dirty in-memory record
    for `bike_id`/`event_id` — i.e. it thinks that row's phone_flag/
    clip_path need correcting on disk, exactly the state
    flag_phone_usage/attach_clip would leave behind mid-run."""
    logger = EventLogger(
        "vid", 10, 100, 100, {}, save_data=True, save_crops=False,
        save_thumbs=False, data_dir=str(tmp_path),
    )
    # Populate exactly the bookkeeping flag_phone_usage/attach_clip would
    # have populated, without needing a real crossing/finalize pass.
    logger.event_id_by_bike_id[bike_id] = event_id
    logger.existing_event_ids.add(event_id)
    logger.records[bike_id] = {
        "event_id": event_id,
        "phone_flag": True,
        "clip_path": "/some/new/clip.mp4",
        # Deliberately stale/blank in-memory values for fields this run
        # has no business overwriting on disk.
        "direction": "wrong",
        "bike_type": "scooter",
    }
    logger.dirty_event_ids.add(event_id)
    return logger


def test_reconcile_skips_a_row_already_reviewed(tmp_path):
    """The load-bearing guarantee: a human-finalized row must survive a
    reconcile pass completely untouched, even though it's marked dirty —
    not even phone_flag/clip_path get corrected once review_status is
    "reviewed"."""
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _blank_row(
            event_id="vid_bike1", review_status="reviewed", reviewed_by="alice",
            reviewed_at="2026-07-25T11:00:00", direction="wrong", bike_type="unsure",
            phone_flag="False", clip_path="/old/clip.mp4",
        ),
    ])

    logger = _make_logger_with_dirty_row(tmp_path)
    logger.reconcile_dirty_rows()

    rows = _read_events_csv(csv_path)
    assert len(rows) == 1
    row = rows[0]
    # Nothing changed — not review bookkeeping, not the reviewer's own
    # direction/bike_type corrections, and NOT EVEN phone_flag/clip_path.
    assert row["review_status"] == "reviewed"
    assert row["reviewed_by"] == "alice"
    assert row["reviewed_at"] == "2026-07-25T11:00:00"
    assert row["direction"] == "wrong"
    assert row["bike_type"] == "unsure"
    assert row["phone_flag"] == "False"
    assert row["clip_path"] == "/old/clip.mp4"


def test_reconcile_corrects_reconcilable_fields_on_a_pending_row(tmp_path):
    """The normal, intended case: a still-pending row DOES get
    phone_flag/clip_path corrected from the in-memory record."""
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _blank_row(
            event_id="vid_bike1", review_status="pending",
            phone_flag="False", clip_path="",
        ),
    ])

    logger = _make_logger_with_dirty_row(tmp_path)
    logger.reconcile_dirty_rows()

    rows = _read_events_csv(csv_path)
    row = rows[0]
    assert row["phone_flag"] == "True"
    assert row["clip_path"] == "/some/new/clip.mp4"
    # Still untouched — reconcile must never touch review bookkeeping or
    # direction/bike_type, even on a pending row.
    assert row["review_status"] == "pending"
    assert row["reviewed_by"] == ""


def test_reconcile_never_touches_direction_or_bike_type(tmp_path):
    """Narrower assertion of the same guarantee: even on a pending row,
    only EVENT_RECONCILABLE_FIELDS may change — direction/bike_type (the
    reviewer-editable fields, config.EVENT_EDITABLE_FIELDS) must retain
    whatever was already on disk, not whatever stale value happens to be
    sitting in the in-memory record."""
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _blank_row(
            event_id="vid_bike1", review_status="pending",
            direction="correct", bike_type="regular_citibike",
        ),
    ])

    logger = _make_logger_with_dirty_row(tmp_path)
    logger.reconcile_dirty_rows()

    rows = _read_events_csv(csv_path)
    row = rows[0]
    # In-memory record said direction="wrong"/bike_type="scooter" — must
    # NOT have been copied over the on-disk values.
    assert row["direction"] == "correct"
    assert row["bike_type"] == "regular_citibike"


def test_reconcile_leaves_non_dirty_rows_completely_untouched(tmp_path):
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _blank_row(event_id="vid_bike1", review_status="pending", phone_flag="False"),
        _blank_row(event_id="vid_bike2", review_status="pending", phone_flag="True",
                   direction="wrong"),
    ])

    logger = _make_logger_with_dirty_row(tmp_path, event_id="vid_bike1", bike_id=1)
    logger.reconcile_dirty_rows()

    rows = {r["event_id"]: r for r in _read_events_csv(csv_path)}
    # vid_bike2 was never marked dirty — completely untouched.
    assert rows["vid_bike2"]["phone_flag"] == "True"
    assert rows["vid_bike2"]["direction"] == "wrong"


# --- reset_video_source_outputs (2026-07-26 fresh-run replace fix) --------
#
# The bug this guards against: events.csv de-dupes on
# event_id = f"{video_stem}_bike{track_id}", but track_id is reassigned
# fresh by the tracker every run and isn't stable across re-runs
# (especially after a camera-profile edit reshuffles tripline geometry).
# Re-processing the same video used to leave the SAME physical bike
# logged twice — once under its old track_id from an earlier run, once
# under a new one from the latest run. reset_video_source_outputs makes a
# from-scratch run always REPLACE a prior run's rows/artifacts for that
# one video_source instead of accumulating alongside them.

def test_reset_removes_only_rows_for_the_given_video_source(tmp_path):
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _blank_row(event_id="vidA_bike26", video_source="vidA", track_id="26"),
        _blank_row(event_id="vidA_bike98", video_source="vidA", track_id="98"),
        _blank_row(event_id="vidB_bike5", video_source="vidB", track_id="5"),
    ])

    removed = reset_video_source_outputs(tmp_path, "vidA")

    assert removed == 2
    rows = _read_events_csv(csv_path)
    assert len(rows) == 1
    assert rows[0]["event_id"] == "vidB_bike5"


def test_reset_is_a_no_op_when_video_source_has_no_rows(tmp_path):
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _blank_row(event_id="vidB_bike5", video_source="vidB", track_id="5"),
    ])

    removed = reset_video_source_outputs(tmp_path, "vidA")

    assert removed == 0
    rows = _read_events_csv(csv_path)
    assert len(rows) == 1
    assert rows[0]["event_id"] == "vidB_bike5"


def test_reset_is_a_no_op_when_events_csv_does_not_exist_yet(tmp_path):
    # First-ever run of any video — nothing on disk at all. Must not
    # raise just because events.csv doesn't exist yet.
    removed = reset_video_source_outputs(tmp_path, "vidA")
    assert removed == 0


def test_reset_removes_crops_clips_preview_and_debug_csv_for_that_video_only(tmp_path):
    (tmp_path / "crops" / "vidA").mkdir(parents=True)
    (tmp_path / "crops" / "vidA" / "bike_26_f9.jpg").write_bytes(b"x")
    (tmp_path / "crops" / "vidA" / "thumbs").mkdir()
    (tmp_path / "crops" / "vidB").mkdir(parents=True)
    (tmp_path / "crops" / "vidB" / "bike_5_f1.jpg").write_bytes(b"x")

    (tmp_path / "clips" / "vidA").mkdir(parents=True)
    (tmp_path / "clips" / "vidA" / "bike_26.mp4").write_bytes(b"x")
    (tmp_path / "clips" / "vidB").mkdir(parents=True)
    (tmp_path / "clips" / "vidB" / "bike_5.mp4").write_bytes(b"x")

    (tmp_path / "_preview").mkdir()
    (tmp_path / "_preview" / "vidA_latest.jpg").write_bytes(b"x")
    (tmp_path / "_preview" / "vidB_latest.jpg").write_bytes(b"x")

    (tmp_path / "vidA.debug_detections.csv").write_text("frame,class\n")
    (tmp_path / "vidB.debug_detections.csv").write_text("frame,class\n")

    reset_video_source_outputs(tmp_path, "vidA")

    # vidA's artifacts are gone...
    assert not (tmp_path / "crops" / "vidA").exists()
    assert not (tmp_path / "clips" / "vidA").exists()
    assert not (tmp_path / "_preview" / "vidA_latest.jpg").exists()
    assert not (tmp_path / "vidA.debug_detections.csv").exists()
    # ...but vidB's are completely untouched.
    assert (tmp_path / "crops" / "vidB" / "bike_5_f1.jpg").exists()
    assert (tmp_path / "clips" / "vidB" / "bike_5.mp4").exists()
    assert (tmp_path / "_preview" / "vidB_latest.jpg").exists()
    assert (tmp_path / "vidB.debug_detections.csv").exists()


def test_a_fresh_eventlogger_after_reset_has_no_stale_existing_event_ids(tmp_path):
    """End-to-end version of the bug: simulate a prior run's row under
    an old track_id, reset for a fresh run, then confirm a brand new
    EventLogger (as run_vision.py constructs after the reset call) has
    no memory of the old event_id at all — so a re-run that assigns a
    DIFFERENT track_id to the same physical bike doesn't end up with two
    rows for it."""
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _blank_row(event_id="vid_bike26", video_source="vid", track_id="26",
                   claimed_by_line="bottom_right_corner"),
    ])

    reset_video_source_outputs(tmp_path, "vid")

    logger = EventLogger(
        "vid", 10, 100, 100, {}, save_data=True, save_crops=False,
        save_thumbs=False, data_dir=str(tmp_path),
    )
    assert logger.existing_event_ids == set()

    rows = _read_events_csv(csv_path)
    assert rows == []


# --- Phase 6: bike-type classifier inference integration
# (docs/SPEC.md §2.5.6) --------------------------------------------------
#
# Exercises a full, real maybe_queue_crossing -> add_frame -> finalize
# cycle (unlike the reconciliation tests above, which poke at `.records`
# directly) so the classifier is genuinely consulted on the same
# `bike_crop` computed for the crop/thumb save, not just unit-tested in
# isolation.

class _FakeClassifier:
    """Stand-in for vision.bike_type_classifier.BikeTypeClassifier —
    records every crop it's asked to predict on and returns a fixed
    (label, source) pair, so tests can assert both the CSV outcome and
    that the classifier was actually invoked with a real image."""

    def __init__(self, label="electric_citibike", source="model:bike_type_classifier_v1"):
        self.label = label
        self.source = source
        self.calls = []

    def predict(self, bike_crop):
        self.calls.append(bike_crop)
        return self.label, self.source


def _run_one_crossing(tmp_path, bike_type_classifier=None):
    """Drive a minimal but real crossing through EventLogger end to end:
    a single bike_id with one frame of box history, one buffered frame,
    a queued crossing, and a finalize call — the same sequence
    run_vision.py's frame loop performs, just condensed to one bike/one
    frame."""
    bike_box_history = {1: [(100, (10, 10, 50, 50))]}
    logger = EventLogger(
        "vid", 10, 100, 100, bike_box_history, save_data=True, save_crops=False,
        save_thumbs=False, data_dir=str(tmp_path), bike_type_classifier=bike_type_classifier,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    logger.add_frame(100, frame)
    logger.maybe_queue_crossing(1, 100, "correct", claimed_by_line="main_flow")
    logger.finalize_all_remaining()
    return logger


def test_no_classifier_wired_in_leaves_bike_type_blank(tmp_path):
    """Default/pre-§2.5.6 behavior: with no classifier injected at all
    (the EventLogger default), bike_type/bike_type_source stay blank,
    exactly as every existing call site/test already expects."""
    logger = _run_one_crossing(tmp_path, bike_type_classifier=None)

    rows = _read_events_csv(tmp_path / "events.csv")
    assert len(rows) == 1
    assert rows[0]["bike_type"] == ""
    assert rows[0]["bike_type_source"] == ""
    assert logger.records[1]["bike_type"] == ""


def test_injected_classifier_prefills_bike_type_on_the_finalized_row(tmp_path):
    """The new behavior: an injected classifier's prediction lands
    straight in the finalized row's bike_type/bike_type_source columns,
    and was actually called with a real (non-empty) crop."""
    fake = _FakeClassifier(label="regular_citibike", source="model:bike_type_classifier_v1")
    logger = _run_one_crossing(tmp_path, bike_type_classifier=fake)

    rows = _read_events_csv(tmp_path / "events.csv")
    assert len(rows) == 1
    assert rows[0]["bike_type"] == "regular_citibike"
    assert rows[0]["bike_type_source"] == "model:bike_type_classifier_v1"

    # Actually invoked once, with a real (non-empty) crop — not just a
    # hardcoded return value never exercised against real image data.
    assert len(fake.calls) == 1
    assert fake.calls[0].shape[0] > 0
    assert fake.calls[0].shape[1] > 0


def test_classifier_still_consulted_even_when_save_crops_and_thumbs_are_off(tmp_path):
    """A --no-save-crops --no-save-thumbs diagnostic run must still run
    the classifier on the in-memory crop — saving the crop to disk and
    computing it for classification are independent concerns (see
    _finalize_pending_crossing's save_crops/save_thumbs/
    bike_type_classifier-is-not-None condition)."""
    fake = _FakeClassifier()
    bike_box_history = {1: [(100, (10, 10, 50, 50))]}
    logger = EventLogger(
        "vid", 10, 100, 100, bike_box_history, save_data=True, save_crops=False,
        save_thumbs=False, data_dir=str(tmp_path), bike_type_classifier=fake,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    logger.add_frame(100, frame)
    logger.maybe_queue_crossing(1, 100, "correct", claimed_by_line="main_flow")
    logger.finalize_all_remaining()

    assert len(fake.calls) == 1
    rows = _read_events_csv(tmp_path / "events.csv")
    assert rows[0]["bike_type"] == fake.label
    # No crop/thumb file was written — save_crops/save_thumbs were both off.
    assert rows[0]["crop_path"] == ""


# --- Phase 7: phone-use prediction bookkeeping
# (docs/SPEC.md §2.4, §2.4.1) --------------------------------------------
#
# EventLogger no longer runs any classifier itself (2026-07-31 redesign,
# §2.4): vision/phone_judgment.py judges each crossing AT the crossing,
# from the live frame buffer, and run_vision.py feeds the result into
# apply_phone_prediction — so these tests call apply_phone_prediction
# directly, exactly as run_vision's _drain_phone_judgments does. Both
# orderings are tested — judgment landing after the row was written (the
# normal case: the ~1s crossing window outlasts the few-frame
# crop-selection window that finalizes the row) and judgment landing
# before it.

def _phone_logger(tmp_path):
    bike_box_history = {1: [(100, (10, 10, 50, 50))]}
    logger = EventLogger(
        "vid", 10, 100, 100, bike_box_history, save_data=True, save_crops=False,
        save_thumbs=False, data_dir=str(tmp_path),
    )
    logger.add_frame(100, np.zeros((100, 100, 3), dtype=np.uint8))
    logger.maybe_queue_crossing(1, 100, "correct", claimed_by_line="main_flow")
    return logger


def test_no_phone_judgment_leaves_the_phone_columns_blank(tmp_path):
    """Default behavior before any version is trained (no judge runs at
    all): phone_flag keeps its False default and BOTH provenance columns
    stay blank — which is what lets a reader tell "nothing judged this"
    from "a model said no"."""
    logger = _run_one_crossing(tmp_path)
    logger.attach_clip(1, "/clips/vid_bike1.mp4")
    logger.reconcile_dirty_rows()

    rows = _read_events_csv(tmp_path / "events.csv")
    assert rows[0]["phone_flag"] == "False"
    assert rows[0]["phone_flag_prob"] == ""
    assert rows[0]["phone_flag_source"] == ""


def test_phone_prediction_reconciles_onto_an_already_written_row(tmp_path):
    """The normal ordering: the row is finalized and written first, then
    the crossing window elapses and the judgment lands, then reconcile
    puts all three columns on disk together."""
    logger = _phone_logger(tmp_path)
    logger.finalize_all_remaining()

    # Row is on disk and unflagged at this point — no judgment yet.
    assert _read_events_csv(tmp_path / "events.csv")[0]["phone_flag"] == "False"

    logger.apply_phone_prediction(1, True, 0.91, "model:phone_classifier_v1")
    logger.reconcile_dirty_rows()

    rows = _read_events_csv(tmp_path / "events.csv")
    assert rows[0]["phone_flag"] == "True"
    assert rows[0]["phone_flag_prob"] == "0.91"
    assert rows[0]["phone_flag_source"] == "model:phone_classifier_v1"
    assert logger.is_phone_flagged(1) is True


def test_phone_prediction_is_carried_over_when_it_beats_the_row(tmp_path):
    """The reverse ordering (video-end truncation can finalize the judge
    before this bike's own frame-selection window finalizes the row). The
    prediction must then be part of the row's FIRST write rather than
    needing a reconcile pass."""
    logger = _phone_logger(tmp_path)
    # Judgment arrives BEFORE finalize.
    logger.apply_phone_prediction(1, True, 0.88, "model:phone_classifier_v1")
    logger.finalize_all_remaining()

    rows = _read_events_csv(tmp_path / "events.csv")
    assert rows[0]["phone_flag"] == "True"
    assert rows[0]["phone_flag_prob"] == "0.88"
    assert rows[0]["phone_flag_source"] == "model:phone_classifier_v1"


def test_a_declined_phone_prediction_leaves_the_row_alone(tmp_path):
    """`flag is None` means the judge couldn't judge (no usable crops,
    unloadable model). The row must keep its default False with a BLANK
    source — writing False + a source would claim a model judged this
    crossing when none did."""
    logger = _phone_logger(tmp_path)
    logger.finalize_all_remaining()
    logger.apply_phone_prediction(1, None, "", "")
    logger.reconcile_dirty_rows()

    rows = _read_events_csv(tmp_path / "events.csv")
    assert rows[0]["phone_flag"] == "False"
    assert rows[0]["phone_flag_source"] == ""
    assert logger.is_phone_flagged(1) is False


def test_a_negative_phone_prediction_still_records_its_provenance(tmp_path):
    """A False from a real model is a real judgment, so it gets a source —
    the distinction this whole column exists for."""
    logger = _phone_logger(tmp_path)
    logger.finalize_all_remaining()
    logger.apply_phone_prediction(1, False, 0.04, "model:phone_classifier_v1")
    logger.reconcile_dirty_rows()

    rows = _read_events_csv(tmp_path / "events.csv")
    assert rows[0]["phone_flag"] == "False"
    assert rows[0]["phone_flag_prob"] == "0.04"
    assert rows[0]["phone_flag_source"] == "model:phone_classifier_v1"


def test_phone_prediction_never_touches_an_already_reviewed_row(tmp_path):
    """The reviewer's judgment is the ground truth used to retrain future
    versions (§2.4.1) — the judge must never overwrite it on a re-run of
    the same video."""
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _blank_row(
            event_id="vid_bike1", review_status="reviewed", reviewed_by="alice",
            phone_flag="False", phone_flag_source="", clip_path="/old/clip.mp4",
        ),
    ])
    logger = EventLogger(
        "vid", 10, 100, 100, {}, save_data=True, save_crops=False,
        save_thumbs=False, data_dir=str(tmp_path),
    )
    logger.event_id_by_bike_id[1] = "vid_bike1"
    logger.existing_event_ids.add("vid_bike1")
    logger.records[1] = {"event_id": "vid_bike1", "phone_flag": False}
    logger.apply_phone_prediction(1, True, 0.99, "model:phone_classifier_v1")
    logger.reconcile_dirty_rows()

    rows = _read_events_csv(csv_path)
    assert rows[0]["phone_flag"] == "False"
    assert rows[0]["phone_flag_source"] == ""
    assert rows[0]["reviewed_by"] == "alice"
    assert rows[0]["thumb_path"] == ""


# --- *_pred columns + schema self-heal (docs/SPEC.md §5.3) --------------
#
# bike_type/phone_flag hold the CURRENT BEST value, which the review tool
# overwrites with the reviewer's correction. The *_pred columns preserve the
# algorithm's original guess, without which §5.3's reviewed-slice
# cross-check cannot be computed at all.

def test_bike_type_pred_matches_the_prefill_at_write_time(tmp_path):
    fake = _FakeClassifier(label="scooter", source="model:bike_type_classifier_v1")
    _run_one_crossing(tmp_path, bike_type_classifier=fake)

    row = _read_events_csv(tmp_path / "events.csv")[0]
    assert row["bike_type"] == "scooter"
    assert row["bike_type_pred"] == "scooter"


def test_bike_type_pred_survives_a_reviewer_correction(tmp_path):
    """The whole point: after a human corrects the row, bike_type is the
    human's answer and bike_type_pred is still the model's. That pair is
    what §5.3 compares."""
    fake = _FakeClassifier(label="scooter", source="model:bike_type_classifier_v1")
    _run_one_crossing(tmp_path, bike_type_classifier=fake)

    csv_path = tmp_path / "events.csv"
    rows = _read_events_csv(csv_path)
    # Simulate exactly what the review tool's api_save does: overwrite the
    # editable field, stamp review bookkeeping, rewrite the file.
    rows[0]["bike_type"] = "other_ebike"
    rows[0]["review_status"] = "reviewed"
    _write_events_csv(csv_path, rows)

    row = _read_events_csv(csv_path)[0]
    assert row["bike_type"] == "other_ebike"
    assert row["bike_type_pred"] == "scooter"


def test_bike_type_pred_is_blank_when_no_classifier_ran(tmp_path):
    _run_one_crossing(tmp_path, bike_type_classifier=None)
    assert _read_events_csv(tmp_path / "events.csv")[0]["bike_type_pred"] == ""


def test_phone_flag_pred_is_written_through_reconciliation(tmp_path):
    logger = _phone_logger(tmp_path)
    logger.finalize_all_remaining()
    logger.apply_phone_prediction(1, True, 0.91, "model:phone_classifier_v1")
    logger.reconcile_dirty_rows()

    row = _read_events_csv(tmp_path / "events.csv")[0]
    assert row["phone_flag"] == "True"
    assert row["phone_flag_pred"] == "True"


def test_phone_flag_pred_stays_blank_for_a_declined_judgment(tmp_path):
    """Blank, not False — an absent prediction must never read as a
    confident negative in the §5.3 cross-check."""
    logger = _phone_logger(tmp_path)
    logger.finalize_all_remaining()
    logger.apply_phone_prediction(1, None, "", "")
    logger.reconcile_dirty_rows()

    row = _read_events_csv(tmp_path / "events.csv")[0]
    assert row["phone_flag"] == "False"
    assert row["phone_flag_pred"] == ""


def test_eventlogger_upgrades_an_events_csv_written_under_an_old_schema(tmp_path):
    """The failure this prevents: appending under a stale header misaligns
    every field after the first added column, silently, for the whole run.
    Constructing an EventLogger is what heals it."""
    import csv as _csv
    csv_path = tmp_path / "events.csv"
    old_cols = [c for c in config.CSV_FIELDNAMES
                if c not in ("phone_flag_pred", "bike_type_pred")]
    with open(csv_path, "w", newline="") as f:
        writer = _csv.DictWriter(f, fieldnames=old_cols)
        writer.writeheader()
        writer.writerow({c: "" for c in old_cols} | {
            "event_id": "vid_bike7", "bike_type": "scooter", "review_status": "reviewed",
        })

    EventLogger("vid", 10, 100, 100, {}, save_data=True, save_crops=False,
                save_thumbs=False, data_dir=str(tmp_path))

    with open(csv_path, newline="") as f:
        reader = _csv.DictReader(f)
        assert list(reader.fieldnames) == config.CSV_FIELDNAMES
        rows = list(reader)
    # Pre-existing data preserved, under its own headers.
    assert len(rows) == 1
    assert rows[0]["event_id"] == "vid_bike7"
    assert rows[0]["bike_type"] == "scooter"
    assert rows[0]["bike_type_pred"] == ""


def test_appending_after_an_upgrade_stays_aligned(tmp_path):
    """The actual regression: write a row under the old schema, upgrade, then
    append a new one — both must read back with correct field values."""
    import csv as _csv
    csv_path = tmp_path / "events.csv"
    old_cols = [c for c in config.CSV_FIELDNAMES
                if c not in ("phone_flag_pred", "bike_type_pred")]
    with open(csv_path, "w", newline="") as f:
        writer = _csv.DictWriter(f, fieldnames=old_cols)
        writer.writeheader()
        writer.writerow({c: "" for c in old_cols} | {
            "event_id": "vid_bike7", "direction": "wrong", "bike_type": "scooter",
            "created_at": "2026-07-01T00:00:00",
        })

    fake = _FakeClassifier(label="other_ebike", source="model:bike_type_classifier_v1")
    bike_box_history = {1: [(100, (10, 10, 50, 50))]}
    logger = EventLogger(
        "vid", 10, 100, 100, bike_box_history, save_data=True, save_crops=False,
        save_thumbs=False, data_dir=str(tmp_path), bike_type_classifier=fake,
    )
    logger.add_frame(100, np.zeros((100, 100, 3), dtype=np.uint8))
    logger.maybe_queue_crossing(1, 100, "correct", claimed_by_line="main_flow")
    logger.finalize_all_remaining()

    rows = {r["event_id"]: r for r in _read_events_csv(csv_path)}
    assert rows["vid_bike7"]["direction"] == "wrong"
    assert rows["vid_bike7"]["bike_type"] == "scooter"
    assert rows["vid_bike7"]["created_at"] == "2026-07-01T00:00:00"
    assert rows["vid_bike1"]["bike_type"] == "other_ebike"
    assert rows["vid_bike1"]["bike_type_pred"] == "other_ebike"
    assert rows["vid_bike1"]["direction"] == "correct"


# --- Review-state queries (docs/SPEC.md §2.7.3) -------------------------
#
# One definition of "needs review", shared by the review tool (its own queue)
# and the batch launcher (its "N crossings to review" button, which has to work
# while the review tool is DOWN).

def test_is_pending_matches_only_the_pending_status(tmp_path):
    assert is_pending({"review_status": "pending"}) is True
    assert is_pending({"review_status": "reviewed"}) is False


def test_is_pending_treats_an_unrecognized_status_as_not_pending():
    """Deliberately an equality check, not `!= "reviewed"`: a blank or
    hand-edited status is neither, and calling it pending would inflate the
    queue with rows the review tool's own (equality) filter won't serve."""
    assert is_pending({"review_status": ""}) is False
    assert is_pending({"review_status": "half-done"}) is False
    assert is_pending({}) is False


def test_count_pending_reviews_counts_only_pending_rows(tmp_path):
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _blank_row(event_id="v_b1", review_status="pending"),
        _blank_row(event_id="v_b2", review_status="reviewed"),
        _blank_row(event_id="v_b3", review_status="pending"),
    ])
    assert count_pending_reviews(csv_path) == 2


def test_count_pending_reviews_is_zero_when_all_reviewed(tmp_path):
    csv_path = tmp_path / "events.csv"
    _write_events_csv(csv_path, [
        _blank_row(event_id="v_b1", review_status="reviewed"),
    ])
    assert count_pending_reviews(csv_path) == 0


def test_count_pending_reviews_is_none_when_there_is_no_csv(tmp_path):
    """None, not 0 — "nothing has been processed yet" and "everything is
    reviewed" are different states, and the UI says different things for each
    ("Review crossings" vs "All crossings reviewed"). Collapsing them to 0
    would claim the work was finished before any of it was done."""
    assert count_pending_reviews(tmp_path / "nope.csv") is None
