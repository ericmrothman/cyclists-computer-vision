"""Tests for vision/triplines.py's TriplineSet, focused on the
2026-07-29 trap-style duplicate-claim guard (see that module's docstring
+ config.TRAP_DUPLICATE_IOU_THRESHOLD's comment for the full diagnosis):
an "unconditional_wrong_side" line claims a track_id the instant its box
sits on the trap side, with no crossing required, which made it uniquely
vulnerable to ordinary tracker ID churn (the SAME physical bike getting
reassigned a new track_id while still lingering in the trap zone) double-
or triple-counting one real rider as several. These tests build a small
synthetic profile (one vertical "trap" line) rather than loading the real
default.json profile, so the exact geometry driving each assertion is
visible right here rather than depended on production tripwire placement.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config  # noqa: E402
from vision.triplines import TriplineSet  # noqa: E402

WIDTH, HEIGHT = 1000, 1000

# A single vertical trap line straight down the middle of the frame;
# anything with its box-center to the RIGHT of x=500 is "on the trap
# side" (trap_side ratio [0.9, 0.5] resolves to (900, 500), right of the
# line).
PROFILE = {
    "lines": [
        {
            "name": "trap",
            "rule": "unconditional_wrong_side",
            "start_ratio": [0.5, 0.0],
            "end_ratio": [0.5, 1.0],
            "trap_side": [0.9, 0.5],
        },
    ]
}

BOX_A = (800, 400, 900, 600)  # on trap side
# Heavily overlapping with BOX_A (IoU ~0.86) — simulates the SAME
# physical bike re-observed a few pixels later under a new track_id.
BOX_A_REID = (805, 405, 905, 605)
# Far away from BOX_A but still on the trap side — a genuinely distinct
# rider, should never be suppressed regardless of timing.
BOX_B = (600, 700, 700, 900)


def _make_set():
    return TriplineSet(PROFILE, WIDTH, HEIGHT)


def test_first_trap_claim_is_recorded_normally():
    ts = _make_set()
    newly_claimed = ts.evaluate([(BOX_A, 101)], frame_count=0)
    assert newly_claimed == [(101, "wrong", "trap")]
    assert ts.claimed_ids == {101}
    assert ts.direction_by_id[101] == "wrong"
    assert ts.claimed_by_line[101] == "trap"


def test_reid_of_same_bike_shortly_after_is_suppressed_not_double_counted():
    ts = _make_set()
    ts.evaluate([(BOX_A, 101)], frame_count=0)

    # A few frames later the tracker drops 101 and reassigns 202 to the
    # SAME physical bike, still sitting almost exactly where 101 was.
    newly_claimed = ts.evaluate([(BOX_A_REID, 202)], frame_count=5)

    assert newly_claimed == []  # no second claim logged
    assert 202 not in ts.claimed_ids
    assert ts.claimed_ids == {101}  # still just the one real rider


def test_genuinely_distinct_bike_in_trap_zone_is_still_counted():
    ts = _make_set()
    ts.evaluate([(BOX_A, 101)], frame_count=0)

    # A second, unrelated rider elsewhere in the trap zone within the
    # same short window must NOT be swallowed by the guard.
    newly_claimed = ts.evaluate([(BOX_B, 303)], frame_count=5)

    assert newly_claimed == [(303, "wrong", "trap")]
    assert ts.claimed_ids == {101, 303}


def test_suppression_only_logged_once_per_bike_id(capsys):
    ts = _make_set()
    ts.evaluate([(BOX_A, 101)], frame_count=0)

    # Same not-yet-claimed track_id keeps re-firing the trap rule every
    # frame it lingers on the trap side — the guard must suppress it
    # every time (never claim it) but only print once.
    ts.evaluate([(BOX_A_REID, 202)], frame_count=1)
    ts.evaluate([(BOX_A_REID, 202)], frame_count=2)
    ts.evaluate([(BOX_A_REID, 202)], frame_count=3)

    out = capsys.readouterr().out
    assert out.count("suppressing duplicate trap claim") == 1
    assert 202 not in ts.claimed_ids


def test_duplicate_guard_window_expires_after_bike_coast_max_frames():
    ts = _make_set()
    ts.evaluate([(BOX_A, 101)], frame_count=0)

    # Well outside the BIKE_COAST_MAX_FRAMES window: the original claim's
    # box should have been pruned from recent-trap-claims history, so an
    # overlapping box is no longer treated as a duplicate.
    far_frame = config.BIKE_COAST_MAX_FRAMES + 10
    newly_claimed = ts.evaluate([(BOX_A_REID, 404)], frame_count=far_frame)

    assert newly_claimed == [(404, "wrong", "trap")]
    assert 404 in ts.claimed_ids


def test_low_overlap_boxes_are_never_treated_as_duplicates():
    ts = _make_set()
    ts.evaluate([(BOX_A, 101)], frame_count=0)

    # BOX_B barely/never overlaps BOX_A — even one frame later, it must
    # be claimed as its own distinct rider (already covered above, this
    # variant pins the IoU-based math independent of timing).
    from vision.geometry import compute_iou

    assert compute_iou(BOX_A, BOX_B) < config.TRAP_DUPLICATE_IOU_THRESHOLD

    newly_claimed = ts.evaluate([(BOX_B, 303)], frame_count=1)
    assert newly_claimed == [(303, "wrong", "trap")]
