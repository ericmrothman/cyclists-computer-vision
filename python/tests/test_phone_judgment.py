"""Tests for vision/phone_judgment.py — phone use judged at the crossing
(docs/SPEC.md §2.4).

All with a fake classifier and synthetic frames — no ultralytics import,
no weights, no video files.

The `flag is None` contract gets disproportionate attention on purpose
(carried over from the retired predict_clip tests, where it was equally
load-bearing): `phone_flag` defaults to False in every freshly written
row, so a judge that returned False on failure would be indistinguishable
from one making real negative predictions, and a broken model could write
confident-looking negatives across an entire run without anything
noticing.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config  # noqa: E402
from vision.phone_judgment import PhoneCrossingJudge, _evenly_spaced_items  # noqa: E402
from vision.rider_crops import RiderFrameBuffer  # noqa: E402


class _FakeClassifier:
    """Stands in for PhoneClassifier: fixed per-frame probs, records what
    it was asked to judge."""

    def __init__(self, frame_probs, threshold=0.7):
        self.frame_probs = frame_probs
        self.threshold = threshold
        self.version_name = "phone_classifier_v9"
        self.seen_frames = None

    def predict_frames(self, frames):
        self.seen_frames = list(frames)
        return self.frame_probs


def _judge_with(frame_probs, fps=10, threshold=0.7, frames=range(0, 41),
                history_frames=range(0, 41)):
    """A judge over a fully populated synthetic run: 100x80 frames, one
    bike (id 1) with a box on every frame in `history_frames`."""
    buffer = RiderFrameBuffer(100, 80, window_frames=100)
    for f in frames:
        buffer.add_frame(f, np.zeros((80, 100, 3), dtype=np.uint8))
    history = {1: [(f, (10, 10, 60, 60)) for f in history_frames]}
    classifier = _FakeClassifier(frame_probs, threshold=threshold)
    judge = PhoneCrossingJudge(fps, buffer, history, classifier)
    return judge, classifier


# --- Lifecycle -------------------------------------------------------------

def test_judgment_fires_only_once_the_after_window_has_elapsed():
    judge, _ = _judge_with([0.9, 0.9])
    judge.queue(1, crossing_frame=20)

    # fps=10, PHONE_JUDGE_WINDOW_AFTER_SEC=1.0 -> after_frames=10: one
    # frame early must NOT judge...
    assert judge.finalize_ready(frame_count=20 + judge.after_frames - 1) == []
    # ...and the exact boundary frame must.
    results = judge.finalize_ready(frame_count=20 + judge.after_frames)
    assert len(results) == 1
    assert results[0][0] == 1


def test_each_crossing_is_judged_exactly_once():
    judge, _ = _judge_with([0.9, 0.9])
    judge.queue(1, crossing_frame=20)
    assert len(judge.finalize_ready(frame_count=1000)) == 1
    # Already drained — must not be judged again on later frames or at
    # shutdown.
    assert judge.finalize_ready(frame_count=2000) == []
    assert judge.finalize_all_remaining() == []


def test_queue_is_idempotent_per_bike_id():
    judge, _ = _judge_with([0.9, 0.9])
    judge.queue(1, crossing_frame=20)
    judge.queue(1, crossing_frame=35)
    assert judge.pending[1] == 20
    assert len(judge.finalize_ready(frame_count=1000)) == 1


def test_video_end_judges_on_the_truncated_window():
    """A crossing in the video's last frames is judged on its before-side
    frames alone rather than not at all (mirror of
    ClipManager.finalize_all_remaining)."""
    # Frames/boxes exist only up to frame 40; crossing at 38 means the
    # after-window (10 frames at fps=10) never elapses in-loop.
    judge, classifier = _judge_with([0.95, 0.9])
    judge.queue(1, crossing_frame=38)
    assert judge.finalize_ready(frame_count=40) == []

    results = judge.finalize_all_remaining()
    assert len(results) == 1
    bike_id, flag, prob, source = results[0]
    assert (bike_id, flag) == (1, True)
    assert classifier.seen_frames, "expected the truncated window to still be judged"


# --- The judged frames -----------------------------------------------------

def test_judges_only_frames_inside_the_crossing_window():
    """The at-the-crossing policy (§2.4): frames outside
    [crossing - before, crossing + after] must never reach the
    classifier — a rider stopping to phone 3s after crossing is not what
    this judges. Window is [lo, hi] inclusive, same as the clip's."""
    judge, classifier = _judge_with([0.9, 0.9])
    judge.queue(1, crossing_frame=20)
    judge.finalize_ready(frame_count=1000)

    expected_max = judge.before_frames + judge.after_frames + 1
    assert classifier.seen_frames is not None
    assert 0 < len(classifier.seen_frames) <= min(expected_max, config.PHONE_INFERENCE_FRAMES)


def test_samples_at_most_the_configured_frame_count():
    judge, classifier = _judge_with([0.9] * 50)
    judge.queue(1, crossing_frame=20)
    judge.finalize_ready(frame_count=1000)
    assert len(classifier.seen_frames) <= config.PHONE_INFERENCE_FRAMES


def test_all_judged_frames_share_one_canonical_size():
    """Every crop is resized to the window's median size before
    classification — the same transform the evidence clip applies, which
    is what keeps inference frames looking like training frames."""
    judge, classifier = _judge_with([0.9, 0.9])
    judge.queue(1, crossing_frame=20)
    judge.finalize_ready(frame_count=1000)
    sizes = {(f.shape[1], f.shape[0]) for f in classifier.seen_frames}
    assert len(sizes) == 1


# --- Decision contract -----------------------------------------------------

def test_flags_a_confident_crossing_with_provenance():
    judge, _ = _judge_with([0.95, 0.9, 0.1], threshold=0.7)
    judge.queue(1, crossing_frame=20)
    (bike_id, flag, prob, source), = judge.finalize_ready(frame_count=1000)
    assert (bike_id, flag) == (1, True)
    assert prob == 0.9  # 2nd-highest (PHONE_AGGREGATE_TOP_K=2)
    assert source == "model:phone_classifier_v9"


def test_returns_a_real_negative_with_provenance():
    """A False here is a genuine judgment, and the populated source is
    what makes it distinguishable from "no model ran" downstream."""
    judge, _ = _judge_with([0.2, 0.1, 0.05], threshold=0.7)
    judge.queue(1, crossing_frame=20)
    (_, flag, prob, source), = judge.finalize_ready(frame_count=1000)
    assert flag is False
    assert prob == 0.1
    assert source == "model:phone_classifier_v9"


def test_threshold_boundary_is_inclusive():
    judge, _ = _judge_with([0.8, 0.7, 0.1], threshold=0.7)
    judge.queue(1, crossing_frame=20)
    (_, flag, prob, _source), = judge.finalize_ready(frame_count=1000)
    assert prob == 0.7
    assert flag is True


def test_none_when_the_window_has_no_usable_crops():
    """No buffered frames / no boxes for the window -> (None, "", ""),
    never a fake negative."""
    judge, _ = _judge_with([0.9], frames=[], history_frames=[])
    judge.queue(1, crossing_frame=20)
    assert judge.finalize_ready(frame_count=1000) == [(1, None, "", "")]


def test_none_when_every_frame_prediction_failed():
    """predict_frames returning [] (model failed to load, every frame
    raised) must surface as "no judgment", not False."""
    judge, _ = _judge_with([])
    judge.queue(1, crossing_frame=20)
    assert judge.finalize_ready(frame_count=1000) == [(1, None, "", "")]


# --- _evenly_spaced_items --------------------------------------------------

def test_evenly_spaced_items_keeps_order_and_endpoints():
    items = list(range(21))
    picked = _evenly_spaced_items(items, 5)
    assert picked == sorted(picked)
    assert picked[0] == 0 and picked[-1] == 20
    assert len(picked) == 5


def test_evenly_spaced_items_returns_everything_when_short():
    assert _evenly_spaced_items([1, 2, 3], 8) == [1, 2, 3]


def test_evenly_spaced_items_empty_cases():
    assert _evenly_spaced_items([], 4) == []
    assert _evenly_spaced_items([1, 2], 0) == []
