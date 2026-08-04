"""Tests for vision/rider_crops.py — the shared crop geometry + buffer.

This module was extracted VERBATIM from ClipManager so that phone-use
judgment (vision/phone_judgment.py) could consume the exact same crops
the evidence clips are built from — a train/inference consistency
property, not tidiness (see rider_crops.py's module docstring). The
parity test here is the load-bearing one: it pins the geometry chain
(scale → pad → aspect-expand) to the same result the pre-refactor
ClipManager produced, so a "small cleanup" in either consumer can't
silently drift the crops the classifier sees away from the crops it was
trained on.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config  # noqa: E402
from vision.geometry import expand_box_to_aspect, pad_and_clip_box  # noqa: E402
from vision.rider_crops import (  # noqa: E402
    RiderFrameBuffer,
    box_for_frame,
    canonical_size,
    gather_crops,
    render_crops,
)


def _filled_buffer(width=200, height=150, frames=range(0, 21), window_frames=100):
    buffer = RiderFrameBuffer(width, height, window_frames=window_frames)
    for f in frames:
        buffer.add_frame(f, np.zeros((height, width, 3), dtype=np.uint8))
    return buffer


# --- RiderFrameBuffer ------------------------------------------------------

def test_buffer_downscales_by_clip_buffer_scale():
    buffer = _filled_buffer(width=200, height=150, frames=[0])
    frame = buffer.frames[0]
    assert (frame.shape[1], frame.shape[0]) == (buffer.buf_width, buffer.buf_height)
    assert buffer.buf_width == max(1, int(round(200 * config.CLIP_BUFFER_SCALE)))
    assert buffer.buf_height == max(1, int(round(150 * config.CLIP_BUFFER_SCALE)))


def test_buffer_evicts_frames_older_than_its_window():
    buffer = RiderFrameBuffer(100, 100, window_frames=5)
    for f in range(0, 20):
        buffer.add_frame(f, np.zeros((100, 100, 3), dtype=np.uint8))
    # Same (inclusive) eviction rule ClipManager used: keep
    # [count - window, count] — window+1 frames survive.
    assert min(buffer.frames) == 19 - 5  # frames 14..19 survive
    assert max(buffer.frames) == 19
    assert len(buffer.frames) == 6


def test_buffer_with_zero_window_is_inert():
    """window_frames=0 is the "no consumer active" mode (clips disabled
    AND no phone classifier) — add_frame must be a true no-op so such a
    run pays nothing for a buffer it doesn't use."""
    buffer = RiderFrameBuffer(100, 100, window_frames=0)
    buffer.add_frame(1, np.zeros((100, 100, 3), dtype=np.uint8))
    assert buffer.frames == {}


# --- box_for_frame ---------------------------------------------------------

def test_box_for_frame_prefers_the_nearest_entry():
    history = {7: [(10, (0, 0, 10, 10)), (20, (5, 5, 15, 15))]}
    assert box_for_frame(history, 7, 12) == (0, 0, 10, 10)
    assert box_for_frame(history, 7, 18) == (5, 5, 15, 15)


def test_box_for_frame_returns_none_for_unknown_bike():
    assert box_for_frame({}, 99, 5) is None


# --- gather_crops: the parity test -----------------------------------------

def test_gather_crops_matches_the_pre_refactor_geometry_chain():
    """Pins the exact chain the pre-refactor ClipManager._gather_crops
    ran per frame: full-res box → scale by buffer scale → pad_and_clip_box
    (CLIP_PAD_RATIO) → expand_box_to_aspect (CLIP_TARGET_ASPECT_RATIO).
    Any reordering, dropped step, or changed constant shows up here as a
    rect mismatch."""
    width, height = 400, 300
    bike_id = 3
    history = {bike_id: [(f, (100 + f, 80, 180 + f, 200)) for f in range(0, 11)]}
    buffer = _filled_buffer(width=width, height=height, frames=range(0, 11))

    crops = gather_crops(buffer, history, bike_id, 0, 10)

    assert [fidx for fidx, _ in crops] == list(range(0, 11))
    for fidx, rect in crops:
        bx1, by1, bx2, by2 = history[bike_id][fidx][1]
        scaled = (
            bx1 * buffer.scale, by1 * buffer.scale,
            bx2 * buffer.scale, by2 * buffer.scale,
        )
        expected = pad_and_clip_box(
            scaled, buffer.buf_width, buffer.buf_height,
            pad_ratio=config.CLIP_PAD_RATIO,
        )
        expected = expand_box_to_aspect(
            expected, config.CLIP_TARGET_ASPECT_RATIO,
            buffer.buf_width, buffer.buf_height,
        )
        assert rect == expected


def test_gather_crops_skips_frames_missing_from_the_buffer():
    bike_id = 1
    history = {bike_id: [(f, (10, 10, 60, 60)) for f in range(0, 21)]}
    # Only even frames buffered — odd ones must be skipped, not raise.
    buffer = _filled_buffer(frames=range(0, 21, 2))
    crops = gather_crops(buffer, history, bike_id, 0, 20)
    assert [fidx for fidx, _ in crops] == list(range(0, 21, 2))


def test_gather_crops_returns_empty_for_a_bike_with_no_history():
    buffer = _filled_buffer(frames=range(0, 5))
    assert gather_crops(buffer, {}, 42, 0, 4) == []


# --- canonical_size --------------------------------------------------------

def test_canonical_size_is_the_even_rounded_median():
    crops = [
        (0, (0, 0, 41, 31)),   # 41x31
        (1, (0, 0, 45, 35)),   # 45x35
        (2, (0, 0, 61, 51)),   # 61x51
    ]
    w, h = canonical_size(crops)
    # Median 45x35, rounded DOWN to even (yuv420p requirement).
    assert (w, h) == (44, 34)


# --- render_crops ----------------------------------------------------------

def test_render_crops_resizes_everything_to_one_shared_size_in_order():
    bike_id = 1
    # Box grows across the window so raw crop sizes genuinely differ.
    history = {bike_id: [(f, (10, 10, 10 + 40 + f, 10 + 40 + f)) for f in range(0, 11)]}
    buffer = _filled_buffer(width=200, height=150, frames=range(0, 11))

    crops = gather_crops(buffer, history, bike_id, 0, 10)
    assert crops, "expected usable crops for this synthetic window"
    out_size = canonical_size(crops)

    frames = render_crops(buffer, crops, out_size)
    assert len(frames) == len(crops)
    for frame in frames:
        assert (frame.shape[1], frame.shape[0]) == out_size
