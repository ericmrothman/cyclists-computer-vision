"""Tests for vision/clips.py's evidence-clip encoding.

The bug this guards against was entirely silent: a previous version of
ClipManager wrote clips with OpenCV's "mp4v" FourCC, which encodes fine
and passes a naive "does the file exist / is it non-empty" check, but
can't be decoded by a browser's <video> element — the review tool showed
a blank/black player for every single clip until this was caught by
manually inspecting one in a browser. Nothing in the pipeline itself
would have caught that on its own. These tests assert the actual
property that matters (ffprobe reports an h264 stream, with even
width/height) rather than just "a file got written."

Updated 2026-07-25 for the one-clip-per-crossing redesign (docs/SPEC.md
§2.7): ClipManager is now keyed by bike_id ALONE (no more flag_type) —
see clips.py's module docstring for the full rationale.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision.clips import ClipManager  # noqa: E402
from vision.rider_crops import RiderFrameBuffer  # noqa: E402


def _buffer(width, height, fps):
    """A RiderFrameBuffer sized the way run_vision.py sizes it for the
    clip window — ClipManager no longer owns the buffer (see
    rider_crops.py), so every test constructs and feeds one explicitly."""
    from vision import config
    window = int(round((config.CLIP_SECONDS_BEFORE + config.CLIP_SECONDS_AFTER) * fps))
    return RiderFrameBuffer(width, height, window_frames=window)


def test_raises_if_ffmpeg_missing_and_save_clips_enabled(tmp_path, monkeypatch):
    """ClipManager must fail LOUDLY and IMMEDIATELY (at construction, not
    hours into a batch run on the first clip) if ffmpeg isn't available —
    there's no fallback encoder that can still produce a playable file
    without it (see clips.py's module docstring)."""
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError):
        ClipManager(
            "test_video", 10, 200, 150, {}, _buffer(200, 150, 10),
            data_dir=str(tmp_path), save_clips=True,
        )


def test_save_clips_false_never_requires_ffmpeg(tmp_path, monkeypatch):
    """--no-save-clips must keep working in an environment with no
    ffmpeg at all (e.g. a minimal CI box only ever running the detection
    pipeline itself)."""
    monkeypatch.setattr(shutil, "which", lambda name: None)
    manager = ClipManager(
        "test_video", 10, 200, 150, {}, _buffer(200, 150, 10),
        data_dir=str(tmp_path), save_clips=False,
    )
    assert manager.clips_dir is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_finalize_writes_playable_even_dimensioned_h264_clip(tmp_path):
    """End-to-end: feed a short synthetic capture window where the
    rider's box genuinely grows frame-to-frame (exercising the
    median-canonical-size logic, not just a single fixed crop), finalize
    the clip, and assert the actual property a reviewer's browser cares
    about — h264, even width/height — via ffprobe, not just "a file
    exists"."""
    fps = 10
    width, height = 200, 150
    bike_id = 1

    bike_box_history = {
        # Box grows from 40x40 to 60x60 across the window — the rider
        # moving closer to the camera — so no single frame's crop size
        # is "the" right size for the whole clip.
        bike_id: [(f, (10, 10, 10 + 40 + f, 10 + 40 + f)) for f in range(0, 21)]
    }

    buffer = _buffer(width, height, fps)
    manager = ClipManager(
        "test_video", fps, width, height, bike_box_history, buffer,
        data_dir=str(tmp_path), save_clips=True,
    )

    for f in range(0, 21):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        buffer.add_frame(f, frame)

    manager.queue_clip(bike_id, trigger_frame=10)

    # Window (CLIP_SECONDS_BEFORE/AFTER * fps on each side of frame 10)
    # has long since elapsed by frame 10000 regardless of config values.
    manager.finalize_ready_clips(frame_count=10000)
    ready = manager.pop_ready_clips()

    assert len(ready) == 1
    clip = ready[0]
    assert clip["bike_id"] == bike_id
    assert clip["clip_path"], "expected a non-empty clip_path — encoding failed"
    assert Path(clip["clip_path"]).exists()

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height",
            "-of", "default=noprint_wrappers=1",
            clip["clip_path"],
        ],
        capture_output=True, text=True, check=True,
    )
    fields = dict(
        line.split("=", 1) for line in probe.stdout.strip().splitlines() if "=" in line
    )
    assert fields.get("codec_name") == "h264"
    assert int(fields["width"]) % 2 == 0
    assert int(fields["height"]) % 2 == 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_finalize_clip_is_not_a_barely_viewable_sliver_for_a_narrow_box(tmp_path):
    """Regression test for the "review tool clip is so stretched you
    can't tell what it's of" bug: a bike_id whose tracked box is a
    genuinely extreme shape (here: 20px wide x 300px tall, as if seen
    nearly edge-on) must still produce a clip reasonably close to
    CLIP_TARGET_ASPECT_RATIO (4:3), not a sliver locked to the raw box's
    own shape — see geometry.expand_box_to_aspect, wired in via
    clips.py's _gather_crops."""
    fps = 10
    width, height = 800, 600
    bike_id = 1

    # A narrow, tall box the whole window — well inside the frame so
    # there's plenty of room for expand_box_to_aspect to grow it.
    bike_box_history = {
        bike_id: [(f, (390, 150, 410, 450)) for f in range(0, 21)]
    }

    buffer = _buffer(width, height, fps)
    manager = ClipManager(
        "test_video", fps, width, height, bike_box_history, buffer,
        data_dir=str(tmp_path), save_clips=True,
    )

    for f in range(0, 21):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        buffer.add_frame(f, frame)

    manager.queue_clip(bike_id, trigger_frame=10)
    manager.finalize_ready_clips(frame_count=10000)
    ready = manager.pop_ready_clips()

    assert len(ready) == 1
    clip_path = ready[0]["clip_path"]
    assert clip_path, "expected a non-empty clip_path — encoding failed"

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "default=noprint_wrappers=1",
            clip_path,
        ],
        capture_output=True, text=True, check=True,
    )
    fields = dict(
        line.split("=", 1) for line in probe.stdout.strip().splitlines() if "=" in line
    )
    out_w, out_h = int(fields["width"]), int(fields["height"])
    ratio = out_w / out_h

    # The raw box's own ratio (20/300 ≈ 0.067) would be an unmistakable
    # sliver; assert the actual clip landed much closer to 4:3 (≈1.33).
    assert ratio > 1.0, (
        f"clip is {out_w}x{out_h} (ratio {ratio:.3f}) — still a narrow "
        "sliver, expand_box_to_aspect isn't taking effect"
    )


def test_queue_clip_is_a_noop_for_an_already_queued_bike_id(tmp_path, monkeypatch):

    """A bike_id can only ever be claimed by a tripline once — queue_clip
    must not re-queue (and eventually re-encode) the same bike_id a
    second time even if called again with a different trigger_frame."""
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ffmpeg")
    manager = ClipManager(
        "test_video", 10, 200, 150, {}, _buffer(200, 150, 10),
        data_dir=str(tmp_path), save_clips=True,
    )
    manager.queue_clip(1, trigger_frame=5)
    manager.queue_clip(1, trigger_frame=50)


    assert len(manager.pending) == 1
    assert manager.pending[1]["trigger_frame"] == 5
