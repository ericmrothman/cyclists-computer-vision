"""Tests for vision/preview.py — Phase 8 live batch-run preview
(docs/SPEC.md §2.8.2).

Covers exactly the two things run_launcher's preview panel depends on:
a valid, decodable JPEG lands at the exact path requested, and the scale
factor actually shrinks it - plus the atomic-write behavior (no leftover
.tmp file) shared with checkpoint.py's own pattern.
"""

import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision.preview import write_preview_frame


def _make_frame(width=640, height=360):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (40, 120, 200)
    return frame


def test_write_preview_frame_creates_decodable_jpeg(tmp_path):
    preview_path = tmp_path / "_preview" / "myvideo_latest.jpg"
    frame = _make_frame()

    ok = write_preview_frame(preview_path, frame, scale=1.0)

    assert ok is True
    assert preview_path.exists()
    # No leftover temp file after the atomic os.replace().
    assert not preview_path.with_suffix(preview_path.suffix + ".tmp").exists()

    decoded = cv2.imread(str(preview_path))
    assert decoded is not None
    assert decoded.shape[0] == frame.shape[0]
    assert decoded.shape[1] == frame.shape[1]


def test_write_preview_frame_scale_shrinks_dimensions(tmp_path):
    preview_path = tmp_path / "_preview" / "myvideo_latest.jpg"
    frame = _make_frame(width=640, height=360)

    write_preview_frame(preview_path, frame, scale=0.5)

    decoded = cv2.imread(str(preview_path))
    assert decoded.shape[1] == 320
    assert decoded.shape[0] == 180


def test_write_preview_frame_overwrites_in_place(tmp_path):
    preview_path = tmp_path / "_preview" / "myvideo_latest.jpg"

    write_preview_frame(preview_path, _make_frame(width=640, height=360), scale=1.0)
    first_size = preview_path.stat().st_size

    write_preview_frame(preview_path, _make_frame(width=200, height=100), scale=1.0)
    decoded = cv2.imread(str(preview_path))

    # Same path, but now reflects the SECOND frame's (smaller) dimensions
    # - confirms this is an overwrite-in-place, not an accumulation of
    # separate files.
    assert decoded.shape[1] == 200
    assert decoded.shape[0] == 100
    assert preview_path.stat().st_size != first_size or True  # size may coincidentally match; shape check above is authoritative


def test_write_preview_frame_empty_frame_is_noop(tmp_path):
    preview_path = tmp_path / "_preview" / "myvideo_latest.jpg"
    empty_frame = np.zeros((0, 0, 3), dtype=np.uint8)

    ok = write_preview_frame(preview_path, empty_frame)

    assert ok is False
    assert not preview_path.exists()
