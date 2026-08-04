"""Crash-resilience checkpoint file read/write/clear.

A checkpoint records the last frame successfully processed for a given
video so a crashed run can be resumed close to where it left off instead
of restarting from frame 0. Its mere presence on disk is the signal that a
previous run of that video crashed partway through (see clear_checkpoint).

Ported verbatim from the pre-rebuild codebase — spec.md says explicitly
to keep this as-is, just wired into the new modules.
"""

import json
import os
from datetime import datetime


def read_checkpoint(checkpoint_path):
    """Read a previously-written checkpoint file, if any. Returns the
    parsed dict, or None if it doesn't exist / can't be read."""
    if checkpoint_path is None or not checkpoint_path.exists():
        return None
    try:
        with open(checkpoint_path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def write_checkpoint(checkpoint_path, video_stem, frame_count, total_frames, fps):
    """Overwrite the checkpoint file with the last successfully processed
    frame number, so a crashed run can be resumed close to where it left
    off instead of restarting from frame 0. Written atomically (write to a
    temp file, then os.replace) so a crash mid-write can't corrupt it."""
    if checkpoint_path is None:
        return
    data = {
        "video_source": video_stem,
        "last_frame": frame_count,
        "total_frames": total_frames,
        "last_time_sec": round(frame_count / fps, 2) if fps else None,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, checkpoint_path)


def clear_checkpoint(checkpoint_path):
    """Remove the checkpoint file once a run finishes successfully — its
    continued presence is exactly the signal that a previous run crashed
    partway through, so it should only exist while that's true."""
    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint_path.unlink()
