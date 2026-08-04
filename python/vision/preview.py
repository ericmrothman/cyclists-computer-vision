"""Live batch-run preview — Phase 8 tooling (docs/SPEC.md §2.8.2).

The batch pipeline (`run_vision.py`) already builds a fully-annotated
frame every iteration for the segmented output video (boxes, tripline
overlays, HUD counters, etc. — see that file's main loop). This module
adds exactly one more cheap thing to do with it every few frames: write it
out as a small downscaled JPEG at a fixed path, so a totally separate
process (the run-launcher's live-preview panel, `tools/run_launcher/`) can
poll and display it while the run is still going, with zero effect on the
pipeline itself.

Deliberately dumb on purpose, per §2.8.2: no MJPEG/websocket streaming
server, no new dependency — just "overwrite one file periodically," read
back by a plain `<img>` tag that reloads itself every second or two.

Written atomically (temp file + `os.replace`, same pattern as
`checkpoint.py`) so a viewer polling this path can never read a
half-written/corrupt JPEG mid-write.
"""

import os

import cv2


def write_preview_frame(preview_path, frame, scale=1.0, jpeg_quality=80):
    """Downscale `frame` by `scale` and atomically overwrite `preview_path`
    with it as a JPEG. Creates `preview_path`'s parent directory if it
    doesn't exist yet (first call of a run). No-op (returns False) if the
    frame is empty or JPEG encoding fails — this is a best-effort nice-to-
    have, never allowed to interrupt/fail the actual batch run it's called
    from."""
    if frame is None or frame.size == 0:
        return False

    preview_path.parent.mkdir(parents=True, exist_ok=True)

    out_frame = frame
    if scale and scale != 1.0:
        h, w = frame.shape[:2]
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        out_frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", out_frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        return False

    tmp_path = preview_path.with_suffix(preview_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(buf.tobytes())
    os.replace(tmp_path, preview_path)
    return True
