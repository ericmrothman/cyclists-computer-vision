"""Shared rider-crop geometry + rolling downscaled frame buffer.

Extracted verbatim from `ClipManager` (vision/clips.py) when phone-use
judgment moved from the encoded evidence clip to the live frame buffer
(docs/SPEC.md §2.4) — because at that point TWO consumers needed the
exact same "crop this window of frames around a moving rider" behavior:

- `ClipManager` (§2.7.1), cropping a capture window into an mp4 a human
  reviews;
- `PhoneCrossingJudge` (vision/phone_judgment.py, §2.4), cropping the
  crossing window into frames the phone classifier judges.

The reason this is ONE implementation rather than two similar ones is a
correctness property, not tidiness: the phone classifier is trained on
frames extracted from evidence clips, so inference-time crops must go
through the *identical* geometry (downscale → pad → aspect-expand →
canonical-size resize) that produced its training images. Two copies of
that chain would drift, and a drifted crop is a silent train/inference
distribution mismatch — the model quietly judges pictures that look
subtly unlike anything it trained on. Sharing the implementation makes
that entire failure mode unrepresentable.

`RiderFrameBuffer` owns the rolling, DOWNSCALED frame dict that used to
live inside `ClipManager` directly. Ownership moved out because clip
saving is optional (`--no-save-clips`) but phone judgment must still
work without it — the buffer's lifetime now follows "any consumer needs
frames," not "clips are being saved." Downscaling rationale is unchanged
from clips.py: buffering seconds of raw 4K frames costs multiple GB,
while a rider-sized crop from a half-resolution frame loses only
background detail. Box-history coordinates stay in FULL-res pixels
(same as everywhere else in the pipeline) and are scaled down to match
at crop time.
"""

import statistics

import cv2

from . import config
from .geometry import expand_box_to_aspect, pad_and_clip_box


class RiderFrameBuffer:
    """Rolling `frame_idx -> downscaled BGR frame` buffer, evicted down to
    exactly the last `window_frames` frames any still-pending consumer
    could need. Construct once per run (see run_vision.py) with
    `window_frames` sized to the LONGEST window across active consumers —
    or 0 when no consumer is active at all, which makes `add_frame` a
    no-op so a run with clips disabled and no phone classifier pays
    nothing for the buffer it doesn't use."""

    def __init__(self, width, height, scale=None, window_frames=0):
        self.scale = config.CLIP_BUFFER_SCALE if scale is None else scale
        self.buf_width = max(1, int(round(width * self.scale)))
        self.buf_height = max(1, int(round(height * self.scale)))
        self.window_frames = window_frames
        # frame_idx -> downscaled BGR frame. Same rolling-buffer pattern
        # as events.EventLogger.frame_buffer, just a longer window and
        # downscaled frames.
        self.frames = {}

    def add_frame(self, frame_count, frame):
        if self.window_frames <= 0:
            return
        small = cv2.resize(frame, (self.buf_width, self.buf_height))
        self.frames[frame_count] = small
        min_needed_frame = frame_count - self.window_frames
        for old_idx in list(self.frames.keys()):
            if old_idx < min_needed_frame:
                del self.frames[old_idx]


def box_for_frame(bike_box_history, bike_id, frame_idx):
    """Nearest known box (by frame distance) for this bike_id, in FULL-res
    pixel coordinates. Falls back to the closest-in-time entry rather than
    requiring an exact match, since a capture window can include frames
    where this bike_id had no tracked box that exact frame (a coasting
    gap, or the window extending past the bike's last-ever-seen frame)."""
    history = bike_box_history.get(bike_id)
    if not history:
        return None
    best_box, best_dist = None, None
    for fidx, box in history:
        dist = abs(fidx - frame_idx)
        if best_dist is None or dist < best_dist:
            best_dist, best_box = dist, box
    return best_box


def gather_crops(frame_buffer, bike_box_history, bike_id, lo, hi):
    """First pass over a capture window: for every buffered frame in
    [lo, hi] that also has a known box for bike_id, compute its
    padded/clamped crop rectangle (in the SAME downscaled
    buffer-coordinate space as `frame_buffer.frames`). Returns the ordered
    list of (frame_idx, (cx1, cy1, cx2, cy2)) pairs actually usable —
    split out from rendering/encoding so `canonical_size` below can look
    at every candidate crop's real dimensions before committing to an
    output size (see clips.py's module docstring)."""
    crops = []
    scale = frame_buffer.scale
    for fidx in range(lo, hi + 1):
        if fidx not in frame_buffer.frames:
            continue
        box = box_for_frame(bike_box_history, bike_id, fidx)
        if box is None:
            continue

        bx1, by1, bx2, by2 = box
        # Box history is in FULL-res pixel coords — scale down to match
        # the downscaled buffer before padding/clipping.
        scaled_box = (bx1 * scale, by1 * scale, bx2 * scale, by2 * scale)
        cx1, cy1, cx2, cy2 = pad_and_clip_box(
            scaled_box, frame_buffer.buf_width, frame_buffer.buf_height,
            pad_ratio=config.CLIP_PAD_RATIO,
        )
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        # A tracked box can genuinely be an extreme shape for a frame or
        # two (near edge-on, a partial detection) — grow the crop toward a
        # sane aspect ratio here, BEFORE canonical_size ever sees it, so
        # the whole window doesn't end up locked to a barely-viewable
        # sliver (see expand_box_to_aspect's docstring).
        cx1, cy1, cx2, cy2 = expand_box_to_aspect(
            (cx1, cy1, cx2, cy2), config.CLIP_TARGET_ASPECT_RATIO,
            frame_buffer.buf_width, frame_buffer.buf_height,
        )
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        crops.append((fidx, (cx1, cy1, cx2, cy2)))

    return crops


def canonical_size(crops):
    """Pick one fixed (width, height) for a whole window's output frames —
    the MEDIAN crop width/height actually seen across the capture window
    (see clips.py's module docstring for why median, not "the first
    frame"). Rounded down to even numbers on each axis: the yuv420p pixel
    format ffmpeg encodes clips to requires both dimensions to be even,
    and the phone judge reuses the same size so its frames match what the
    clip (and therefore the training data) would have looked like."""
    widths = [cx2 - cx1 for _, (cx1, _, cx2, _) in crops]
    heights = [cy2 - cy1 for _, (_, cy1, _, cy2) in crops]
    w = int(round(statistics.median(widths)))
    h = int(round(statistics.median(heights)))
    w = max(2, w - (w % 2))
    h = max(2, h - (h % 2))
    return w, h


def render_crops(frame_buffer, crops, out_size):
    """Crop + resize each (frame_idx, rect) pair to one shared canonical
    size, in order — the exact per-frame transform `ClipManager` pipes
    into ffmpeg, exposed for consumers (the phone judge) that want the
    frames themselves rather than an encoded file. Returns a list of BGR
    numpy arrays."""
    out_w, out_h = out_size
    frames = []
    for fidx, (cx1, cy1, cx2, cy2) in crops:
        crop = frame_buffer.frames[fidx][cy1:cy2, cx1:cx2]
        if (crop.shape[1], crop.shape[0]) != (out_w, out_h):
            crop = cv2.resize(crop, (out_w, out_h))
        frames.append(crop)
    return frames
