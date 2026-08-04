"""Evidence-clip generation for reviewed events — Phase 5/10 (docs/SPEC.md
§2.7.1).

`ClipManager` consumes a shared rolling, DOWNSCALED frame buffer
(`vision/rider_crops.RiderFrameBuffer`, injected — see that module's
docstring for who owns it and why) — deliberately separate from
`events.EventLogger`'s own small full-res buffer, which exists only to
pick the sharpest single frame for a still crop/thumbnail — plus the
box-history lookup needed to crop/pad each buffered frame around a
moving bike/rider, and writes a short mp4 for every crossing once its
capture window (config.CLIP_SECONDS_BEFORE/AFTER) has fully elapsed.

--- One clip per crossing, not per flag (2026-07-25 redesign) ---
Previously, a clip was keyed by (bike_id, flag_type) — a wrong-way claim
and a confirmed phone-use got two INDEPENDENT clips for the same bike,
each logged as its own review_queue.csv row. docs/SPEC.md §2.7 now
reviews EVERY crossing (not just algorithmically-flagged ones), and
events.csv is a one-row-per-bike table — so a clip is now keyed by
bike_id alone: exactly one clip per crossing, covering whatever the
tripline claim/phone-signal state looked like around that one moment.
`queue_clip` is a no-op if this bike_id has already been queued this run
(a bike is only ever claimed by a tripline once).

--- Encoding: a single ffmpeg pass, not cv2.VideoWriter ---
Every buffered, cropped frame for a clip is piped directly into ONE
`ffmpeg` process (rawvideo over stdin -> libx264/yuv420p) rather than
being written with cv2.VideoWriter. This class used to write an
intermediate cv2.VideoWriter(fourcc="mp4v") file first and shell out to a
SECOND ffmpeg pass to re-encode that to H.264 afterward, because OpenCV's
mp4v output (MPEG-4 Part 2) doesn't decode in a browser <video> element —
diagnosed firsthand: a clip downloaded fine over HTTP but rendered as a
blank/black player in the review tool. That two-pass design worked, but
it re-encoded every clip twice (real CPU cost and a second generation of
lossy compression for no visual benefit) purely because of a fixable
sequencing mistake. Piping crops straight into libx264 gets the same
guaranteed-playable output in one encode, with no mp4v intermediate file
at all. The tradeoff: ffmpeg is now a HARD dependency for clip generation
(see __init__ below) rather than a best-effort nice-to-have — see that
docstring for why silently falling back to an unplayable file is worse
than failing loudly.

--- Canonical output size: median crop, not "whichever frame is first" ---
A rider's on-screen box size genuinely changes across a several-second
clip as they move closer to/farther from the camera, so every frame's
crop has to be resized to ONE shared size regardless (cv2/ffmpeg both
require a constant frame size for a single video stream). The previous
version anchored that shared size to whichever frame happened to be
written FIRST — an arbitrary choice tied to when the capture window
happened to start, not to the rider's actual apparent size across the
whole clip. A clip that starts with the rider still far away would lock
the ENTIRE clip's resolution to that one small first frame, quietly
throwing away detail on every later, closer frame even though nothing
forced that trade. `rider_crops.canonical_size` instead looks at every
candidate frame's crop dimensions up front and picks the MEDIAN
width/height — every frame in the window is "close to" that size by
construction, so the per-frame resize below stays modest in both
directions instead of being dominated by one edge-of-window frame.

--- 2026-07-31: frame buffer + crop geometry extracted ---
The rolling downscaled frame buffer and the whole crop-geometry chain
(nearest-box lookup, pad, aspect-expand, canonical size, crop+resize)
moved verbatim to `vision/rider_crops.py`, because phone-use judgment
now consumes the exact same crops directly from memory at the crossing
(docs/SPEC.md §2.4) instead of decoding this class's finished mp4. This
class now takes the shared `RiderFrameBuffer` as an injected dependency
— run_vision.py owns it and feeds it frames — and keeps only what is
genuinely clip-specific: the queue/finalize lifecycle and the ffmpeg
encode. See rider_crops.py's module docstring for why sharing one
implementation is a correctness property, not tidiness.
"""

import shutil
import subprocess
from pathlib import Path

from . import config
from . import rider_crops



class ClipManager:
    def __init__(self, video_stem, fps, width, height, bike_box_history,
                 frame_buffer, data_dir="data", save_clips=True):
        self.video_stem = video_stem
        self.fps = fps
        self.width = width
        self.height = height
        # Shared reference (not owned) to run_vision.py's bike_box_history
        # — frame_idx -> (bx1, by1, bx2, by2) in FULL-res pixel
        # coordinates, per bike_id. Its deque maxlen must be sized to
        # cover at least this clip's before+after window (run_vision.py's
        # responsibility, not this class's) or older frames a clip needs
        # will already have been evicted by the time it's finalized.
        self.bike_box_history = bike_box_history

        self.save_clips = save_clips

        # Evidence clips are only ever useful to a human reviewer if they
        # actually play back in the review tool's browser <video>
        # element (see module docstring) — every clip is now encoded by
        # piping frames straight into `ffmpeg`, with no cv2.VideoWriter
        # fallback path that could still produce SOME file without it.
        # Failing here, once, at startup, is far better than discovering
        # hours into an unattended batch run that every single clip
        # written so far is silently unplayable.
        if save_clips and shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "ffmpeg not found on PATH, but evidence-clip generation "
                "(save_clips=True) requires it — see ClipManager's module "
                "docstring for why there's no fallback encoder. Install "
                "ffmpeg, or pass --no-save-clips to skip evidence-clip "
                "generation for this run (events.csv/crops/thumbnails are "
                "unaffected either way)."
            )

        # Shared reference (not owned) to run_vision.py's RiderFrameBuffer
        # — see rider_crops.py. Its window must cover at least this clip's
        # before+after window (run_vision.py's responsibility, same
        # contract as bike_box_history above).
        self.frame_buffer = frame_buffer

        self.before_frames = max(1, int(round(config.CLIP_SECONDS_BEFORE * fps)))
        self.after_frames = max(1, int(round(config.CLIP_SECONDS_AFTER * fps)))

        self.clips_dir = None
        if save_clips:
            self.clips_dir = Path(data_dir) / "clips" / video_stem
            self.clips_dir.mkdir(parents=True, exist_ok=True)

        # bike_ids already queued this run, regardless of whether their
        # clip has finished/is still pending — see module docstring.
        self.queued = set()

        # bike_id -> {"trigger_frame"}
        self.pending = {}

        # Finalized clips not yet claimed by the caller — see
        # pop_ready_clips(). Buffered here rather than written straight
        # to events.csv because THIS class has no CSV-writing concerns of
        # its own (single-responsibility, same split as
        # events.EventLogger vs. run_vision.py's own orchestration).
        self._ready = []


    # --- Clip lifecycle ----------------------------------------------------

    def queue_clip(self, bike_id, trigger_frame):
        """Queue a clip capture window centered on `trigger_frame` for
        this bike_id's crossing — no-op if this bike_id was already
        queued earlier this run (see module docstring)."""
        if not self.save_clips:
            return
        if bike_id in self.queued:
            return
        self.queued.add(bike_id)
        self.pending[bike_id] = {
            "trigger_frame": trigger_frame,
        }


    def finalize_ready_clips(self, frame_count):
        """Finalize (write the mp4 for) any pending clip whose capture
        window has now fully elapsed."""
        ready_ids = [
            bike_id for bike_id, info in self.pending.items()
            if frame_count >= info["trigger_frame"] + self.after_frames
        ]
        for bike_id in ready_ids:
            self._finalize(bike_id)

    def finalize_all_remaining(self):
        """The video ended before some pending clips' full capture window
        could elapse (e.g. the crossing happened in the last few frames)
        — finalize them now using whatever window was actually
        captured."""
        for bike_id in list(self.pending.keys()):
            self._finalize(bike_id)

    def pop_ready_clips(self):
        """Returns (and clears) every clip finalized since the last call
        — each a dict with bike_id/trigger_frame/clip_path, ready for the
        caller to hand to events.EventLogger.attach_clip."""
        ready = self._ready
        self._ready = []
        return ready


    # --- Internals ---------------------------------------------------------

    def _encode_clip(self, full_path, bike_id, lo, hi):
        """Crop+resize every buffered frame in [lo, hi] to one shared
        canonical size (all via vision/rider_crops — the same geometry
        the phone judge consumes, see module docstring) and pipe them, in
        order, straight into a single ffmpeg process encoding directly to
        H.264/yuv420p. Returns the written clip's path, or "" if nothing
        was actually written — no usable frames, or ffmpeg itself
        failed (in which case no partial file is left behind either)."""
        crops = rider_crops.gather_crops(
            self.frame_buffer, self.bike_box_history, bike_id, lo, hi,
        )
        if not crops:
            return ""

        out_w, out_h = rider_crops.canonical_size(crops)

        proc = subprocess.Popen(
            [
                "ffmpeg", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{out_w}x{out_h}", "-r", str(self.fps),
                "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-an",
                str(full_path),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        try:
            for crop in rider_crops.render_crops(self.frame_buffer, crops, (out_w, out_h)):
                proc.stdin.write(crop.tobytes())
        except BrokenPipeError:
            # ffmpeg already exited (crashed) mid-write — fall through to
            # the returncode check below, which reports why.
            pass
        finally:
            proc.stdin.close()

        _, stderr = proc.communicate()
        if proc.returncode != 0 or not full_path.exists():
            print(
                f"[clips] ffmpeg failed to encode {full_path} "
                f"(exit {proc.returncode}) — no clip written for this "
                f"event. ffmpeg stderr:\n{stderr.decode(errors='replace')}"
            )
            full_path.unlink(missing_ok=True)
            return ""

        return str(full_path)

    def _finalize(self, bike_id):
        info = self.pending.pop(bike_id)
        trigger_frame = info["trigger_frame"]

        lo = trigger_frame - self.before_frames
        hi = trigger_frame + self.after_frames

        clip_path = ""

        if self.clips_dir is not None:
            filename = f"bike_{bike_id}.mp4"
            full_path = self.clips_dir / filename
            clip_path = self._encode_clip(full_path, bike_id, lo, hi)

        self._ready.append({
            "bike_id": bike_id,
            "trigger_frame": trigger_frame,
            "clip_path": clip_path,
        })

