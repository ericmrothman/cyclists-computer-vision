"""Phone-use judgment at the crossing — docs/SPEC.md §2.4.

`PhoneCrossingJudge` decides, for every tripline-claimed crossing,
whether the rider was using a phone AT THE MOMENT OF CROSSING — by
classifying rider crops gathered straight from the live frame buffer
over a `PHONE_JUDGE_WINDOW_BEFORE/AFTER_SEC` window around the crossing
frame.

--- 2026-07-31: judgment moved OFF the evidence clip ---
Until this redesign, phone use was judged by decoding the crossing's
finished evidence clip (`PhoneClassifier.predict_clip`, run from
`EventLogger.attach_clip`), free-sampling frames across the clip's whole
6-second span. That had two defects, one semantic and one structural:

1. **It judged the wrong thing.** The clip spans 3s each side of the
   crossing, so a rider who STOPPED to use their phone after passing the
   line — acceptable behavior, not what the project counts — could be
   flagged by frames that have nothing to do with the crossing itself.
   Judgment is about the moment of crossing; the sampled frames now come
   only from a tight window around it (see the config comments for how
   ±1.0s was chosen against the labelled data).

2. **It ran too late to be seen.** A clip can't finalize until its
   3s after-window has elapsed, plus encode time — by which point the
   rider had usually left frame and their track had been dropped, so the
   PHONE chip `overlay.draw_bike_box` draws was structurally almost
   never visible and the HUD counter always lagged. Judging from the
   buffer at crossing+1.0s lands while the rider is typically still on
   screen: the chip lights the same frame the judgment is made.

The frames themselves are IDENTICAL in kind to what the clip-based path
judged: same shared buffer, same crop geometry, same canonical-size
resize (`vision/rider_crops.py` — extracted from ClipManager for exactly
this reason; see its docstring for why one implementation is a
correctness property). That's what keeps inference consistent with the
classifier's training data, which is built from clip frames. The one
remaining difference — training frames passed through an H.264
encode/decode, these crops don't — is deliberate and measured, not
overlooked (§2.4.1 records the check).

The evidence clip itself is unchanged and now exists purely for human
review (§2.7.1). One consequence worth stating: phone judgment now works
in `--no-save-clips` runs too, since it never needed the encoded file —
only the crops.

Same queue/finalize/pop lifecycle as `ClipManager`, and the same
separation of concerns: this class never touches CSV state. run_vision's
loop drains judgments and hands them to
`EventLogger.apply_phone_prediction`, whose None-means-no-judgment
contract (a broken model must never write confident-looking negatives)
is unchanged from the clip era — see that method's docstring.
"""

from . import config
from . import rider_crops
from .phone_classifier import aggregate_probability


class PhoneCrossingJudge:
    """Judges phone use for queued crossings once their window has fully
    elapsed. Construct once per run with the run's shared
    `RiderFrameBuffer` + `bike_box_history` and a loaded-or-lazy
    `PhoneClassifier`; run_vision constructs it only when a classifier
    exists at all (no classifier -> no judge, same as no clip manager
    when clips are off)."""

    def __init__(self, fps, frame_buffer, bike_box_history, classifier):
        self.fps = fps
        self.frame_buffer = frame_buffer
        self.bike_box_history = bike_box_history
        self.classifier = classifier

        self.before_frames = max(1, int(round(config.PHONE_JUDGE_WINDOW_BEFORE_SEC * fps)))
        self.after_frames = max(1, int(round(config.PHONE_JUDGE_WINDOW_AFTER_SEC * fps)))

        # bike_ids ever queued this run — same claimed-exactly-once
        # contract as ClipManager.queued (a bike is only claimed by a
        # tripline once, but queue() stays idempotent anyway).
        self.queued = set()
        # bike_id -> crossing_frame
        self.pending = {}

    def queue(self, bike_id, crossing_frame):
        """Queue one crossing for judgment once its after-window elapses.
        No-op if this bike_id was already queued this run."""
        if bike_id in self.queued:
            return
        self.queued.add(bike_id)
        self.pending[bike_id] = crossing_frame

    def finalize_ready(self, frame_count):
        """Judge every pending crossing whose window has now fully
        elapsed. Returns a list of (bike_id, flag, prob, source) tuples —
        `flag is None` meaning "couldn't judge" (no usable crops, model
        failed to load), which callers must pass through to
        apply_phone_prediction unchanged so its no-op contract applies."""
        ready_ids = [
            bike_id for bike_id, crossing_frame in self.pending.items()
            if frame_count >= crossing_frame + self.after_frames
        ]
        return [self._judge(bike_id) for bike_id in ready_ids]

    def finalize_all_remaining(self):
        """The video ended before some pending crossings' full window
        could elapse — judge them now on whatever window was actually
        captured (mirror of ClipManager.finalize_all_remaining). A
        crossing in the video's last frames is judged on its before-side
        frames alone rather than not at all."""
        return [self._judge(bike_id) for bike_id in list(self.pending.keys())]

    # --- Internals ---------------------------------------------------------

    def _judge(self, bike_id):
        crossing_frame = self.pending.pop(bike_id)
        lo = crossing_frame - self.before_frames
        hi = crossing_frame + self.after_frames

        crops = rider_crops.gather_crops(
            self.frame_buffer, self.bike_box_history, bike_id, lo, hi,
        )
        if not crops:
            return (bike_id, None, "", "")

        # Same per-frame transform the evidence clip would have applied
        # to these exact frames (see module docstring): every crop
        # resized to the window's median size before classification.
        selected = _evenly_spaced_items(crops, config.PHONE_INFERENCE_FRAMES)
        frames = rider_crops.render_crops(
            self.frame_buffer, selected, rider_crops.canonical_size(crops),
        )

        probs = self.classifier.predict_frames(frames)
        prob = aggregate_probability(probs)
        if prob is None:
            return (bike_id, None, "", "")

        return (
            bike_id,
            prob >= self.classifier.threshold,
            round(prob, 4),
            f"model:{self.classifier.version_name}",
        )


def _evenly_spaced_items(items, count):
    """Up to `count` entries spread evenly across `items`, order
    preserved, endpoints included — the same even-spread policy the
    clip-based path used over timestamps, applied to the gathered crop
    list directly (which may be shorter than the nominal window wherever
    frames were missing from the buffer or the bike had no box)."""
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (count - 1)
    indices = sorted({int(round(i * step)) for i in range(count)})
    return [items[i] for i in indices]
