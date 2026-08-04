"""Unified rider detection & tracking — Phase 2 of the rebuild (see
docs/SPEC.md §2.2).

Replaces the split-call architecture previously used
(a separate, untracked `model.predict(classes=[0])` call for persons and
a separate, tracked `model.track(classes=BIKE_CLASSES)` call for bikes,
relying on `agnostic_nms=True` to collapse a bike scoring above threshold
on both `bicycle` and `motorcycle` in the same frame into one surviving
box) with the design the spec calls for: ONE detection pass per frame
across every class that matters (person + all bike-candidate classes),
followed by an explicit, deliberate post-hoc class-merge pass — run
immediately after detection, before anything else touches the boxes —
that drops a duplicate bike-candidate box BEFORE a persistent track ID is
ever assigned to it.

Why this fixes bug #2 (one physical bike double-counted as two different
bike_ids) *structurally*, not just by convention:

- `agnostic_nms=True` (the old fix) only ever suppresses one of the two
  class-scored boxes if their IoU clears Ultralytics' own NMS suppression
  threshold (0.7 by default) — a bike whose bicycle-scored and
  motorcycle-scored boxes disagree enough in size/position (a common
  outcome: a tighter bicycle-scored crop vs. a looser motorcycle-scored
  one) can fall under that threshold and never get collapsed at all.
  `tripwire.py`'s `_find_duplicate_match` existed specifically as a
  tripwire-level fallback for exactly this leftover gap.
- Worse, `agnostic_nms=True` pools NMS suppression across EVERY class in
  the call. Once person is folded into the *same* unified call this
  module makes (see below), that would mean a bike box could lose the
  NMS competition entirely to a higher-confidence, overlapping PERSON
  box and get silently dropped — the exact reason previous versions kept person
  detection in a totally separate call in the first place.

`merge_bike_candidates` below replaces both of these with one
deliberate, class-scoped pass: person boxes are never included in the
bike-candidate merge pool at all (so they can never suppress a bike box,
structurally, not by keeping them in a separate API call), and the
merge's IoU threshold (`config.BIKE_MERGE_IOU_THRESHOLD`) is tuned
specifically for the bicycle/motorcycle size-disagreement case that could
slip under NMS's own default threshold. Because this runs BEFORE track
IDs are assigned (see `UnifiedDetector.detect_and_track` below — the
merge pass sits between `model.predict()` and `self.tracker.
update_with_detections()`), the tracker never even sees the duplicate
box, so there's no later tracker_id-dedup fallback needed downstream —
`tripwire.SupervisionBikeTracker`'s own `_find_duplicate_match` is kept
only as a defensive fallback, not relied on by this
module's callers (`run_vision.py`).

Persistent track IDs are assigned via `supervision.ByteTrack`, applied to
the full merged detection set (person + bike-candidates together) rather
than via Ultralytics' own `model.track()`/BoT-SORT machinery — this is
the only way to inject the merge pass BETWEEN detection and
track-ID-assignment, since Ultralytics' high-level `.track()` call bakes
detection and tracking into one call with no hook in between. Person
track IDs are computed but never used for anything downstream (a rider's
identity is never needed — the pipeline only ever needs "whoever's box
overlaps this bike's box, right now, this frame" — see
the module docstring for the same point); tracking them
anyway is harmless, and it means this module always hands the rest of
the pipeline one single, uniform `Detections` object rather than two
different code paths for two different class groups.
"""

from collections import defaultdict, deque

import numpy as np
import supervision as sv

from . import config
from .geometry import compute_iou


def merge_bike_candidates(detections, bike_class_ids, iou_threshold):
    """Deliberate, bike-candidate-only replacement for agnostic NMS (see
    module docstring). Among boxes whose class_id is in `bike_class_ids`
    ONLY (person and any other class are left completely untouched), any
    pair with IoU >= `iou_threshold` is treated as the same physical
    object: the lower-confidence box is dropped, the higher-confidence
    one is kept — before either one has been assigned a track ID.

    Deliberately does NOT care whether the two boxes share a class_id —
    the whole point is to collapse a bike that scored above threshold on
    BOTH `bicycle` and `motorcycle` in the same frame, which by
    definition means the two duplicate boxes have DIFFERENT class_ids.
    """
    if len(detections) == 0:
        return detections

    is_bike = np.isin(detections.class_id, list(bike_class_ids))
    bike_idx = np.where(is_bike)[0]
    if len(bike_idx) < 2:
        return detections

    boxes = detections.xyxy
    confidences = (
        detections.confidence if detections.confidence is not None
        else np.ones(len(detections))
    )

    keep = np.ones(len(detections), dtype=bool)

    # Process bike-candidate boxes in descending-confidence order, so the
    # highest-confidence box in any overlapping cluster is always the one
    # that survives, regardless of which order the detector happened to
    # emit them in.
    order = bike_idx[np.argsort(-confidences[bike_idx])]

    for pos, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[pos + 1:]:
            if not keep[j]:
                continue
            if compute_iou(boxes[i], boxes[j]) >= iou_threshold:
                keep[j] = False  # lower-confidence duplicate, dropped

    return detections[keep]


class UnifiedDetector:
    """Owns the persistent `sv.ByteTrack` tracker instance and the
    per-bike_id coasting bookkeeping across an entire video-processing
    run, and exposes a single per-frame entrypoint (`detect`) that
    performs detection + bike-candidate merge + track-ID assignment +
    coasting in one call — the Phase 2 replacement for the two separate
    `model.predict()`/`model.track()` calls plus
    `tripwire.SupervisionBikeTracker.parse_detections`/`apply_coasting`
    that was previously used.
    """

    def __init__(self, width, height, bike_class_ids=None, person_class_id=None,
                 merge_iou_threshold=None):
        self.width = width
        self.height = height
        self.bike_class_ids = set(bike_class_ids if bike_class_ids is not None else config.BIKE_CLASSES)
        self.person_class_id = (
            person_class_id if person_class_id is not None else config.PERSON_CLASS_ID
        )
        self.merge_iou_threshold = (
            merge_iou_threshold if merge_iou_threshold is not None else config.BIKE_MERGE_IOU_THRESHOLD
        )
        self.tracker = sv.ByteTrack()

        # --- Track-coasting bookkeeping (see BIKE_COAST_MAX_FRAMES in
        # config.py). Identical purpose/logic to
        # tripwire.SupervisionBikeTracker.apply_coasting — kept as a
        # separate copy here (rather than shared) since this module's
        # merge pass runs one stage earlier and should be fully
        # independent/swappable from tripwire.py's own detection-parsing
        # path (used only by legacy systems now). ---
        self.bike_last_real_frame = {}
        self.bike_last_two_real = defaultdict(lambda: deque(maxlen=2))
        self._coast_expired_warned = set()

    def detect_and_track(self, model, frame, conf=None, imgsz=None):
        """The actual "one call per frame" (see module docstring): a
        single `model.predict()` across person + every bike-candidate
        class, the bike-candidate-only merge pass, then track-ID
        assignment via `sv.ByteTrack` — in that order, so the tracker
        only ever sees the already-deduplicated box set."""
        classes = [self.person_class_id] + sorted(self.bike_class_ids)
        conf = conf if conf is not None else config.UNIFIED_DETECTION_CONF
        imgsz = imgsz if imgsz is not None else config.UNIFIED_DETECTION_IMGSZ

        results = model.predict(
            frame, classes=classes, conf=conf, imgsz=imgsz,
            # Stock per-class NMS — see module docstring for why
            # agnostic_nms is deliberately NOT used here: it's replaced
            # entirely by merge_bike_candidates below, which (unlike
            # agnostic_nms) can never let a bike box lose to an
            # overlapping person box, since person is never in its merge
            # pool.
            agnostic_nms=False, verbose=False,
        )
        detections = sv.Detections.from_ultralytics(results[0])
        detections = merge_bike_candidates(detections, self.bike_class_ids, self.merge_iou_threshold)
        detections = self.tracker.update_with_detections(detections)
        return detections

    def split(self, detections):
        """Splits a merged, tracked `Detections` object into (persons,
        bikes) as (box, id) lists — the same shape
        `tripwire.SupervisionBikeTracker.parse_detections` returned, for
        drop-in compatibility with the rest of the pipeline (tripwire
        crossing evaluation, rider-matching, etc. all operate generically
        on these lists regardless of which module produced them)."""
        persons, bikes = [], []
        if detections.class_id is None or len(detections) == 0:
            return persons, bikes

        tracker_ids = (
            detections.tracker_id if detections.tracker_id is not None
            else [-1] * len(detections)
        )

        for box, cls, tid in zip(detections.xyxy, detections.class_id, tracker_ids):
            tid_int = int(tid) if tid is not None else -1
            cls_int = int(cls)
            if cls_int == self.person_class_id:
                persons.append((box, tid_int))
            elif cls_int in self.bike_class_ids:
                bikes.append((box, tid_int))

        return persons, bikes

    def apply_coasting(self, bikes, frame_count):
        """Bridge short detection gaps for a bike_id via constant-
        velocity extrapolation. Identical logic/rationale to
        `tripwire.SupervisionBikeTracker.apply_coasting` (see that
        module's docstring and config.BIKE_COAST_MAX_FRAMES) — ported
        here rather than shared so this module has no dependency on
        tripwire.py at all."""
        bikes = list(bikes)
        detected_bike_ids_this_frame = {bid for _, bid in bikes if bid != -1}

        for bike_box, bike_id in bikes:
            if bike_id == -1:
                continue
            self.bike_last_real_frame[bike_id] = frame_count
            self.bike_last_two_real[bike_id].append((frame_count, tuple(map(int, bike_box))))
            self._coast_expired_warned.discard(bike_id)

        for bike_id, last_frame in list(self.bike_last_real_frame.items()):
            if bike_id in detected_bike_ids_this_frame:
                continue
            gap = frame_count - last_frame
            if gap <= 0:
                continue
            if gap > config.BIKE_COAST_MAX_FRAMES:
                self._coast_expired_warned.add(bike_id)
                continue
            history = self.bike_last_two_real.get(bike_id)
            if history is None or len(history) < 2:
                continue
            (f1, box1), (f2, box2) = history[0], history[1]
            if f2 == f1:
                continue
            dt = f2 - f1
            vx1 = (box2[0] - box1[0]) / dt
            vy1 = (box2[1] - box1[1]) / dt
            vx2 = (box2[2] - box1[2]) / dt
            vy2 = (box2[3] - box1[3]) / dt
            dframes = frame_count - f2
            coast_box = (
                max(0, min(self.width, int(box2[0] + vx1 * dframes))),
                max(0, min(self.height, int(box2[1] + vy1 * dframes))),
                max(0, min(self.width, int(box2[2] + vx2 * dframes))),
                max(0, min(self.height, int(box2[3] + vy2 * dframes))),
            )
            if coast_box[2] > coast_box[0] and coast_box[3] > coast_box[1]:
                bikes.append((coast_box, bike_id))

        return bikes

    def detect(self, model, frame, frame_count, conf=None, imgsz=None):
        """Top-level per-frame entrypoint: detect + merge + track, split
        into (persons, bikes), then bridge coasting gaps for bikes.
        Returns (persons, bikes) as (box, id) lists, ready to hand to
        `tripwire.SupervisionBikeTracker.evaluate_crossings`/
        `record_box_history` and the rest of the pipeline exactly as
        legacy systems used split call outputs."""
        detections = self.detect_and_track(model, frame, conf=conf, imgsz=imgsz)
        persons, bikes = self.split(detections)
        bikes = self.apply_coasting(bikes, frame_count)
        return persons, bikes
