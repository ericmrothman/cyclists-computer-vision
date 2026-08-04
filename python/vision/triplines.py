"""Generalized N-tripline wrong-way / counting engine — Phase 4 of the
rebuild (see docs/SPEC.md §2.3).

Replaces the hardcoded, exactly-two-lines design in tripwire.py
(`SupervisionBikeTracker`'s one main vertical line + one angled corner
line, each with its own bespoke bookkeeping) with a camera-profile-driven
(vision/camera_profile.py) list of ANY number of tripwires, each
independently configured with one of three `rule` types:

- **"counting_only"** — fires on the first observed side-crossing in
  EITHER direction (an `sv.LineZone` transition, the same crossing
  mechanism the old main line used) with no direction semantics at all —
  claims the track_id for the total-riders denominator only; `direction`
  stays blank (`None`).
- **"bidirectional"** — same `sv.LineZone` crossing mechanism, but the
  direction the track crossed IS consulted: the line's `correct_direction`
  field (profile-configurable, default `"in"`) decides which of
  crossed_in/crossed_out maps to `"correct"` vs. `"wrong"`.
- **"unconditional_wrong_side"** — NOT an `sv.LineZone` crossing at all.
  Every frame, checks whether the track's box CENTER is currently sitting
  on the configured `trap_side` of the (infinite) line through
  start_ratio/end_ratio (see `geometry.side_of_line`). The FIRST frame
  this is ever observed to be true claims the track_id, unconditionally,
  as `"wrong"`.

  This deliberately covers BOTH "genuinely entered the frame already on
  the trap side" AND "the underlying tracker dropped and reassigned a new
  ID right around a real crossing (occlusion, a bicycle/motorcycle
  reclassification blip, etc.), so the new ID's first observed frame
  already sits past the line" THE SAME WAY — from this rule's point of
  view those two causes are indistinguishable and don't need to be told
  apart, exactly as tripwire.py's retired module docstring originally
  diagnosed for its hardcoded line 2. This rule is actually a slight
  GENERALIZATION of that old fix: because it's evaluated fresh every
  frame (not just a track's first-ever-seen frame), a track_id that
  starts out on the correct side and only later drifts onto the trap side
  is caught too, not just a track_id that's on the trap side from frame
  one. This also means a standalone `sv.LineZone` for this rule type is
  unnecessary — a plain per-frame side check already strictly subsumes
  what the old code needed a supplemental LineZone-with-center-anchors
  instance for.

Per §2.3: a track_id is claimed EXACTLY ONCE, by whichever line's
condition fires first, chronologically — evaluated in the profile's list
order, every frame, among not-yet-claimed track_ids. That single claim
simultaneously determines the track's total-riders membership (see
`TriplineSet.claimed_ids`) AND its `direction` (`TriplineSet.
direction_by_id`) together — no separate/decoupled bookkeeping needed.
This directly generalizes tripwire.py's existing shared
`crossed_tripwire_ids` pattern (today hardcoded to exactly 2 lines) to
however many a profile defines.

NOTE on the same-frame bicycle/motorcycle duplicate-track guard:
tripwire.py's `_find_duplicate_match` implemented that as a
tripwire-level fallback specifically because the OLD detection pipeline
could let one physical bike spawn two simultaneous tracker_ids in the
same frame. That's deliberately NOT reproduced here —
vision/detection.py's `UnifiedDetector.merge_bike_candidates` now fixes
that one stage earlier, structurally, before a track ID is ever assigned
at all (see that module's docstring) — so by the time boxes reach this
module there should be at most one box per physical bike per frame
already, and no tripwire-level dedup fallback is needed for
run_vision.py's pipeline.

NOTE on the trap-style ACROSS-TIME duplicate-claim guard (2026-07-29,
see config.TRAP_DUPLICATE_IOU_THRESHOLD's comment for the full
diagnosis): unlike the same-frame guard above, an
"unconditional_wrong_side" line claims a track_id on the very first
frame it's observed on the trap side — no crossing required — which
means ordinary tracker ID churn (the track dropped and got reassigned a
new id while the physical bike was still sitting in the trap zone) reads
to this rule as a brand-new wrong-way rider each time. `TriplineSet.
_is_trap_duplicate` guards against this: before a not-yet-claimed
track_id is allowed to be claimed by a trap-style line, its current box
is checked against every box claimed by a trap-style line within the
last `config.BIKE_COAST_MAX_FRAMES` frames (`TriplineSet.
_recent_trap_claims`); a high-IoU match is treated as a re-ID of the same
physical bike and the claim is silently skipped instead of double-
counted. Deliberately scoped to trap-style lines only — see that
constant's comment for why bidirectional/counting_only lines were never
vulnerable to this failure mode.
"""

from collections import deque

import numpy as np
import supervision as sv

from . import config
from .geometry import compute_iou, side_of_line



class Tripline:
    """One configured tripwire, resolved to pixel coordinates for a given
    frame size, able to evaluate one frame's set of (box, bike_id) bikes
    against its own `rule`. See camera_profile.py's module docstring for
    the field schema this is built from."""

    def __init__(self, spec, width, height):
        self.name = spec["name"]
        self.rule = spec["rule"]

        self.start = (
            int(width * spec["start_ratio"][0]), int(height * spec["start_ratio"][1])
        )
        self.end = (
            int(width * spec["end_ratio"][0]), int(height * spec["end_ratio"][1])
        )
        self.correct_direction = spec.get("correct_direction", "in")

        self.line_zone = None
        self.trap_point = None
        self._trap_sign = None

        if self.rule in ("counting_only", "bidirectional"):
            kwargs = dict(
                start=sv.Point(*self.start),
                end=sv.Point(*self.end),
                minimum_crossing_threshold=config.LINE_ZONE_MIN_CROSSING_THRESHOLD,
            )
            if spec.get("triggering_anchors") == "center":
                # See camera_profile.py's docstring / module docstring
                # above: needed for a line drawn to be crossed
                # tangentially, where a box can straddle it for many
                # consecutive frames without ever satisfying LineZone's
                # default all-4-corners-agree requirement.
                kwargs["triggering_anchors"] = (sv.Position.CENTER,)
            self.line_zone = sv.LineZone(**kwargs)
        elif self.rule == "unconditional_wrong_side":
            trap_ratio = spec["trap_side"]
            self.trap_point = (
                int(width * trap_ratio[0]), int(height * trap_ratio[1])
            )
            self._trap_sign = side_of_line(self.start, self.end, self.trap_point)

    def _is_on_trap_side(self, box):
        bx1, by1, bx2, by2 = box
        center = ((bx1 + bx2) / 2, (by1 + by2) / 2)
        sign = side_of_line(self.start, self.end, center)
        if sign == 0 or self._trap_sign == 0:
            return False
        return (sign > 0) == (self._trap_sign > 0)

    def evaluate_frame(self, real_bikes):
        """Returns a list of (bike_id, direction) that "fire" this rule
        THIS frame — direction is "correct"/"wrong" for bidirectional,
        None for counting_only, always "wrong" for
        unconditional_wrong_side. This method doesn't know or care
        whether a bike_id has already been claimed by an earlier line —
        that's `TriplineSet.evaluate`'s job; a bike_id already claimed
        may still "fire" here (e.g. an unconditional_wrong_side line
        seeing the same bike on the trap side on a later frame too), it's
        just ignored by the caller."""
        if not real_bikes:
            return []

        if self.rule == "unconditional_wrong_side":
            return [
                (bike_id, "wrong")
                for box, bike_id in real_bikes
                if self._is_on_trap_side(box)
            ]

        # counting_only / bidirectional: sv.LineZone crossing transition.
        # Fed the FULL real_bikes set every frame (not filtered to
        # not-yet-claimed ids) — LineZone needs to see every tracker_id's
        # side on every frame to maintain the per-id history it uses to
        # detect a clean crossing later; skipping frames for an
        # already-claimed id would corrupt that history for no benefit.
        xyxy = np.array([[float(c) for c in box] for box, _ in real_bikes])
        tracker_ids = np.array([bid for _, bid in real_bikes])
        detections = sv.Detections(xyxy=xyxy, tracker_id=tracker_ids)
        crossed_in, crossed_out = self.line_zone.trigger(detections)

        fired = []
        for i, (_, bike_id) in enumerate(real_bikes):
            if not (crossed_in[i] or crossed_out[i]):
                continue
            if self.rule == "counting_only":
                fired.append((bike_id, None))
            else:
                is_in = bool(crossed_in[i])
                correct = is_in if self.correct_direction == "in" else not is_in
                fired.append((bike_id, "correct" if correct else "wrong"))
        return fired


class TriplineSet:
    """Owns an ordered list of `Tripline`s built from a camera profile
    dict (see camera_profile.py), plus the shared claimed-track_id
    bookkeeping that enforces "claimed exactly once, by whichever line
    fires first, in list order" (§2.3)."""

    def __init__(self, profile, width, height):
        self.lines = [Tripline(spec, width, height) for spec in profile["lines"]]

        # Shared across every line — once a bike_id is in here, no line
        # (including the one that originally claimed it) ever claims it
        # again. This IS the total-riders denominator: "every track_id
        # ever claimed by any line" (§2.3) — unambiguous by construction,
        # no separate counting mechanism needed.
        self.claimed_ids = set()
        self.direction_by_id = {}
        self.claimed_by_line = {}

        # Trap-style (unconditional_wrong_side) duplicate-claim guard —
        # see this module's own docstring + config.TRAP_DUPLICATE_IOU_
        # THRESHOLD's comment for the full 2026-07-29 diagnosis/
        # rationale. Each entry is (frame_count, box) for a box claimed
        # by a trap-style line; pruned to the trailing
        # config.BIKE_COAST_MAX_FRAMES window on every check, so this
        # never grows unbounded over a long video.
        self._recent_trap_claims = deque()
        # Logged once per bike_id (not once per frame) so a track that
        # lingers on the trap side for many consecutive frames after
        # being suppressed doesn't spam the console.
        self._logged_trap_suppressions = set()

    def _is_trap_duplicate(self, box, frame_count):
        """True if `box` (belonging to a not-yet-claimed track_id) looks,
        by position, like the SAME physical bike as one already claimed
        by a trap-style line within the last config.BIKE_COAST_MAX_FRAMES
        frames — i.e. almost certainly a tracker re-ID, not a genuinely
        new rider (see module docstring)."""
        cutoff = frame_count - config.BIKE_COAST_MAX_FRAMES
        while self._recent_trap_claims and self._recent_trap_claims[0][0] < cutoff:
            self._recent_trap_claims.popleft()
        return any(
            compute_iou(box, claimed_box) >= config.TRAP_DUPLICATE_IOU_THRESHOLD
            for _, claimed_box in self._recent_trap_claims
        )

    def evaluate(self, bikes, frame_count):
        """Feed one frame's (box, bike_id) bike list through every line,
        in profile order. Returns a list of (bike_id, direction,
        line_name) for any bike_id claimed for the FIRST time this
        frame — every OTHER caller-visible bit of state (claimed_ids/
        direction_by_id/claimed_by_line) is updated as a side effect, so
        callers that just want "is this bike_id claimed yet" can consult
        those directly rather than re-deriving it from this return
        value."""
        real_bikes = [(box, bid) for box, bid in bikes if bid != -1]
        box_by_id = {bid: box for box, bid in real_bikes}

        newly_claimed = []
        for line in self.lines:
            fired = line.evaluate_frame(real_bikes)
            for bike_id, direction in fired:
                if bike_id in self.claimed_ids:
                    continue

                is_trap_line = line.rule == "unconditional_wrong_side"
                box = box_by_id.get(bike_id)
                if is_trap_line and box is not None and self._is_trap_duplicate(
                    box, frame_count
                ):
                    if bike_id not in self._logged_trap_suppressions:
                        self._logged_trap_suppressions.add(bike_id)
                        print(
                            f"[triplines] suppressing duplicate trap claim for "
                            f"bike_id {bike_id} on line '{line.name}' at frame "
                            f"{frame_count} (looks like a re-ID of a recently "
                            f"claimed bike in the same spot)"
                        )
                    continue

                self.claimed_ids.add(bike_id)
                self.direction_by_id[bike_id] = direction
                self.claimed_by_line[bike_id] = line.name
                newly_claimed.append((bike_id, direction, line.name))
                if is_trap_line and box is not None:
                    self._recent_trap_claims.append((frame_count, box))
        return newly_claimed

