"""Bike/person detection parsing (via `supervision`) and tripwire-crossing
/ direction detection using `sv.LineZone`.

This is the `supervision`-based counterpart to a hand-rolled straddle-check
tracker. It keeps the coasting/box-history bookkeeping (ported essentially
verbatim — `sv`'s trackers have the exact same "no box during a lost-track
gap" limitation as ultralytics' built-in tracker) but delegates
crossing/direction detection itself to `sv.LineZone` instead of a
hand-rolled straddle-check + position-history diff.

NOTE (Phase 2 / run_vision.py, see docs/SPEC.md §2.2): the unified
detection/tracking pipeline (vision/detection.py's UnifiedDetector) does
NOT call this class's `parse_detections`/`apply_coasting` methods — those
are superseded by UnifiedDetector's single merge-then-track call and its
own coasting bookkeeping. run_vision.py still constructs and uses a
`SupervisionBikeTracker` instance purely for its `sv.LineZone`-based
crossing/direction logic (`evaluate_crossings`/`evaluate_crossings_2`/
`record_box_history`), fed with UnifiedDetector's already-tracked bike
list — see that module's docstring for why sharing this logic here (rather
than duplicating it) is safe: everything below this point in the pipeline
operates generically on (box, bike_id) lists regardless of which upstream
module produced them.

IMPORTANT semantic difference from a straddle-check tracker, worth knowing
before comparing outputs frame-for-frame:

- A straddle-check fires the instant a box's edges straddle the tripwire
  x-coordinate (`bx1 < tripwire_x < bx2`) on a single frame.
- `sv.LineZone` instead tracks, per tracker_id, which side of the line
  every one of the box's corner anchors is on, and only fires once that
  side cleanly flips (all anchors previously on one side, now all on the
  other, for at least `LINE_ZONE_MIN_CROSSING_THRESHOLD + 1` consecutive
  frames) — a frame where the box's edges straddle the line but its
  corners haven't fully crossed does NOT trigger. This makes LineZone
  more resistant to a box that jitters back and forth across the line
  without truly crossing, but it also means the recorded crossing frame
  will typically land a few frames later than a straddle trigger.

Direction mapping (verified empirically — see dev notes): motion in the
same direction as the line's start->end vector rotated -90 degrees marks
`crossed_in`; for our vertical top-to-bottom line, left-to-right motion is
`crossed_in` and right-to-left is `crossed_out`. We map `crossed_in` ->
"correct" and `crossed_out` -> "wrong". This mapping only applies to the
MAIN tripwire — see below for why the second tripwire deliberately
doesn't use it.

A second, optional `sv.LineZone` (see `tripwire_2_start`/`tripwire_2_end`
below) can be added to catch wrong-way riders specifically in a corner
the main vertical line doesn't cover well — e.g. a rider entering against
traffic from the bottom-right of frame. It's evaluated completely
independently (its own LineZone instance, so its own per-tracker_id side
history) but feeds the exact same shared `crossed_tripwire_ids` /
`bike_direction` bookkeeping as the main line, so a bike_id is only ever
counted as a "new" crossing once, regardless of which line caught it
first.

Unlike the main line, tripwire #2 is NOT bidirectional: reaching it
before ever crossing the main vertical tripwire is itself the wrong-way
signal, regardless of which way the bike's box actually crosses line 2's
own start->end vector. A legitimate rider is expected to cross the MAIN
tripwire first (e.g. someone turning right off the cross street and
continuing the correct way down the block); if a bike_id's first-ever
counted crossing instead comes from line 2, that means it entered the
frame from the wrong-way corner — so it's unconditionally logged as
"wrong," independent of crossed_in/crossed_out. This also covers a bike
that crosses line 2 first and only crosses line 1 afterward: that's still
a wrong-way entry, it just happens to also pass through the main line
later (and since a bike_id is only ever counted once — see
`crossed_tripwire_ids` above — that later line-1 crossing is a no-op and
can't overwrite the "wrong" already recorded). See `_evaluate_line`'s
`line_id` param for where this is enforced.

IMPORTANT known gap #1 this module works around: `sv.LineZone.trigger()`
only ever recognizes a CROSSING — it needs to observe a given
`tracker_id` on one side of the line on some frame, then later observe
that same `tracker_id` having flipped cleanly to the other side. It has
no concept of "this box is already sitting past the line." If a
tracker_id's very first-ever observed frame already places its box
on/past tripwire #2 — either because the rider genuinely entered the
frame right at that corner, OR because the underlying tracker dropped
and reassigned a new ID right around the crossing (occlusion, a
bicycle/motorcycle reclassification blip — see BIKE_CLASSES in
config.py — or a real detection gap longer than BIKE_COAST_MAX_FRAMES)
— LineZone has no earlier "before" observation to flip from, and will
silently NEVER count that tracker_id, no matter how long it goes on to
be tracked afterward. From the code's point of view these two causes
(genuine corner entry vs. ID churn) are indistinguishable and don't need
to be told apart: both are exactly "a bike_id whose first-ever observed
frame is already inside line 2's trap-corner region." `_evaluate_line`
supplements LineZone's normal transition-based trigger with an explicit
check for exactly this — see `bike_ever_seen`/`_is_in_line2_trap_zone`
below. This supplemental check is deliberately only applied to line 2,
not the main line — line 2's crossings are unconditionally "wrong"
regardless of direction (see above), so "already in the trap zone on
first sight" is an unambiguous signal there. The main line is
bidirectional and a legitimate rider could plausibly first appear on
either side of it for innocent reasons, so the same heuristic isn't
safe to apply there without further evidence.

IMPORTANT known gap #2 this module works around (line 2 only — see
`triggering_anchors` on `line_zone_2` below): `sv.LineZone`'s DEFAULT
trigger logic requires ALL FOUR of a box's corner anchors to agree on
one side of the line before it even updates that tracker_id's crossing
history for the frame — a frame where the box straddles the line (some
corners on one side, some on the other) is skipped entirely, not
counted as "not yet crossed." Diagnosed against real footage
(bike_ids 1155/1079, 2026-07-23_..._ww-test_01): tripwire #2 is drawn
diagonally across a corner specifically to be crossed somewhat
tangentially, and combined with this footage's large rider bounding
boxes, that made the box straddle the line for the large majority of
the frames it visually overlapped it. All 4 corners briefly agreed for
only ~4 consecutive frames before drifting back — never long enough to
satisfy the sustained-crossing check — so the crossing was silently
never counted despite being clearly visible on screen the whole time.
`line_zone_2` is therefore constructed with `triggering_anchors=
(sv.Position.CENTER,)`: a single center-point anchor can't straddle
anything by definition, so it flips cleanly the instant the box's
midpoint crosses. Line 1 deliberately keeps the stricter default
(all 4 corners) — it's a simple vertical line that boxes rarely
straddle for long, and the extra jitter-resistance is still useful
there.

IMPORTANT known gap #3 this module works around (both lines, but
diagnosed via line 2): the bicycle/motorcycle NMS ambiguity described in
config.py above BIKE_CLASSES can let ONE physical bike spawn TWO
simultaneous, independently tracked boxes/tracker_ids even with
DETECTION_AGNOSTIC_NMS_V2 enabled — agnostic NMS only collapses the two
class-scored boxes into one if their IoU clears the suppression
threshold, and a bike whose bicycle-scored and motorcycle-scored boxes
disagree enough in size/position can fall under that threshold and never
get collapsed. Diagnosed against real footage (bike_ids 1155/1079,
2026-07-23_..._ww-test_01): both tracker_ids independently satisfied
tripwire #2's crossing logic a frame apart, and were counted/logged as
TWO separate wrong-way riders for what was visibly one bike-share bike
with one rider. `_evaluate_line` guards against this with a duplicate-
track check (see `duplicate_bike_ids`/`_find_duplicate_match` below):
before letting a not-yet-crossed bike_id count as a NEW crossing, it
checks whether that bike_id's current-frame box heavily overlaps an
ALREADY-crossed bike_id's current-frame box (see
config.DUPLICATE_BIKE_IOA_THRESHOLD) — if so, it's treated as the same
physical bike and permanently excluded from crossing-counting from then
on, rather than double-counted. (Phase 2's UnifiedDetector fixes this one
frame earlier, structurally — see vision/detection.py — so this check
should rarely if ever trigger when fed UnifiedDetector's output; kept as
a defensive fallback rather than removed.)
"""


from collections import defaultdict, deque

import numpy as np
import supervision as sv

from . import config
from .geometry import compute_ioa


class SupervisionBikeTracker:
    """Owns tripwire-crossing and direction determination via
    `sv.LineZone`, plus (for standalone use) its own detection-parsing
    and coasting bookkeeping.
    """

    def __init__(self, width, height, tripwire_x,
                 tripwire_2_start=None, tripwire_2_end=None):
        self.width = width
        self.height = height
        self.tripwire_x = tripwire_x

        self.line_zone = sv.LineZone(
            start=sv.Point(tripwire_x, 0),
            end=sv.Point(tripwire_x, height),
            minimum_crossing_threshold=1,
        )

        # Second, optional angled tripwire (see module docstring) — only
        # built if both endpoints are supplied, so callers that don't need
        # it (or existing tests) don't have to pass anything extra.
        self.line_zone_2 = None
        self.tripwire_2_start = tripwire_2_start
        self.tripwire_2_end = tripwire_2_end
        # Which side of line 2 is the "trap corner" (see module docstring
        # and `_is_in_line2_trap_zone` below) — derived once at
        # construction time from where the frame's bottom-right corner
        # falls relative to the line, rather than hardcoded, so this
        # stays correct if TRIPWIRE_2_START_RATIO/END_RATIO are ever
        # retuned to point the line a different way.
        self._line2_trap_sign = None
        if tripwire_2_start is not None and tripwire_2_end is not None:
            self.line_zone_2 = sv.LineZone(
                start=sv.Point(*tripwire_2_start),
                end=sv.Point(*tripwire_2_end),
                minimum_crossing_threshold=1,
                # Single-anchor (box-center) trigger — see module
                # docstring's "IMPORTANT known gap #2" for the full
                # rationale. Deliberately NOT applied to the main
                # `line_zone` above.
                triggering_anchors=(sv.Position.CENTER,),
            )
            self._line2_trap_sign = self._cross(
                tripwire_2_start, tripwire_2_end, (width, height)
            )

        self.bike_direction = {}
        self.crossed_tripwire_ids = set()

        # bike_ids identified as a duplicate tracker_id for a physical
        # bike that's already been counted via a DIFFERENT tracker_id —
        # see module docstring's "IMPORTANT known gap #3" and
        # `_find_duplicate_match` below. Once added here, a bike_id is
        # permanently excluded from ever counting as a new crossing on
        # either line, even if it's later observed to (re-)satisfy
        # LineZone's own trigger on its own.
        self.duplicate_bike_ids = set()

        # Every bike_id we've ever recorded a box for, on any PRIOR frame
        # (updated in `record_box_history`, so the current frame's own
        # boxes don't count yet — see `_evaluate_line`'s first-seen-in-zone
        # check, which specifically needs to know "was this id observed
        # before now", not "is it present now"). Used to detect a
        # tracker_id whose very first-ever appearance is already inside
        # tripwire #2's trap corner — see module docstring.
        self.bike_ever_seen = set()

        # bike_ids we've already printed a "coasting gap exceeded"
        # warning for during their CURRENT missing-detection gap (see
        # apply_coasting) — cleared once the bike is detected again, so a
        # long gap doesn't spam one warning per frame.
        self._coast_expired_warned = set()

        # Give frame-selection a full window of recent boxes to pick the
        # sharpest one from.
        history_maxlen = (
            config.FRAME_SELECT_WINDOW_BEFORE + config.FRAME_SELECT_WINDOW_AFTER + 10
        )
        self.bike_box_history = defaultdict(lambda: deque(maxlen=history_maxlen))

        # --- Track-coasting bookkeeping (only used if callers still use
        # this class's own parse_detections/apply_coasting — see module
        # docstring's Phase 2 note: run_vision.py bypasses these two
        # methods entirely in favor of vision.detection.UnifiedDetector) ---
        self.bike_last_real_frame = {}
        self.bike_last_two_real = defaultdict(lambda: deque(maxlen=2))

    @staticmethod
    def _cross(line_start, line_end, point):
        """2D cross product of (line_end - line_start) x (point - line_start).
        Sign indicates which side of the infinite line through
        line_start->line_end the point falls on — used both to determine
        tripwire #2's "trap corner" side once at construction time, and
        to test an individual bike box against it every frame (see
        `_is_in_line2_trap_zone`)."""
        lx, ly = line_start
        ex, ey = line_end
        px, py = point
        return (ex - lx) * (py - ly) - (ey - ly) * (px - lx)

    def _is_in_line2_trap_zone(self, box):
        """Is this box already sitting on the trap-corner side of tripwire
        #2 (see module docstring)? Uses the box's center point rather than
        the 4-corner anchor scheme `sv.LineZone` itself uses internally —
        this check only needs a coarse "which side" answer, not LineZone's
        stricter all-corners-agree logic, since it's a one-time check on a
        brand-new tracker_id, not a per-frame side-transition detector."""
        if self.line_zone_2 is None or self._line2_trap_sign is None:
            return False
        bx1, by1, bx2, by2 = box
        center = ((bx1 + bx2) / 2, (by1 + by2) / 2)
        sign = self._cross(self.tripwire_2_start, self.tripwire_2_end, center)
        if sign == 0:
            return False
        return (sign > 0) == (self._line2_trap_sign > 0)

    def _find_duplicate_match(self, box, exclude_bike_id, box_by_id):
        """See module docstring's "IMPORTANT known gap #3". Returns the
        bike_id of an ALREADY-crossed bike whose CURRENT-frame box
        overlaps `box` by at least config.DUPLICATE_BIKE_IOA_THRESHOLD
        intersection-over-area, or None if there's no such match.

        Checked in both directions (`compute_ioa(box, other_box)` and
        `compute_ioa(other_box, box)`) and the max of the two is used,
        since the two tracker_ids' boxes for one physical bike are rarely
        the exact same size (e.g. a tighter bicycle-scored crop vs. a
        looser motorcycle-scored one) — IoA alone (rather than IoU) is
        deliberately lenient about that size mismatch, since a duplicate
        box that's tightly contained inside the other's footprint is
        still overwhelmingly likely to be the same physical bike."""
        best_id = None
        best_ioa = 0.0
        for other_id in self.crossed_tripwire_ids:
            if other_id == exclude_bike_id or other_id in self.duplicate_bike_ids:
                continue
            other_box = box_by_id.get(other_id)
            if other_box is None:
                continue
            ioa = max(compute_ioa(box, other_box), compute_ioa(other_box, box))
            if ioa > best_ioa:
                best_ioa = ioa
                best_id = other_id
        if best_id is not None and best_ioa >= 0.5:
            return best_id
        return None

    def parse_detections(self, results, drop_untracked_bikes=False):
        """Split a frame's YOLO track results into (box, track_id) lists
        for persons and bikes, via `sv.Detections.from_ultralytics` instead
        of manually unpacking `results[0].boxes`.

        NOTE (Phase 2): not used by run_vision.py — see module docstring.
        Kept for standalone use.

        `drop_untracked_bikes`: pass True for the bike-only, tracked
        `model.track()` results; leave False (default) for the untracked
        person-only `model.predict()` results. Guards against a real
        Ultralytics tracker gap: when BoT-SORT/ByteTrack's `.update()`
        activates ZERO tracks on a given frame, Ultralytics'
        `on_predict_postprocess_end` callback leaves that frame's raw,
        untouched detections in place instead of stamping them with track
        ids — `results[0].boxes.id` comes back None for the WHOLE frame.
        Without this guard, EVERY bike box present that frame — even one
        belonging to an otherwise long-established real track_id — got
        reported as bike_id=-1: drawn on screen ("Bike: -1") but excluded
        from every `bike_id != -1` check elsewhere, i.e. a real rider
        silently uncounted for that frame. Persons are NEVER tracked
        (tracker_id is None every frame by design for them), so this must
        stay off for the person call. Dropping rather than keeping the
        box as bid=-1 is deliberate: `apply_coasting` (called right after
        this) already synthesizes an extrapolated stand-in box for any
        bike_id missing from this frame's real detections, which is
        strictly better than a same-frame duplicate box carrying a bogus,
        uncounted -1 id."""
        persons, bikes = [], []

        detections = sv.Detections.from_ultralytics(results[0])
        if detections.class_id is None or len(detections) == 0:
            return persons, bikes

        if detections.tracker_id is None and drop_untracked_bikes:
            return persons, bikes

        tracker_ids = (
            detections.tracker_id
            if detections.tracker_id is not None
            else [-1] * len(detections)
        )

        for box, cls, tid in zip(detections.xyxy, detections.class_id, tracker_ids):
            tid_int = int(tid) if tid is not None else -1
            cls_int = int(cls)
            if cls_int == 0:
                persons.append((box, tid_int))
            elif cls_int in config.BIKE_CLASSES:
                bikes.append((box, tid_int))

        return persons, bikes

    def apply_coasting(self, bikes, frame_count):
        """Bridge short detection gaps for a bike_id via constant-velocity
        extrapolation. NOTE (Phase 2): not used by run_vision.py — see
        vision.detection.UnifiedDetector.apply_coasting, which serves the
        exact same purpose against the unified detector's output. Kept
        here for standalone use."""
        bikes = list(bikes)
        detected_bike_ids_this_frame = {bid for _, bid in bikes if bid != -1}

        for bike_box, bike_id in bikes:
            if bike_id == -1:
                continue
            self.bike_last_real_frame[bike_id] = frame_count
            self.bike_last_two_real[bike_id].append((frame_count, tuple(map(int, bike_box))))
            # Detected again — clear any stale warning from a prior gap so
            # a future gap on this same bike_id can warn again if needed.
            self._coast_expired_warned.discard(bike_id)

        for bike_id, last_frame in list(self.bike_last_real_frame.items()):
            if bike_id in detected_bike_ids_this_frame:
                continue
            gap = frame_count - last_frame
            if gap <= 0:
                continue
            if gap > config.BIKE_COAST_MAX_FRAMES:
                # This bike_id has been missing longer than coasting can
                # bridge — if it reappears now, it'll do so under a brand
                # new tracker_id (as far as the tracker/LineZone are
                # concerned), which is exactly the silent-miss scenario
                # described in the module docstring.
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

    def record_box_history(self, bike_id, frame_count, box):
        """Record this bike's position on every frame so frame-selection
        has a full window of candidate boxes, and mark this bike_id as
        having now been seen at least once — see `bike_ever_seen`/
        `_evaluate_line`'s first-seen-in-zone check. This is called AFTER
        both `evaluate_crossings`/`evaluate_crossings_2` for the current
        frame, so that check always sees "was this id observed on some
        PRIOR frame", never the current one."""
        if bike_id != -1:
            self.bike_box_history[bike_id].append((frame_count, box))
            self.bike_ever_seen.add(bike_id)

    def _evaluate_line(self, line_zone, line_id, bikes, frame_count):
        """Shared implementation behind `evaluate_crossings` /
        `evaluate_crossings_2` — feed this frame's full set of
        real+coasted bike boxes through the given `sv.LineZone` in a
        single batched call. LineZone needs to see each tracker_id's
        position on every frame (not just a frame where it happens to
        straddle the line) to build the per-side history it uses to
        detect a clean crossing, so this must be called every frame for
        every line, regardless of whether anything is actually near it.

        `crossed_tripwire_ids`/`bike_direction` are shared across BOTH
        lines (see module docstring) — a bike_id already confirmed via
        one line is never re-triggered by the other.

        `line_id` is `1` for the main vertical tripwire, `2` for the
        second angled one — see module docstring for why line 2's
        crossings are always forced to "wrong" rather than using
        crossed_in/crossed_out like line 1 does. For line 2 specifically,
        this also runs the supplemental first-seen-in-zone check (see
        module docstring's "IMPORTANT known gap #1" section) BEFORE
        consulting LineZone's own trigger — a bike_id whose first-ever
        observed frame already places it in tripwire #2's trap corner is
        flagged "wrong" immediately, since by definition there's no
        earlier "before" frame for LineZone to have detected a transition
        from.

        Before any of that, bike_ids already known to be a duplicate
        tracker_id for an already-counted physical bike (see
        `duplicate_bike_ids`) are dropped from consideration entirely, and
        any NOT-yet-crossed bike_id whose current box heavily overlaps an
        already-crossed bike_id's current box is newly flagged as a
        duplicate and dropped too — see module docstring's "IMPORTANT
        known gap #3" and `_find_duplicate_match`.

        Returns a list of (bike_id, direction) for any bike_id crossing
        for the first time this frame — direction is "correct" or "wrong".
        """
        real_bikes = [
            (box, bid) for box, bid in bikes
            if bid != -1 and bid not in self.duplicate_bike_ids
        ]
        if not real_bikes:
            return []

        box_by_id = {bid: box for box, bid in real_bikes}

        # --- Duplicate-track detection (same physical bike, two
        # tracker_ids) — see module docstring's "IMPORTANT known gap #3".
        # Must run BEFORE the trap-zone check and LineZone's own trigger
        # below, since both of those are exactly what would otherwise let
        # a duplicate bike_id get double-counted.
        newly_duplicate = set()
        for box, bike_id in real_bikes:
            if bike_id in self.crossed_tripwire_ids:
                continue
            match_id = self._find_duplicate_match(box, bike_id, box_by_id)
            if match_id is not None:
                newly_duplicate.add(bike_id)
                print(
                    f"[tripwire] bike_id {bike_id} box heavily overlaps already-"
                    f"counted bike_id {match_id}'s box as of frame {frame_count} "
                    f"(IOA >= 0.5) — treating as "
                    f"the same physical bike (see BIKE_CLASSES bicycle/motorcycle "
                    f"NMS ambiguity in config.py) and excluding this tracker_id from "
                    f"crossing counting."
                )
        if newly_duplicate:
            self.duplicate_bike_ids.update(newly_duplicate)
            real_bikes = [
                (box, bid) for box, bid in real_bikes if bid not in newly_duplicate
            ]
            if not real_bikes:
                return []

        newly_crossed = []

        if line_id == 2:
            for box, bike_id in real_bikes:
                if bike_id in self.crossed_tripwire_ids:
                    continue
                if bike_id in self.bike_ever_seen:
                    # Not this bike_id's first-ever appearance — if it was
                    # already in the trap zone on an earlier frame, this
                    # check would have already caught it then. Fall
                    # through to the normal LineZone trigger below for any
                    # genuine transition.
                    continue
                if self._is_in_line2_trap_zone(box):
                    self.crossed_tripwire_ids.add(bike_id)
                    self.bike_direction[bike_id] = "wrong"
                    newly_crossed.append((bike_id, "wrong"))

        xyxy = np.array([[float(c) for c in box] for box, _ in real_bikes])
        tracker_ids = np.array([bid for _, bid in real_bikes])
        detections = sv.Detections(xyxy=xyxy, tracker_id=tracker_ids)

        crossed_in, crossed_out = line_zone.trigger(detections)

        for i, (_, bike_id) in enumerate(real_bikes):
            if not (crossed_in[i] or crossed_out[i]):
                continue
            is_new_crossing = bike_id not in self.crossed_tripwire_ids
            self.crossed_tripwire_ids.add(bike_id)
            if is_new_crossing:
                if line_id == 2:
                    # Reaching tripwire #2 before ever crossing the main
                    # tripwire is itself the wrong-way signal — see module
                    # docstring. Unconditional "wrong" regardless of which
                    # direction the box actually crossed line 2's own
                    # start->end vector.
                    direction = "wrong"
                else:
                    direction = "correct" if crossed_in[i] else "wrong"
                self.bike_direction[bike_id] = direction
                newly_crossed.append((bike_id, direction))

        return newly_crossed

    def evaluate_crossings(self, bikes, frame_count):
        """Evaluate this frame's boxes against the main (vertical)
        tripwire. See `_evaluate_line` for the shared mechanics."""
        return self._evaluate_line(self.line_zone, 1, bikes, frame_count)

    def evaluate_crossings_2(self, bikes, frame_count):
        """Evaluate this frame's boxes against the second, angled tripwire
        (see module docstring) — a no-op returning [] if it wasn't
        configured (i.e. `tripwire_2_start`/`tripwire_2_end` weren't
        passed to `__init__`)."""
        if self.line_zone_2 is None:
            return []
        return self._evaluate_line(self.line_zone_2, 2, bikes, frame_count)
