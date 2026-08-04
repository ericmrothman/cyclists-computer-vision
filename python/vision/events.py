"""Crop/thumbnail selection, CSV event logging, and end-of-run
reconciliation.

`EventLogger` owns everything about turning a tripwire crossing into a
saved crop/thumbnail + a row in events.csv: the frame-selection window
logic (pick the sharpest nearby frame instead of always using the exact
crossing frame), the incremental (crash-resilient) CSV writer, and the
one-time end-of-run reconciliation pass that corrects `config.
EVENT_RECONCILABLE_FIELDS` (currently `phone_flag`/`phone_flag_prob`/
`phone_flag_source`/`clip_path`) on any row
whose in-memory record changed only AFTER that row was already written to
disk — see `reconcile_dirty_rows` below, which is careful to never touch
either a field outside that list or a row a human reviewer has already
finalized (`review_status == "reviewed"`).
"""

import csv
import os
import shutil
from datetime import datetime
from pathlib import Path

import cv2

from . import config
from .csv_io import ensure_fieldnames, write_rows_atomic
from .geometry import make_thumbnail, pad_and_clip_box


def reset_video_source_outputs(data_dir, video_stem):
    """Wipe every artifact a PRIOR run of this exact video produced, so a
    fresh (non-resumed) run starts from a clean slate instead of
    appending alongside stale rows/files a previous run left behind.

    Why this is needed (see 2026-07-26 double-count bug): `EventLogger`
    de-dupes on `event_id = f"{video_stem}_bike{track_id}"`
    (`_write_event_to_csv`'s `existing_event_ids` guard), which only
    makes re-running idempotent if track IDs stay identical across runs.
    Track IDs are reassigned fresh by the tracker every run and are NOT
    stable across runs — especially after a camera profile edit (see
    vision/camera_profile.py) reshuffles the tripwire geometry. Without
    this reset, re-processing the same video after a profile tweak left
    the SAME physical wrong-way bike logged twice: once under its old
    track_id/line name from the earlier run, once under a new track_id/
    line name from the new run — a silent double-count with no error or
    warning.

    Deliberately keyed on `video_source` (not track_id) since that's the
    one identifier that IS stable across re-runs of the same file. Only
    rows/files belonging to `video_stem` are touched — every other
    video's events/crops/clips/preview/debug-log are left completely
    untouched.

    Callers MUST only invoke this for a from-scratch run (`--start-frame
    0`), never when resuming a crashed run (`--start-frame N > 0`) — a
    resume's whole point is to preserve everything already written
    earlier in that SAME run; this function can't tell "stale prior run"
    apart from "earlier part of this same run" and would delete the
    latter too. See run_vision.py's call site for the actual gating.

    Returns the number of events.csv rows removed (0 if there was
    nothing to clear for this video_stem), purely for a friendly log
    line at the call site."""
    data_root = Path(data_dir)

    removed_rows = 0
    events_csv_path = data_root / "events.csv"
    if events_csv_path.exists():
        with open(events_csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        kept_rows = [row for row in rows if row.get("video_source") != video_stem]
        removed_rows = len(rows) - len(kept_rows)
        if removed_rows:
            write_rows_atomic(events_csv_path, config.CSV_FIELDNAMES, kept_rows)

    # Per-video artifact directories/files — crops+thumbs, evidence
    # clips, the live-preview JPEG, and the raw-detection diagnostic CSV
    # (see vision/clips.py, vision/preview.py, vision/debug_detections.py
    # for who normally owns writing each of these).
    for rel_dir in (Path("crops") / video_stem, Path("clips") / video_stem):
        target = data_root / rel_dir
        if target.exists():
            shutil.rmtree(target)

    preview_path = data_root / config.PREVIEW_DIRNAME / f"{video_stem}_latest.jpg"
    if preview_path.exists():
        preview_path.unlink()

    debug_detections_path = data_root / f"{video_stem}.debug_detections.csv"
    if debug_detections_path.exists():
        debug_detections_path.unlink()

    return removed_rows


# --- Review-state queries (docs/SPEC.md §2.7.3) -------------------------
# The ONE definition of "this crossing still needs a human", shared rather
# than re-spelled per caller. Two processes ask the question and would
# otherwise each hardcode the string: the review tool (to show how many rows
# are left in its own queue) and the batch launcher (to label its "N
# crossings to review" button, which has to work even when the review tool
# isn't running). Same reasoning as config.EVENT_EDITABLE_FIELDS being
# imported by both rather than redeclared.

def is_pending(row):
    """Does this events.csv row still need review? (§2.7.3)

    Compares against config.EVENT_REVIEW_STATUS_PENDING rather than testing
    `!= "reviewed"`, which is not the same thing: a blank or hand-edited
    status is neither, and treating "unrecognized" as "needs review" would
    quietly inflate the queue with rows the review tool itself won't serve
    (its own filter is an equality check too)."""
    return (row.get("review_status") or "") == config.EVENT_REVIEW_STATUS_PENDING


def count_pending_reviews(events_csv_path):
    """How many crossings in `events_csv_path` are still awaiting review.

    Returns `None` — NOT 0 — when the file doesn't exist, and that
    distinction is the point: "no events.csv yet" and "every row is
    reviewed" are different states that want different words in the UI
    ("Review crossings" vs "All crossings reviewed"). Collapsing them to 0
    would claim the work is finished before any of it has been done.

    Never raises on a malformed row; an unreadable status just isn't
    pending."""
    events_csv_path = Path(events_csv_path)
    if not events_csv_path.exists():
        return None
    with open(events_csv_path, "r", newline="") as f:
        return sum(1 for row in csv.DictReader(f) if is_pending(row))


class EventLogger:
    """Owns the CSV/records/crop state for one video's processing run."""


    def __init__(self, video_stem, fps, width, height, bike_box_history,
                 save_data=True, save_crops=True, save_thumbs=True, data_dir="data",
                 bike_type_classifier=None):
        self.video_stem = video_stem
        self.fps = fps
        self.width = width
        self.height = height
        # Reference to BikeTracker.bike_box_history (shared, not owned) —
        # frame-selection needs to look up exactly where a bike was on any
        # recent frame, not just the frame it crossed on.
        self.bike_box_history = bike_box_history

        self.save_data = save_data
        self.save_crops = save_crops
        self.save_thumbs = save_thumbs

        # Phase 6 inference integration (docs/SPEC.md §2.5.6): an
        # optional vision.bike_type_classifier.BikeTypeClassifier
        # instance, injected by the caller (run_vision.py) rather than
        # constructed here — same "caller owns the expensive model,
        # EventLogger just consults it" pattern as detection_model
        # already follows. None (the default, and every
        # existing call site/test that doesn't pass this) means "no
        # trained classifier available yet" — bike_type/bike_type_source
        # stay blank on every row, exactly today's pre-§2.5.6 behavior.
        self.bike_type_classifier = bike_type_classifier

        # NOTE: there is deliberately NO phone_classifier here anymore
        # (2026-07-31, docs/SPEC.md §2.4). Phone judgment moved out of
        # attach_clip into vision/phone_judgment.py's PhoneCrossingJudge,
        # which run_vision.py drains and feeds into
        # apply_phone_prediction below — this class only records the
        # judgment, it no longer produces it.

        self.crops_dir = None
        self.thumbs_dir = None
        self.events_csv_path = None

        # event_ids already present in events.csv (from this or prior
        # runs). event_id is deterministic (video_stem + bike_id), so
        # re-running the same video (including resuming a crashed run) no
        # longer creates duplicate rows in the CSV.
        self.existing_event_ids = set()
        # event_ids written to the CSV *during this run* — the subset of
        # existing_event_ids we're allowed to go back and correct (see
        # dirty_event_ids), since we know exactly what we wrote and why.
        self.written_event_ids = set()
        # bike_id -> event_id, for every event finalized (and written)
        # this run.
        self.event_id_by_bike_id = {}
        # event_ids that were written to CSV once, but whose in-memory
        # record (specifically phone_flag) changed afterward — e.g. a
        # phone was detected slightly after the crop-frame-selection
        # window already finalized and wrote that row. Reconciled in a
        # single end-of-run pass.
        self.dirty_event_ids = set()

        # One in-progress record per bike_id. Written to CSV immediately
        # once finalized (see _write_event_to_csv) rather than batched up
        # and written only at the very end — that way a crash partway
        # through a long video only loses events from *after* the last
        # successful write, not the entire run's worth of logged events.
        self.records = {}

        # Bikes that have crossed the tripwire but are still waiting on
        # their frame-selection window before the actual crop/thumbnail
        # gets saved. bike_id -> {"crossing_frame", "direction"}
        self.pending_crossings = {}

        # Recent raw frames, keyed by frame_count, so the frame-selection
        # logic can go back (or wait briefly forward) to grab whichever
        # frame near a crossing looked sharpest — bounded in size and
        # evicted every frame so memory doesn't grow unbounded over a
        # long video.
        self.frame_buffer = {}

        # Per-bike_id: was this bike phone-flagged at any point while its
        # center was within the crossing zone around the tripwire? Single
        # source of truth for both the on-screen "Phone Users" counter and
        # the CSV phone_flag field.
        self.phone_flag_during_crossing = {}

        # Phase 7 (docs/SPEC.md §2.4.1): bike_id -> (flag, prob, source) as
        # judged by phone_judgment.PhoneCrossingJudge. Kept separately from
        # phone_flag_during_crossing above because all THREE values have to
        # survive until the row is written, and a prediction can land before
        # the row exists (a clip whose capture window finishes before this
        # bike's crop-selection window does). Same "whichever happens first
        # picks it up" carry-over as clip_by_bike_id.
        self.phone_prediction_by_bike_id = {}

        # Phase 5/10 (docs/SPEC.md §2.7/§3): bike_id -> clip_path for the
        # one evidence clip generated for this bike's crossing (one clip
        # per crossing now, not one per flag_type — see clips.py's module
        # docstring). Consulted both by _finalize_pending_crossing (if the
        # clip arrived first) and by attach_clip itself (if the row was
        # already written — see that method's docstring).
        self.clip_by_bike_id = {}



        if save_data:
            data_root = Path(data_dir)
            self.events_csv_path = data_root / "events.csv"
            data_root.mkdir(parents=True, exist_ok=True)

            # Bring an events.csv written under an older schema up to the
            # current CSV_FIELDNAMES before anything appends to it. This has
            # to happen FIRST: _write_event_to_csv appends with a DictWriter
            # over config.CSV_FIELDNAMES and only writes a header when the
            # file doesn't exist, so appending to a stale header silently
            # misaligns every field after the first added column, for the
            # rest of the run. See ensure_fieldnames' docstring — this
            # project hit that failure twice before it was made automatic.
            added, removed = ensure_fieldnames(self.events_csv_path, config.CSV_FIELDNAMES)
            if added or removed:
                print(
                    f"Migrated {self.events_csv_path} to the current schema"
                    + (f" (+{', '.join(added)})" if added else "")
                    + (f" (-{', '.join(removed)})" if removed else "")
                )

            if self.events_csv_path.exists():
                with open(self.events_csv_path, "r", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if row.get("event_id"):
                            self.existing_event_ids.add(row["event_id"])

            if save_crops or save_thumbs:
                self.crops_dir = data_root / "crops" / video_stem
                self.crops_dir.mkdir(parents=True, exist_ok=True)
                if save_thumbs:
                    self.thumbs_dir = self.crops_dir / "thumbs"
                    self.thumbs_dir.mkdir(parents=True, exist_ok=True)

    # --- Frame buffer ---------------------------------------------------

    def add_frame(self, frame_count, frame):
        """Keep a short rolling buffer of raw frames so frame-selection
        can pick the sharpest frame near a crossing rather than always
        using the exact crossing frame. Evicts anything older than the
        window any pending crossing could still need."""
        self.frame_buffer[frame_count] = frame
        min_needed_frame = frame_count - (
            config.FRAME_SELECT_WINDOW_BEFORE + config.FRAME_SELECT_WINDOW_AFTER
        )
        for old_idx in list(self.frame_buffer.keys()):
            if old_idx < min_needed_frame:
                del self.frame_buffer[old_idx]

    # --- Crossing lifecycle ----------------------------------------------

    def maybe_queue_crossing(self, bike_id, frame_count, direction, claimed_by_line=""):
        """First-time crossing: queue the event for image capture. Rather
        than grabbing the crop right at this exact frame (which may be
        blurry, motion-blurred, or catch the bike partially
        occluded/at an awkward angle), we defer to finalize_pending_crossing,
        which picks the sharpest frame from a small window around this
        one.

        `claimed_by_line` (Phase 4, docs/SPEC.md §3/§6.1): name of the
        vision/triplines.py Tripline that claimed this bike_id — recorded
        straight through to events.csv. Defaults to "" so
        legacy call sites (which have no such concept).
        SupervisionBikeTracker) don't need to change."""
        if not self.save_data:
            return
        if bike_id in self.records or bike_id in self.pending_crossings:
            return
        self.pending_crossings[bike_id] = {
            "crossing_frame": frame_count,
            "direction": direction,
            "claimed_by_line": claimed_by_line,
        }


    def finalize_ready_crossings(self, frame_count):
        """Finalize any pending crossings whose frame-selection window has
        now fully elapsed — i.e. we've seen enough frames after the
        crossing to be confident we've picked the sharpest one available."""
        ready_bike_ids = [
            bid for bid, info in self.pending_crossings.items()
            if frame_count >= info["crossing_frame"] + config.FRAME_SELECT_WINDOW_AFTER
        ]
        for bid in ready_bike_ids:
            self._finalize_pending_crossing(bid)

    def finalize_all_remaining(self):
        """The video ended before some pending crossings' full
        frame-selection window could elapse (e.g. bike crossed in the
        last few frames) — finalize them now using whatever window we
        actually captured."""
        for bid in list(self.pending_crossings.keys()):
            self._finalize_pending_crossing(bid)

    def _select_best_crop_frame(self, bike_id, crossing_frame):
        """Look across this bike's recent box history for the sharpest
        frame within the capture window around the crossing (see
        FRAME_SELECT_WINDOW_*), rather than always using the exact frame
        where the bbox first touched the tripwire line — that frame can
        just as easily be motion-blurred or catch the bike at a bad angle.
        Sharpness is measured via Laplacian variance on the (unpadded)
        bike crop; higher = sharper/more in-focus."""
        lo = crossing_frame - config.FRAME_SELECT_WINDOW_BEFORE
        hi = crossing_frame + config.FRAME_SELECT_WINDOW_AFTER

        best_score = -1.0
        best_fidx, best_box = None, None

        for fidx, box in self.bike_box_history[bike_id]:
            if fidx < lo or fidx > hi or fidx not in self.frame_buffer:
                continue
            bx1, by1, bx2, by2 = box
            if bx2 <= bx1 or by2 <= by1:
                continue
            crop = self.frame_buffer[fidx][by1:by2, bx1:bx2]
            if crop.shape[0] == 0 or crop.shape[1] == 0:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            if sharpness > best_score:
                best_score = sharpness
                best_fidx, best_box = fidx, box

        if best_fidx is None:
            return None, None, None
        return best_fidx, best_box, self.frame_buffer[best_fidx]

    def _finalize_pending_crossing(self, bike_id):
        """Called once a pending crossing's frame-selection window has
        elapsed (or the video ended early) — picks the best available
        frame, saves the crop/thumbnail from it, runs the bike-type
        classifier (if one is wired in) on that same crop, writes the CSV
        record immediately, and keeps the in-memory record around in case
        phone_flag still needs correcting later (see dirty_event_ids)."""
        info = self.pending_crossings.pop(bike_id)
        crossing_frame = info["crossing_frame"]
        direction = info["direction"]
        claimed_by_line = info.get("claimed_by_line", "")


        best_fidx, best_box, best_frame = self._select_best_crop_frame(bike_id, crossing_frame)

        crop_path = ""
        thumb_path = ""
        bike_type = ""
        bike_type_source = ""

        # Phase 7 (§2.4.1): blank unless the phone classifier already judged
        # this bike (see phone_prediction_by_bike_id's comment). A blank
        # source is meaningful, not merely absent — it's what distinguishes
        # "no model has looked at this crossing" from "a model looked and
        # said no", given phone_flag defaults to False either way.
        _prediction = self.phone_prediction_by_bike_id.get(bike_id)
        phone_flag_prob = _prediction[1] if _prediction else ""
        phone_flag_source = _prediction[2] if _prediction else ""
        phone_flag_pred = _prediction[0] if _prediction else ""

        # Also compute bike_crop when a classifier is wired in even if
        # save_crops/save_thumbs are both off (e.g. a --no-save-crops
        # diagnostic run) — the classifier needs the same in-memory crop
        # either way, it just doesn't need it written to disk.
        if best_frame is not None and (
            self.save_crops or self.save_thumbs or self.bike_type_classifier is not None
        ):
            bx1, by1, bx2, by2 = best_box
            cx1, cy1, cx2, cy2 = pad_and_clip_box((bx1, by1, bx2, by2), self.width, self.height)
            bike_crop = best_frame[cy1:cy2, cx1:cx2]

            if bike_crop.shape[0] > 0 and bike_crop.shape[1] > 0:
                filename = f"bike_{bike_id}_f{best_fidx}.jpg"

                if self.save_crops and self.crops_dir is not None:
                    full_path = self.crops_dir / filename
                    cv2.imwrite(str(full_path), bike_crop)
                    crop_path = str(full_path)

                if self.save_thumbs and self.thumbs_dir is not None:
                    thumb_path_obj = self.thumbs_dir / filename
                    cv2.imwrite(str(thumb_path_obj), make_thumbnail(bike_crop))
                    thumb_path = str(thumb_path_obj)

                # Phase 6 inference integration (docs/SPEC.md §2.5.6):
                # the algorithm's own prefilled bike_type guess, from
                # whichever trained classifier version run_vision.py
                # loaded (None if none exists yet — see
                # vision/bike_type_classifier.py's module docstring for
                # why this never raises even on a bad/missing model).
                # The review tool (tools/review_tool/app.py) overwrites
                # this in place with the reviewer's confirmation/
                # correction, same as direction/phone_flag.
                if self.bike_type_classifier is not None:
                    bike_type, bike_type_source = self.bike_type_classifier.predict(bike_crop)

        record = {
            "event_id": f"{self.video_stem}_bike{bike_id}",
            "video_source": self.video_stem,
            "track_id": bike_id,
            "crossed_frame": crossing_frame,
            "crossed_time_sec": round(crossing_frame / self.fps, 2) if self.fps else "",
            "direction": direction,
            "claimed_by_line": claimed_by_line,
            # Carry over any phone judgment already made for this bike, so
            # the record doesn't start out of sync with
            # phone_flag_during_crossing/phone_prediction_by_bike_id. Usually
            # there is none yet — the classifier needs the evidence clip,
            # which normally finishes after this row does (§2.4.1), and
            # apply_phone_prediction + reconcile_dirty_rows handle that
            # ordinary case. This carry-over is for the reverse order: a
            # short clip that finished first.
            "phone_flag": self.phone_flag_during_crossing.get(bike_id, False),
            "phone_flag_prob": phone_flag_prob,
            "phone_flag_source": phone_flag_source,
            # The classifier's guess, preserved for §5.3 — same rationale as
            # bike_type_pred below. Blank rather than False when no model
            # judged this crossing, so an absent prediction never reads as a
            # confident negative in the cross-check (the same distinction
            # phone_flag_source carries).
            "phone_flag_pred": phone_flag_pred,
            "crop_path": crop_path,
            "thumb_path": thumb_path,
            # Phase 5/10 (docs/SPEC.md §2.7/§3): if a clip was already
            # attached (via attach_clip) BEFORE this crossing finalized —
            # its capture window can still finish faster than this bike's
            # own frame-selection window does — pick it up now rather
            # than starting this row out of sync with clip_by_bike_id
            # (mirrors the phone_flag carry-over immediately above).
            "clip_path": self.clip_by_bike_id.get(bike_id, ""),
            # EVERY crossing is reviewed now (2026-07-25 redesign) — this
            # row always starts "pending" regardless of whether its clip
            # has finished encoding yet; there is no "n/a"/unflagged case
            # anymore. direction/phone_flag/bike_type above are the
            # ALGORITHM's prefilled guess; the review tool corrects them
            # in place and flips this to "reviewed".
            "review_status": "pending",
            "reviewed_by": "",
            "reviewed_at": "",
            "bike_type": bike_type,
            "bike_type_source": bike_type_source,
            # The algorithm's guess, preserved (docs/SPEC.md §5.3). Identical
            # to bike_type at this instant — they diverge only if a reviewer
            # corrects the row, at which point bike_type becomes the human's
            # answer and this stays the model's. That pair is what §5.3's
            # reviewed-slice cross-check reads; before this column existed the
            # guess was overwritten and the comparison was uncomputable.
            "bike_type_pred": bike_type,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        self.records[bike_id] = record
        self.event_id_by_bike_id[bike_id] = record["event_id"]
        self._write_event_to_csv(record)


    def _write_event_to_csv(self, record):
        """Append a single finalized event row to events.csv right away,
        flushing to disk immediately. This is the crash-resilience
        mechanism: at any point in time, events.csv on disk reflects every
        event finalized so far, not just whatever happened to be in
        memory when the process was cleanly shut down."""
        if not self.save_data or self.events_csv_path is None:
            return
        if record["event_id"] in self.existing_event_ids:
            # Already logged — either earlier in this run (shouldn't
            # happen) or by a prior run of this same video.
            return

        file_exists = self.events_csv_path.exists()
        with open(self.events_csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=config.CSV_FIELDNAMES)
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)
            f.flush()
            os.fsync(f.fileno())

        self.existing_event_ids.add(record["event_id"])
        self.written_event_ids.add(record["event_id"])
        print(f"Logged event {record['event_id']} to {self.events_csv_path}")

    # --- Phone-flag bookkeeping -----------------------------------------

    def apply_phone_prediction(self, bike_id, flag, prob, source):
        """Record the trained classifier's judgment of one crossing
        (docs/SPEC.md §2.4.1 inference integration) — `phone_flag` plus the
        `phone_flag_prob`/`phone_flag_source` that make it traceable (§6.1).

        Replaced the old `flag_phone_usage` on 2026-07-29. That method
        existed for the removed pose heuristic's per-frame loop, which
        could only ever assert "phone seen" (it had no way to express a
        confident negative and no probability to report). This one takes a
        real prediction, so it sets all three columns together and can set
        `phone_flag` False as a genuine judgment rather than a default. The
        write-then-reconcile mechanism underneath is unchanged — that's the
        part `flag_phone_usage` was kept around for.

        A `flag` of `None` means the judge declined to judge (no usable
        crops in the window, model failed to load — see
        `PhoneCrossingJudge._judge`) and is a no-op here: the row keeps
        its default `False` with a BLANK source, which is exactly how a
        reader tells "nothing ran" apart from "a model looked and said
        no".

        If the event row was already written to disk — either earlier THIS
        run, or by a PRIOR run of this same video (its event_id was already
        in events.csv when this run started, loaded into
        `existing_event_ids` at `__init__`) — it's marked dirty so
        `reconcile_dirty_rows` corrects it afterward. This is the normal
        path, not an edge case: the judgment waits out the crossing
        window (config.PHONE_JUDGE_WINDOW_AFTER_SEC, ~a second of frames
        — see vision/phone_judgment.py), which is longer than the
        crop-selection window (config.FRAME_SELECT_WINDOW_AFTER, a
        handful of frames) that finalizes and writes the row.

        NOTE (carried over from `flag_phone_usage`, still load-bearing):
        the dirty check is against `existing_event_ids`, not
        `written_event_ids`. An earlier version checked only this run's own
        writes, so re-running an already-logged video computed the new
        value in memory while the STALE row on disk from the prior run was
        never touched — `reconcile_dirty_rows` had nothing telling it that
        row needed correcting. `existing_event_ids` is populated both from
        disk at startup AND from this run's writes, covering both cases in
        one condition.
        """
        if flag is None:
            return

        self.phone_flag_during_crossing[bike_id] = bool(flag)
        self.phone_prediction_by_bike_id[bike_id] = (bool(flag), prob, source)
        if bike_id in self.records:
            self.records[bike_id]["phone_flag"] = bool(flag)
            self.records[bike_id]["phone_flag_prob"] = prob
            self.records[bike_id]["phone_flag_source"] = source
            # phone_flag is what a reviewer may later correct; phone_flag_pred
            # keeps what the model said, for §5.3's cross-check.
            self.records[bike_id]["phone_flag_pred"] = bool(flag)
            event_id = self.event_id_by_bike_id.get(bike_id)
            if event_id in self.existing_event_ids:
                self.dirty_event_ids.add(event_id)


    def is_phone_flagged(self, bike_id):
        return self.phone_flag_during_crossing.get(bike_id, False)

    # --- Evidence-clip attachment (Phase 5/10, docs/SPEC.md §2.7/§3) -----

    def attach_clip(self, bike_id, clip_path):
        """Record that this bike's one evidence clip (vision/clips.py) is
        ready. Called well after this bike's events.csv row may already
        have been finalized — a clip's capture window (several seconds
        after the trigger frame) is longer than the crop frame-selection
        window that finalizes a crossing's row
        (config.FRAME_SELECT_WINDOW_AFTER, a handful of frames) — so this
        uses the exact same dirty-row reconciliation pattern as
        flag_phone_usage/phone_flag_during_crossing above.

        One clip per bike now (2026-07-25 redesign — see clips.py's
        module docstring), so there's no cross-flag-type priority to
        adjudicate anymore: this is a straight assignment."""
        if not self.save_data:
            return

        self.clip_by_bike_id[bike_id] = clip_path

        if bike_id in self.records:
            self.records[bike_id]["clip_path"] = clip_path
            event_id = self.event_id_by_bike_id.get(bike_id)
            if event_id in self.existing_event_ids:
                self.dirty_event_ids.add(event_id)

        # NOTE: the phone classifier used to run right here (the clip
        # existing on disk was its precondition). As of 2026-07-31
        # (docs/SPEC.md §2.4) it doesn't — judgment happens at the
        # crossing itself, from the live frame buffer, via
        # vision/phone_judgment.py. The clip is purely a human-review
        # artifact now, and this method is purely clip_path bookkeeping.
        # If the row hasn't finalized yet, clip_by_bike_id alone is
        # enough; whichever happens first (a finalize consulting
        # clip_by_bike_id, or never) picks it up correctly.


    # --- End of run -------------------------------------------------------

    def reconcile_dirty_rows(self):
        """One-time reconciliation pass: correct
        `config.EVENT_RECONCILABLE_FIELDS` (currently `phone_flag`/
        `phone_flag_prob`/`phone_flag_source`/`clip_path`) on any row whose
        in-memory record changed (the phone classifier judged the crossing,
        or an evidence clip attached — see
        apply_phone_prediction/attach_clip) *after* it was already written
        to disk (see dirty_event_ids).

        This is the ordinary path for the phone columns, not a rare
        correction: judging phone use requires the evidence clip, whose
        capture window is longer than the crop-frame-selection window that
        finalizes the row (§2.4.1), so essentially every phone prediction
        lands here.

        Deliberately narrow in two ways, both load-bearing:

        1. Only ever copies `EVENT_RECONCILABLE_FIELDS` from the
           in-memory record — never the whole row. The in-memory record
           has no idea whether a human has since reviewed this row and
           corrected `direction`/`bike_type`, or what `reviewed_by`/
           `reviewed_at`/`review_status` a reviewer stamped onto it (the
           review tool writes those directly to disk; EventLogger never
           sees them at all) — copying every CSV_FIELDNAMES column back
           over the disk row, as a previous version of this method did,
           would silently overwrite all of that with this run's stale/
           blank in-memory values.
        2. Skips any row whose review_status is already "reviewed" on
           disk, full stop — a human has already finalized that row, and
           the pipeline must never touch it again, even just to correct
           phone_flag/clip_path. (In practice a reviewed row is unlikely
           to still be dirty — reviewing happens well after a run
           finishes — but this is the difference between "unlikely" and
           "structurally impossible," and it's cheap to guarantee.)

        Everything else was already written incrementally as it happened,
        so this only ever touches a handful of rows, not the whole file —
        and the rewrite itself goes through write_rows_atomic so a crash
        mid-write can't corrupt the whole CSV either (see vision/csv_io.py)."""
        if not (self.save_data and self.dirty_event_ids and self.events_csv_path is not None
                and self.events_csv_path.exists()):
            return

        with open(self.events_csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        bike_id_by_event_id = {v: k for k, v in self.event_id_by_bike_id.items()}

        corrected = 0
        skipped_reviewed = 0
        for row in rows:
            event_id = row.get("event_id")
            if event_id not in self.dirty_event_ids:
                continue
            if row.get("review_status") == "reviewed":
                # A human already finalized this row — never let the
                # pipeline's own reconciliation pass touch it, even just
                # to correct phone_flag/clip_path.
                skipped_reviewed += 1
                continue
            bike_id = bike_id_by_event_id.get(event_id)
            record = self.records.get(bike_id) if bike_id is not None else None
            if record is None:
                continue
            for field in config.EVENT_RECONCILABLE_FIELDS:
                if field in record:
                    row[field] = record[field]
            corrected += 1

        write_rows_atomic(self.events_csv_path, config.CSV_FIELDNAMES, rows)

        print(
            f"Reconciled {corrected} event row(s) whose phone_flag/clip attachment "
            f"changed after they were first logged"
            + (f" ({skipped_reviewed} already-reviewed row(s) left untouched)." if skipped_reviewed else ".")
        )
