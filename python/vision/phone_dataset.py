"""Phone-use training dataset builder — Phase 7 (docs/SPEC.md §2.4.1).

Same four-piece shape as the bike-type builder (`vision/dataset.py`), and
deliberately the same separation: every decision (which rows count, which
frames to pull, how the split falls) is pure and testable in memory, and
exactly one function touches video files. Read that module first — this one
is its sibling, not a variation on it.

**What makes this builder different from bike-type's, and why.**

1. **The label source is the same, the media isn't.** Bike-type trains on
   the single still crop already on disk per crossing (`crop_path`). Phone
   use is a *momentary behavior*, so one still is often ambiguous — a hand
   near the face might be holding a phone, scratching an ear, or shielding
   from sun. This builder samples multiple frames out of each crossing's
   evidence CLIP (`clip_path`, vision/clips.py) instead. Clips are already
   cropped to the rider's bike box and written at source fps, so an
   extracted frame is directly usable as a training image with no further
   cropping.

2. **Positives are anchored; negatives are not.** Which frames get pulled
   matters enormously here: a clip may show the phone clearly for a
   fraction of its length, so sampling blindly across a positive clip would
   label "nothing visible" frames as phone use — exactly the label noise
   the §2.4 redesign exists to eliminate. So positives sample only from
   short windows around the timestamps a reviewer DELIBERATELY marked
   (`phone_evidence_times`, §2.7.3). Negatives need no marking at all: any
   frame of a rider not using a phone is a valid negative.

   **Both are additionally confined to the CROSSING WINDOW** (2026-07-31,
   §2.4): `phone_flag` means *using a phone at the moment of crossing* — a
   rider who stops to phone before/after the line is acceptable behavior —
   and inference (vision/phone_judgment.py) only ever looks at
   `PHONE_JUDGE_WINDOW_BEFORE/AFTER_SEC` around the crossing frame. So
   this builder (a) drops reviewer marks outside that window (a positive
   whose EVERY mark is outside it is excluded outright — under the
   at-crossing policy it isn't a positive, but it also isn't a safe
   negative, so it contributes nothing), and (b) restricts the negatives'
   free-sampling to the same window, keeping the rider
   distance/angle/size distribution the model trains on matched to the
   one it will be judged on. Cost measured on the first labelled dataset:
   2 of 34 positive crossings excluded at ±1.0s.

3. **The split is grouped by crossing, and that's a correctness property,
   not a nicety.** Frames from one crossing are near-duplicates of each
   other — same rider, same clothing, same background, frames apart. Split
   them across train and val and the model can score well on validation by
   recognizing the RIDER rather than the behavior, which makes val
   precision/recall fiction — and those are the numbers §6.2's promotion
   gate trusts to decide whether a new version regressed. This builder
   splits at the ROW level and generates frames per row afterward, so every
   frame of a crossing lands on one side by construction. Never refactor
   this to split the flat frame list.

4. **The imbalance is structural, so it's capped here and weighted there.**
   Most crossings aren't phone use, so negatives outnumber positives by a
   lot. Left alone, that's extreme enough to make class weighting unstable
   on its own. The builder subsamples negative crossings down to
   `PHONE_MAX_NEGATIVE_FRAME_RATIO` and REPORTS what it dropped; the
   training script (§2.4.1, next slice) still applies class weighting on
   top. Two halves of one fix.
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

from . import config

# Matches the review tool's separator for events.csv's phone_evidence_times
# cell (tools/review_tool/app.py's _EVIDENCE_TIME_SEP) — the one place on
# the READ side that needs to know the storage format.
_EVIDENCE_TIME_SEP = ";"


def parse_evidence_times(raw):
    """Parse a `phone_evidence_times` cell into a sorted list of floats.

    Tolerant by design: blanks, stray whitespace, and unparseable or
    negative entries are dropped rather than raising, so one hand-edited
    row can't abort a whole dataset build. A cell that yields nothing
    usable returns `[]`, which callers treat the same as an empty cell."""
    if raw is None or str(raw).strip() == "":
        return []
    times = []
    for part in str(raw).split(_EVIDENCE_TIME_SEP):
        part = part.strip()
        if not part:
            continue
        try:
            seconds = float(part)
        except ValueError:
            continue
        if seconds != seconds or seconds < 0:  # NaN or negative
            continue
        times.append(seconds)
    return sorted(times)


def crossing_offset_in_clip(crossed_time_sec):
    """Where (in CLIP seconds) the crossing moment sits inside its
    evidence clip.

    Nominally `CLIP_SECONDS_BEFORE` — the clip spans that long before the
    crossing — EXCEPT for a crossing within the video's first seconds,
    where the before-window is truncated at 0 and the crossing sits
    earlier in the clip: a crossing 2.1s into the video starts its clip at
    video time 0, putting the crossing at clip time 2.1. `min()` resolves
    exactly that case. (End truncation doesn't move the offset, and
    mid-window frame gaps compress clip time only slightly; the
    half-window slack in `filter_marks_to_crossing_window` absorbs that.)

    Returns the nominal offset when `crossed_time_sec` is unparseable —
    a hand-edited row shouldn't lose its marks over bad bookkeeping."""
    try:
        crossed = float(crossed_time_sec)
    except (TypeError, ValueError):
        return float(config.CLIP_SECONDS_BEFORE)
    if crossed != crossed or crossed < 0:  # NaN or negative
        return float(config.CLIP_SECONDS_BEFORE)
    return min(float(config.CLIP_SECONDS_BEFORE), crossed)


def crossing_window_in_clip(crossed_time_sec, clip_duration_sec=None):
    """The judgment window (§2.4) in CLIP seconds: `(lo, hi)` spanning
    `PHONE_JUDGE_WINDOW_BEFORE/AFTER_SEC` around the crossing offset,
    clamped to the clip's real bounds when a duration is known. This is
    the training-side mirror of the frame window
    `PhoneCrossingJudge._judge` gathers at inference."""
    center = crossing_offset_in_clip(crossed_time_sec)
    lo = max(0.0, center - config.PHONE_JUDGE_WINDOW_BEFORE_SEC)
    hi = center + config.PHONE_JUDGE_WINDOW_AFTER_SEC
    if clip_duration_sec is not None:
        hi = min(hi, clip_duration_sec)
    return lo, hi


def filter_marks_to_crossing_window(marks, crossed_time_sec):
    """Split a positive row's reviewer marks into (kept, dropped) against
    the crossing window — the at-the-crossing policy's training half.

    A mark just past the window edge still describes behavior visible AT
    the line (the reviewer marks the clearest moment, which may sit a
    beat after the crossing itself), so the window is slackened by half a
    sample window (`PHONE_EVIDENCE_WINDOW_SEC / 2`) on each side; that
    slack also absorbs the small clip-time compression that mid-window
    frame gaps cause. Marks beyond that are the policy's target: phone
    use that happened well away from the crossing."""
    lo, hi = crossing_window_in_clip(crossed_time_sec)
    slack = config.PHONE_EVIDENCE_WINDOW_SEC / 2.0
    lo, hi = lo - slack, hi + slack
    kept = [m for m in marks if lo <= m <= hi]
    dropped = [m for m in marks if not (lo <= m <= hi)]
    return kept, dropped


def read_reviewed_phone_rows(events_csv_path):
    """Read `events_csv_path` and return `(rows, skipped)`:

    - `rows`: one `{"event_id", "video_source", "clip_path", "label",
      "marks"}` dict per row usable as a labeled phone-use example, where
      `label` is `"true"`/`"false"` and `marks` is the (possibly empty for
      negatives) list of reviewer-marked anchor timestamps.
    - `skipped`: counts explaining every row that was NOT included, so the
      CLI can give a full accounting rather than silently filtering.

    Returns empty results rather than raising if the CSV doesn't exist —
    a normal state before the first batch run.

    The `positive_without_marks` skip category is the interesting one: it's
    a reviewer-confirmed `phone_flag=True` row carrying no anchor. That
    should only happen via the review tool's unplayable-clip escape hatch
    (§2.7.3) — the row is a legitimate phone-use observation and still
    counts in any reviewed-slice metric, it just can't contribute training
    frames, because without an anchor there's no way to know which frames
    actually show the phone.

    Two counters serve the at-the-crossing policy (§2.4, module docstring
    point 2): `positive_all_marks_outside_window` counts ROWS whose every
    mark fell outside the crossing window (excluded outright — under the
    policy they're not positives, and converting an old-policy True label
    into a negative would be label noise), and `marks_outside_window`
    counts individual dropped MARKS — the one entry here that isn't a row
    count, kept alongside anyway so the CLI reports the full accounting
    in one place."""
    events_csv_path = Path(events_csv_path)
    skipped = {
        "unreviewed": 0,
        "blank_phone_flag": 0,
        "missing_clip": 0,
        "positive_without_marks": 0,
        "positive_all_marks_outside_window": 0,
        "marks_outside_window": 0,
    }
    rows = []

    if not events_csv_path.exists():
        return rows, skipped

    with open(events_csv_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("review_status") != "reviewed":
                skipped["unreviewed"] += 1
                continue

            flag = (row.get("phone_flag") or "").strip().lower()
            if flag not in ("true", "false"):
                # Blank, or some hand-edited value nobody can interpret as
                # a label. A reviewed row should always have one of the
                # two, but defend against it rather than guessing.
                skipped["blank_phone_flag"] += 1
                continue

            clip_path = row.get("clip_path") or ""
            if not clip_path or not Path(clip_path).exists():
                skipped["missing_clip"] += 1
                continue

            crossed_time_sec = row.get("crossed_time_sec", "")

            marks = parse_evidence_times(row.get("phone_evidence_times"))
            if flag == "true" and not marks:
                skipped["positive_without_marks"] += 1
                continue
            if flag == "true":
                # At-the-crossing policy (§2.4): marks well away from the
                # crossing describe behavior the pipeline deliberately
                # does not judge (a rider stopping to phone), so they
                # can't anchor training frames.
                marks, dropped = filter_marks_to_crossing_window(marks, crossed_time_sec)
                skipped["marks_outside_window"] += len(dropped)
                if not marks:
                    skipped["positive_all_marks_outside_window"] += 1
                    continue

            rows.append({
                "event_id": row.get("event_id", ""),
                "video_source": row.get("video_source", ""),
                "clip_path": clip_path,
                "label": flag,
                # Negatives carry no marks and don't need any — they
                # sample the crossing window directly (see
                # plan_frame_times), which is what crossed_time_sec below
                # anchors.
                "marks": marks if flag == "true" else [],
                "crossed_time_sec": crossed_time_sec,
            })

    return rows, skipped


def plan_frame_times(row, clip_duration_sec, frames_per_mark=None,
                     negative_frames=None, max_frames=None):
    """Which clip timestamps (seconds) to sample for one row — pure, so the
    whole frame-selection policy is testable without a single video file.

    Positives sample evenly inside a `PHONE_EVIDENCE_WINDOW_SEC`-wide
    window centered on each mark, clamped to the clip's real bounds (a mark
    near either end yields a lopsided but still valid window rather than
    negative timestamps). Negatives sample evenly across the CROSSING
    window (`crossing_window_in_clip`, anchored by the row's
    `crossed_time_sec` — §2.4's at-the-crossing policy, and what keeps
    negative frames looking like the frames inference actually judges),
    inset half an interval from each end — the first and last frames of a
    window are the most likely to be partial or artifact-laden, and
    nothing about a negative requires hitting the exact boundary. A row
    with no `crossed_time_sec` key at all (older callers, hand-built
    test rows) falls back to free-sampling the whole clip, the
    pre-2026-07-31 behavior.

    Returns a sorted, de-duplicated list capped at `max_frames`. Dedup
    matters for multi-mark positives: `api_save` already collapses marks
    closer than one window (§2.7.3), but a clamped window at a clip edge
    can still overlap another, and the same timestamp sampled twice is a
    literally identical training image."""
    frames_per_mark = config.PHONE_FRAMES_PER_MARK if frames_per_mark is None else frames_per_mark
    negative_frames = (
        config.PHONE_NEGATIVE_FRAMES_PER_CLIP if negative_frames is None else negative_frames
    )
    max_frames = config.PHONE_MAX_FRAMES_PER_CROSSING if max_frames is None else max_frames

    if clip_duration_sec <= 0:
        return []

    times = []

    if row["label"] == "true":
        half = config.PHONE_EVIDENCE_WINDOW_SEC / 2.0
        for mark in row["marks"]:
            lo = max(0.0, mark - half)
            hi = min(clip_duration_sec, mark + half)
            if hi <= lo:
                # Mark sits outside the clip entirely (a hand-edited row,
                # or a clip re-encoded shorter since review). Fall back to
                # the mark itself if it's in bounds at all, else skip it.
                if 0 <= mark <= clip_duration_sec:
                    times.append(mark)
                continue
            times.extend(_evenly_spaced(lo, hi, frames_per_mark))
    else:
        if "crossed_time_sec" in row:
            lo, hi = crossing_window_in_clip(
                row["crossed_time_sec"], clip_duration_sec=clip_duration_sec,
            )
        else:
            lo, hi = 0.0, clip_duration_sec
        times.extend(_evenly_spaced(lo, hi, negative_frames, inset=True))

    # Round before dedup: two timestamps a microsecond apart resolve to the
    # same decoded frame anyway, so treating them as distinct would just
    # smuggle a duplicate image past the cap.
    deduped = sorted({round(t, 3) for t in times})
    return deduped[:max_frames]


def _evenly_spaced(lo, hi, count, inset=False):
    """`count` points spanning [lo, hi]. With `inset`, points sit half an
    interval in from each end (the negatives case — avoids the first/last
    encoded frame); without it, points include both endpoints (the
    positives case — the window edges are as valid as its middle)."""
    if count <= 0 or hi <= lo:
        return []
    if count == 1:
        return [(lo + hi) / 2.0]
    span = hi - lo
    if inset:
        step = span / count
        return [lo + step * (i + 0.5) for i in range(count)]
    step = span / (count - 1)
    return [lo + step * i for i in range(count)]


def build_dataset_plan(events_csv_path, min_positives=None, val_ratio=None,
                       seed=None, max_negative_ratio=None):
    """The entrypoint callers need: reads reviewed rows, applies the
    positive-examples floor, caps the negative:positive imbalance, and
    produces a train/val split grouped by crossing — all in memory, no
    filesystem writes and no video decoding (see `materialize_dataset`).

    Returns a dict with:

    - `splits`: `{"true"/"false": {"train": [row, ...], "val": [row, ...]}}`
      — ROWS, not frames. Frames are generated per row at materialize time,
      which is what keeps every frame of a crossing on one side of the
      split (see this module's docstring, point 3).
    - `counts`: `{label: n_rows}` before the negative cap.
    - `insufficient`: `{"true": n}` if positives are below the floor —
      the one blocking condition, since a classifier can't be trained on
      the rare class without examples of it.
    - `dropped_negatives`: how many negative crossings the ratio cap
      removed, so the CLI can report it rather than silently truncating.
    - `estimated_frames`: `{label: n}` — a planning estimate assuming every
      sampled frame survives the quality gate. The real counts come back
      from `materialize_dataset`; this exists so `--dry-run` can say
      something useful about dataset size.
    - `skipped_rows`, `min_positives`, `max_negative_ratio`: passed through
      for reporting.

    Deterministic for a given `seed` and an unchanged events.csv — the same
    inputs always produce the same split, which is what makes "dataset
    version v{N}" a meaningful citation in a training run's metrics."""
    min_positives = config.PHONE_MIN_POSITIVE_EXAMPLES if min_positives is None else min_positives
    val_ratio = config.PHONE_VAL_RATIO if val_ratio is None else val_ratio
    seed = config.PHONE_SPLIT_SEED if seed is None else seed
    max_negative_ratio = (
        config.PHONE_MAX_NEGATIVE_FRAME_RATIO if max_negative_ratio is None else max_negative_ratio
    )

    rows, skipped_rows = read_reviewed_phone_rows(events_csv_path)

    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)

    # Sort by event_id before any shuffling: DictReader order follows
    # however events.csv happens to be ordered on disk, and reconciliation
    # can rewrite that. Sorting first makes the seeded shuffle reproducible
    # against the same SET of rows regardless of their file order.
    positives = sorted(by_label.get("true", []), key=lambda r: r["event_id"])
    negatives = sorted(by_label.get("false", []), key=lambda r: r["event_id"])
    counts = {"true": len(positives), "false": len(negatives)}

    insufficient = {}
    if len(positives) < min_positives:
        insufficient["true"] = len(positives)

    rng = random.Random(seed)

    # --- Negative cap, in FRAMES rather than rows ---
    # A positive contributes frames per mark and a negative a flat count,
    # so row counts alone don't describe the imbalance the classifier
    # actually sees. Estimate frames per side, then drop whole negative
    # CROSSINGS (never part of one — that would re-break the grouping) until
    # the frame ratio holds.
    positive_frames = sum(_estimated_frames_for_row(row) for row in positives)
    dropped_negatives = 0
    if positives and negatives and max_negative_ratio > 0:
        per_negative = max(1, _estimated_frames_for_row(negatives[0]))
        allowed_negative_frames = positive_frames * max_negative_ratio
        allowed_rows = int(allowed_negative_frames // per_negative)
        if 0 < allowed_rows < len(negatives):
            kept = list(negatives)
            rng.shuffle(kept)
            dropped_negatives = len(negatives) - allowed_rows
            negatives = sorted(kept[:allowed_rows], key=lambda r: r["event_id"])

    splits = {}
    estimated_frames = {}
    # Fixed label order (not dict order) so the RNG is consumed identically
    # every run regardless of which labels are present.
    for label, class_rows in (("true", positives), ("false", negatives)):
        if not class_rows or insufficient:
            continue
        shuffled = list(class_rows)
        rng.shuffle(shuffled)
        # At least one crossing held out, so a val set is never empty for a
        # class that has any data at all.
        n_val = max(1, round(len(shuffled) * val_ratio))
        n_val = min(n_val, len(shuffled) - 1) if len(shuffled) > 1 else len(shuffled)
        splits[label] = {"val": shuffled[:n_val], "train": shuffled[n_val:]}
        estimated_frames[label] = sum(_estimated_frames_for_row(r) for r in class_rows)

    return {
        "splits": splits,
        "counts": counts,
        "insufficient": insufficient,
        "dropped_negatives": dropped_negatives,
        "estimated_frames": estimated_frames,
        "skipped_rows": skipped_rows,
        "min_positives": min_positives,
        "max_negative_ratio": max_negative_ratio,
    }


def _estimated_frames_for_row(row):
    """Frames this row would contribute if every sampled candidate cleared
    the quality gate — the planning-time estimate, deliberately independent
    of clip duration so it needs no video decoding. Real counts come from
    `materialize_dataset`."""
    if row["label"] == "true":
        return min(
            len(row["marks"]) * config.PHONE_FRAMES_PER_MARK,
            config.PHONE_MAX_FRAMES_PER_CROSSING,
        )
    return min(config.PHONE_NEGATIVE_FRAMES_PER_CLIP, config.PHONE_MAX_FRAMES_PER_CROSSING)


def blur_score(frame):
    """Variance of the Laplacian — the standard cheap sharpness proxy. Low
    variance means few strong edges, which on this footage means motion
    blur, defocus, or a rider too small to resolve. Not a quality *measure*
    in any absolute sense; it's a comparator good enough to rank frames
    within one window and reject hopeless ones (§2.4.1's quality gate)."""
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def materialize_dataset(plan, out_dir, blur_floor=None, candidate_multiplier=None):
    """The one function here that decodes video and writes files: extracts
    frames per row in `plan["splits"]` and writes them to
    `out_dir/{train,val}/{true,false}/{event_id}_f{index}.jpg`, named by
    `event_id` (globally unique, §3) so two videos' clips can never collide
    in the same class folder.

    Applies the quality gate: samples `candidate_multiplier` times the
    frames it needs, scores each with `blur_score`, keeps the sharpest, and
    drops anything below `blur_floor` even if it was the best available in
    its window (see PHONE_BLUR_MIN_VARIANCE's comment for why the floor is
    absolute rather than purely comparative).

    Returns `{"counts": {split: {label: n}}, "dropped_blurry": n,
    "unreadable_clips": [event_id, ...]}`. An unreadable or zero-duration
    clip is reported, not raised on — one corrupt mp4 shouldn't abort a
    build that has hundreds of good ones."""
    import cv2

    blur_floor = config.PHONE_BLUR_MIN_VARIANCE if blur_floor is None else blur_floor
    candidate_multiplier = (
        config.PHONE_FRAME_CANDIDATE_MULTIPLIER
        if candidate_multiplier is None else candidate_multiplier
    )

    out_dir = Path(out_dir)
    counts = defaultdict(lambda: defaultdict(int))
    dropped_blurry = 0
    unreadable_clips = []

    for label, split in plan["splits"].items():
        for split_name, class_rows in split.items():
            dest_dir = out_dir / split_name / label
            dest_dir.mkdir(parents=True, exist_ok=True)

            for row in class_rows:
                cap = cv2.VideoCapture(row["clip_path"])
                if not cap.isOpened():
                    unreadable_clips.append(row["event_id"])
                    continue

                fps = cap.get(cv2.CAP_PROP_FPS) or 0
                total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                duration = (total_frames / fps) if fps > 0 else 0.0
                if duration <= 0:
                    unreadable_clips.append(row["event_id"])
                    cap.release()
                    continue

                target = len(plan_frame_times(row, duration))
                candidates = plan_frame_times(
                    row, duration,
                    frames_per_mark=config.PHONE_FRAMES_PER_MARK * candidate_multiplier,
                    negative_frames=config.PHONE_NEGATIVE_FRAMES_PER_CLIP * candidate_multiplier,
                    max_frames=config.PHONE_MAX_FRAMES_PER_CROSSING * candidate_multiplier,
                )

                scored = []
                for t in candidates:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    scored.append((blur_score(frame), t, frame))
                cap.release()

                # Sharpest first, keep `target`, then apply the floor.
                scored.sort(key=lambda item: item[0], reverse=True)
                kept = scored[:target]
                sharp = [item for item in kept if item[0] >= blur_floor]
                dropped_blurry += len(kept) - len(sharp)

                # Write in timestamp order so the frame index in each
                # filename reflects clip chronology, which makes a spot
                # check of a class folder readable by eye.
                for i, (_score, _t, frame) in enumerate(sorted(sharp, key=lambda item: item[1])):
                    cv2.imwrite(str(dest_dir / f"{row['event_id']}_f{i}.jpg"), frame)
                    counts[split_name][label] += 1

    return {
        "counts": {split: dict(labels) for split, labels in counts.items()},
        "dropped_blurry": dropped_blurry,
        "unreadable_clips": unreadable_clips,
    }
