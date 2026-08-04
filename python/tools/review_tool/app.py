"""Human review tool — Phase 5/10 (docs/SPEC.md §2.7.3), per-crossing
prefill redesign (2026-07-25).

Small local Flask app + a single-page UI for reviewing EVERY tripline-
claimed crossing in `events.csv` directly — there is no separate
`review_queue.csv`/`ReviewQueueLogger` anymore (retired 2026-07-25; see
`vision/clips.py`'s and `vision/events.py`'s module docstrings). Every
crossing's row already carries the algorithm's own best guess at
`direction`/`phone_flag`/`bike_type` the moment it's written — this tool's
job is to show a reviewer that prefilled guess plus the evidence clip,
let them CORRECT any field inline if the algorithm got it wrong, and
either way stamp `review_status="reviewed"` + `reviewed_by`/`reviewed_at`
once they're done with that row:

- Plays that row's evidence clip (vision/clips.py) autoplay/loop.
- Shows the algorithm's prefilled direction/phone_flag/bike_type as
  editable controls (dropdown / checkbox / dropdown), not read-only text —
  a reviewer fixing a wrong guess edits it right there rather than
  rejecting the whole row and re-entering everything from scratch.
- **"Confirm" (key: Enter or c)** saves whatever the controls currently
  show (whether or not the reviewer touched anything) and stamps
  reviewed_by/reviewed_at + review_status="reviewed", then auto-advances
  to the next pending row. If the algorithm was already right, a reviewer
  never needs to touch a single control — just hit Confirm.
- **"Mark phone moment" (key: m)** — when setting `phone_flag=True`, the
  reviewer scrubs to the frame where the phone use is clearest and marks
  it; that clip timestamp is saved into `phone_evidence_times` and becomes
  an anchor the phone-classifier dataset builder samples its positive
  training frames around (docs/SPEC.md §2.4.1). Several moments can be
  marked per crossing (shift+M clears them) when the phone use looks
  genuinely different at each — see config.PHONE_EVIDENCE_MAX_MARKS.
  Confirming a `phone_flag=True` row with nothing marked is refused,
  client- and server-side, so a positive can never land with no anchor.
- **Resumable**: defaults to only ever showing `review_status=="pending"`
  rows — quitting and re-launching later picks up exactly where you left
  off. An explicit "Show all" toggle is the only way to revisit/correct an
  already-reviewed row.

Deliberately reuses `config.CSV_FIELDNAMES`/`EVENT_REVIEW_STATUSES`/
`BIKE_TYPE_CLASSES` (the exact same schema `vision/events.py` itself
writes) rather than a second, parallel definition that could drift — and,
like `tools/profile_editor/app.py`, is a plain Flask + vanilla-JS single
page, no build tooling.

Never touches crops/thumbnails/checkpoints, and never touches the
tracked-video output — the only file this tool ever writes to is
`events.csv` (rewriting it in place; see `api_save` below), and the only
files it ever reads besides that CSV are the evidence-clip mp4s a row
already points at.

Run with:

    python3 python/tools/review_tool/app.py [--data-dir data/output]

then open http://127.0.0.1:5051/ in a browser.
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path


from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file,
    send_from_directory,
)

# python/tools/review_tool/app.py -> up three levels is python/, where the
# `vision` package (vision/config.py) actually lives — added to
# sys.path explicitly rather than relying on cwd, same reasoning as
# tools/profile_editor/app.py.
_PYTHON_DIR = Path(__file__).resolve().parent.parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from vision import config  # noqa: E402
from vision.csv_io import write_rows_atomic  # noqa: E402
from vision.events import is_pending  # noqa: E402
from vision.reviewed_accuracy import (  # noqa: E402
    summarize_bike_type,
    summarize_phone_use,
)


app = Flask(__name__)

# --- Shared static assets (tools/_shared/static) -------------------------
# The fonts and the type-token stylesheet are shared with the other tool
# rather than duplicated into each one's own static/ dir - see
# tools/_shared/static/type.css for why. Each app serves that directory at
# /shared/ so both templates can link the same sheet; Flask's built-in
# `static` route only covers this tool's own folder.
_SHARED_STATIC = _PYTHON_DIR / "tools" / "_shared" / "static"


@app.route("/shared/<path:filename>")
def shared_static(filename):
    return send_from_directory(_SHARED_STATIC, filename)


# Set from --data-dir at startup (see main below) — the directory
# containing events.csv, same --data-dir concept run_vision.py itself
# takes. Defaults to config.OUTPUT_DATA_DIR, matching that script's own
# default.
CSV_PATH = None

# Every evidence clip's absolute path (as stored in events.csv by
# vision/clips.py) must resolve somewhere under this directory — a sanity
# check against accidentally/maliciously serving an arbitrary file, same
# spirit as profile_editor.py's VIDEO_ROOT containment check.
_REPO_ROOT = config._REPO_ROOT

# Editable fields a reviewer can correct — every other CSV_FIELDNAMES
# column is either read-only context (video_source, crossed_frame, ...)
# or bookkeeping this tool itself owns (review_status/reviewed_by/
# reviewed_at). Imported from config.py (config.EVENT_EDITABLE_FIELDS)
# rather than redeclared here so this tool and vision/events.py can never
# silently disagree about which fields are reviewer-editable vs.
# pipeline-owned — see that constant's comment for the full field-
# ownership breakdown.
EDITABLE_FIELDS = config.EVENT_EDITABLE_FIELDS

# `phone_evidence_times` is deliberately NOT in EDITABLE_FIELDS, even
# though this tool is the only thing that ever writes it. That list means
# "the algorithm prefilled a guess here and a human may correct it" —
# every field in it round-trips through the generic copy loop in api_save
# below. phone_evidence_times is a different animal: the pipeline never
# writes it, there is no prefilled guess to correct, and its value is
# conditional on phone_flag (required when True, force-blanked when
# False, and validated/sorted/deduped/capped either way). So it's handled
# explicitly in api_save instead — don't "simplify" this by folding it
# into EVENT_EDITABLE_FIELDS, that would silently make it
# pipeline-writable and skip the validation.
#
# Precision the reviewer's marked clip timestamps are stored at (see
# api_save). Milliseconds is already finer than one frame at any frame
# rate we shoot at, and keeps float noise (2.8330000000000002) out of the
# CSV.
_EVIDENCE_TIME_DECIMALS = 3

# Separator between marks within the phone_evidence_times cell. ";" needs
# no CSV quoting, so the column stays greppable by eye — see
# config.CSV_FIELDNAMES' comment.
_EVIDENCE_TIME_SEP = ";"


def _is_truthy(value):
    """True for both a real JSON boolean (what the review UI sends) and
    the "True"/"true"/"1" strings events.csv stores (Python's str(bool)),
    so api_save can reason about phone_flag the same way whether the
    value came from this request's payload or from the row already on
    disk. Mirrors review.js's isTruthyBoolString on the client side."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1")


def _read_rows():
    if not CSV_PATH.exists():
        return []
    with open(CSV_PATH, "r", newline="") as f:
        return list(csv.DictReader(f))


def _write_rows(rows):
    """Rewrite events.csv in place with exactly `rows` — routed through
    vision.csv_io.write_rows_atomic (temp file + fsync + os.replace)
    rather than a plain open(path, "w") so a crash mid-write (this is
    called on every single reviewer "Confirm" click) can never truncate/
    corrupt the whole file — see that module's docstring."""
    write_rows_atomic(CSV_PATH, config.CSV_FIELDNAMES, rows)



@app.route("/")
def index():
    return render_template("review.html")


@app.route("/api/meta")
def api_meta():
    """Static lookup data the frontend needs to render its editable
    controls — kept server-side (rather than hardcoded in review.js) so
    config.py stays the single source of truth for the bike-type
    taxonomy, same reasoning as run_vision.py/config.py everywhere else
    in this pipeline."""
    return jsonify({
        "bike_type_classes": config.BIKE_TYPE_CLASSES,
        "review_statuses": config.EVENT_REVIEW_STATUSES,
        # Phone-evidence marking limits (§2.4.1) — served rather than
        # duplicated in review.js for the same reason: config.py owns them,
        # and the UI's dedup/cap feedback has to agree with what api_save
        # will actually enforce.
        "phone_evidence_max_marks": config.PHONE_EVIDENCE_MAX_MARKS,
        "phone_evidence_window_sec": config.PHONE_EVIDENCE_WINDOW_SEC,
        # The crossing/judgment window (§2.4's at-the-crossing policy),
        # served so the clip timeline can draw the exact window the
        # pipeline judges — and the dataset builder trains on — rather
        # than the frontend hardcoding a second copy of the policy.
        "phone_judge_window_before_sec": config.PHONE_JUDGE_WINDOW_BEFORE_SEC,
        "phone_judge_window_after_sec": config.PHONE_JUDGE_WINDOW_AFTER_SEC,
        "clip_seconds_before": config.CLIP_SECONDS_BEFORE,
    })


# The two fields that have a write-once `{field}_pred` column to score a
# reviewer's answer against (docs/SPEC.md §3, §5.3). Kept as a map rather than
# an if/elif so adding a third classifier is one line here and nothing in the
# frontend, which renders whatever `fields` /api/accuracy advertises.
_ACCURACY_FIELDS = {
    "bike_type": summarize_bike_type,
    "phone_flag": summarize_phone_use,
}


@app.route("/api/accuracy")
def api_accuracy():
    """The §5.3 reviewed-slice cross-check for one field, live: how often did
    the classifier's prefilled guess match what a human actually said?

    Deliberately a thin wrapper over `vision.reviewed_accuracy`, which is also
    what `training/evaluate_reviewed_slice.py` calls — so the number on screen
    here and the number that CLI prints can never be two different
    implementations of "precision". That module in turn computes through the
    same `compute_classification_metrics` the training scripts use, which is
    what makes a reviewed-slice number and a val-split number comparable at
    all.

    Recomputed from events.csv per request rather than cached: the file is the
    source of truth, it changes every time anyone confirms a row (including in
    another window), and reading a few hundred rows costs less than reasoning
    about cache invalidation would.
    """
    field = request.args.get("field", "bike_type")
    summarizer = _ACCURACY_FIELDS.get(field)
    if summarizer is None:
        return jsonify({"error": f"No prediction column to score for: {field}"}), 400
    payload = summarizer(CSV_PATH)
    payload["fields"] = sorted(_ACCURACY_FIELDS)
    return jsonify(payload)


@app.route("/api/rows")
def api_rows():
    """Every events.csv row, optionally filtered to
    review_status=="pending" (the default — see module docstring's
    "resumable" behavior). Pass ?all=1 to fetch every row regardless of
    status, for the explicit "Show all" revisit mode."""
    show_all = request.args.get("all") == "1"
    rows = _read_rows()
    if not show_all:
        rows = [r for r in rows if is_pending(r)]
    total_pending = sum(1 for r in _read_rows() if is_pending(r))
    return jsonify({"rows": rows, "total_pending": total_pending})


@app.route("/api/clip")
def api_clip():
    """Stream the evidence clip mp4 for one row, looked up by its
    event_id rather than trusting a raw path from the client directly —
    the path actually served always comes from events.csv itself, never
    from the request."""
    event_id = request.args.get("event_id", "")
    row = next((r for r in _read_rows() if r.get("event_id") == event_id), None)
    if row is None:
        return jsonify({"error": "No such events.csv row."}), 404

    clip_path = row.get("clip_path", "")
    if not clip_path:
        return jsonify({"error": "This event has no clip_path (clip generation may have "
                                  "been disabled, or the clip failed to encode)."}), 404

    resolved_path = Path(clip_path)
    try:
        resolved = resolved_path.resolve()
    except (OSError, RuntimeError):
        return jsonify({"error": "Invalid clip_path."}), 400

    if _REPO_ROOT.resolve() not in resolved.parents:
        return jsonify({"error": "clip_path escapes the repo data directory."}), 400
    if not resolved.exists():
        return jsonify({"error": f"Clip file not found on disk: {resolved}"}), 404

    # conditional=True (Flask's default) serves Range requests, which
    # browsers rely on for scrubbing/autoplay of an mp4 <video> element.
    return send_file(str(resolved), mimetype="video/mp4")


@app.route("/api/crop")
def api_crop():
    """Serve the still-crop JPEG (not the thumbnail) for one row, looked
    up by event_id — same by-event_id-not-raw-path pattern and repo-root
    containment check as api_clip above. Added alongside the 2026-07-26
    button-group UI overhaul: the evidence clip is downscaled ~0.5x for
    encoding efficiency (CLIP_BUFFER_SCALE), but the still crop is saved
    at full resolution (events.py's frame-selection window already picks
    the sharpest nearby frame) — often the better image to actually judge
    bike_type from, so the UI shows both side by side rather than only
    the clip."""
    event_id = request.args.get("event_id", "")
    row = next((r for r in _read_rows() if r.get("event_id") == event_id), None)
    if row is None:
        return jsonify({"error": "No such events.csv row."}), 404

    crop_path = row.get("crop_path", "")
    if not crop_path:
        return jsonify({"error": "This event has no crop_path."}), 404

    resolved_path = Path(crop_path)
    try:
        resolved = resolved_path.resolve()
    except (OSError, RuntimeError):
        return jsonify({"error": "Invalid crop_path."}), 400

    if _REPO_ROOT.resolve() not in resolved.parents:
        return jsonify({"error": "crop_path escapes the repo data directory."}), 400
    if not resolved.exists():
        return jsonify({"error": f"Crop file not found on disk: {resolved}"}), 404

    return send_file(str(resolved), mimetype="image/jpeg")


@app.route("/api/unreview", methods=["POST"])
def api_unreview():
    """Undo helper for the review UI's "Undo last confirm" button/`u` key
    (2026-07-26 usability pass) — reverts one row's review_status back to
    "pending" and clears reviewed_by/reviewed_at, so a fat-fingered
    Confirm can be walked back immediately without switching to "Show
    all" and hunting for the row by hand.

    Deliberately does NOT attempt to restore whatever the algorithm's
    original prefilled guess was before the reviewer's now-undone edits —
    that value is no longer recoverable once overwritten by api_save, and
    reconstructing it isn't the point of undo anyway. This just reopens
    the row (with whatever direction/phone_flag/bike_type was last saved
    still sitting there) so the reviewer can look again and re-confirm
    correctly."""
    body = request.get_json(force=True, silent=True) or {}
    event_id = body.get("event_id", "")

    rows = _read_rows()
    match = next((r for r in rows if r.get("event_id") == event_id), None)
    if match is None:
        return jsonify({"error": "No such events.csv row."}), 404

    match["review_status"] = "pending"
    match["reviewed_by"] = ""
    match["reviewed_at"] = ""
    _write_rows(rows)

    return jsonify({"ok": True, "row": match})


def _split_evidence_times(raw):
    """Normalize however `phone_evidence_times` arrived into a flat list of
    unparsed items. The UI sends a JSON array; a stored CSV cell is a
    ";"-separated string; a single bare number (from a hand-rolled curl, or
    the pre-2026-07-29 single-anchor format) is accepted as a one-element
    list so nothing that used to work stops working."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        items = str(raw).split(_EVIDENCE_TIME_SEP)
    return [item for item in items if item is not None and str(item).strip() != ""]


def _resolve_evidence_times(body, phone_flag, existing):
    """Work out what belongs in this row's `phone_evidence_times` column
    given the save payload, the row's resolved `phone_flag`, and whatever
    anchors the row already has on disk (`existing`). Returns
    `(value, error)` — exactly one of which is meaningful; a non-empty
    `error` means reject the whole save with 400 and write nothing.

    - phone_flag falsy -> always "". Any frame of a rider NOT using a
      phone is a valid negative (§2.4.1), so there's nothing to anchor,
      and stale timestamps left over from a reviewer who flipped True
      back to False would be actively misleading.
    - phone_flag truthy -> at least one non-negative number, required. The
      one exception is `phone_evidence_unavailable`, which the UI sends
      when the clip itself failed to load: with no playable video there's
      no frame to mark, and refusing the save would leave a reviewer unable
      to record a phone-use they can plainly see in the still crop. That
      row just doesn't contribute positive training frames.

    Accepted marks are sorted, deduped (anything within
    PHONE_EVIDENCE_WINDOW_SEC of a kept mark would produce an overlapping
    sampling window, so it adds near-duplicate frames rather than new
    information), and capped at PHONE_EVIDENCE_MAX_MARKS. Sorting and
    deduping here rather than trusting the client keeps the column's
    invariants true for whatever writes it.

    `phone_evidence_unavailable` is a request-only signal and is
    deliberately never persisted — the CSV column stays strictly
    "a ;-separated list of numbers, or blank", with no third sentinel value
    every future reader of it would have to know about."""
    if not _is_truthy(phone_flag):
        return "", None

    if _is_truthy(body.get("phone_evidence_unavailable")):
        return "", None

    # Key ABSENT means "this payload isn't saying anything about the
    # anchors" — keep whatever the row already has (same fallback the
    # phone_flag resolution uses), so a caller re-confirming an
    # already-marked row to fix some unrelated field doesn't have to
    # re-send, or re-mark, them. Key PRESENT but null/empty is a different
    # statement: it means the reviewer explicitly has no marks, which for a
    # positive is the case this endpoint exists to reject.
    raw = body["phone_evidence_times"] if "phone_evidence_times" in body else existing
    items = _split_evidence_times(raw)
    if not items:
        return None, (
            "phone_flag=True needs at least one marked phone moment — scrub the clip "
            "to the clearest phone-use frame and press m (Mark phone moment) first."
        )

    marks = []
    for item in items:
        try:
            seconds = float(item)
        except (TypeError, ValueError):
            return None, f"phone_evidence_times must be numbers of seconds, got {item!r}."
        if seconds != seconds or seconds in (float("inf"), float("-inf")):  # NaN/inf
            return None, f"phone_evidence_times must be finite numbers, got {item!r}."
        if seconds < 0:
            return None, f"phone_evidence_times must not be negative, got {item!r}."
        marks.append(round(seconds, _EVIDENCE_TIME_DECIMALS))

    kept = []
    for mark in sorted(marks):
        if kept and (mark - kept[-1]) < config.PHONE_EVIDENCE_WINDOW_SEC:
            continue
        kept.append(mark)

    # Cap silently rather than erroring: the reviewer's marks are all
    # legitimate, there are just more of them than one crossing should
    # contribute to a rare class. Keeping the earliest is arbitrary but
    # stable, and the UI stops them hitting this in the first place.
    kept = kept[:config.PHONE_EVIDENCE_MAX_MARKS]

    return _EVIDENCE_TIME_SEP.join(str(mark) for mark in kept), None


@app.route("/api/save", methods=["POST"])
def api_save():

    """Write one row's corrected direction/phone_flag/bike_type
    (whichever the reviewer edited, or left as the algorithm's own
    prefilled guess) back to events.csv, in place, along with
    review_status="reviewed" + reviewed_by/reviewed_at. This is the ONLY
    thing in this whole pipeline ever allowed to rewrite a row already on
    disk after the fact for reasons OTHER than the pipeline's own
    dirty-row reconciliation (see events.py's reconcile_dirty_rows) — a
    human review decision is a deliberately different, human-driven kind
    of correction from that automated one.

    Also records `phone_evidence_times` (docs/SPEC.md §2.4.1, §2.7.3) — the
    clip timestamps the reviewer deliberately marked as the clearest
    phone-use frames, which become the anchors the phone-classifier dataset
    builder samples its positive training frames around. Because a
    `phone_flag=True` row with no anchor is useless as training data (the
    builder would have to fall back to blind whole-clip sampling, which is
    exactly the label noise §2.4.1 exists to avoid), at least one marked
    time is REQUIRED for a positive and this endpoint rejects the save
    without one. The review UI blocks that case client-side too; this is
    the backstop that makes the rule true regardless of who's calling."""
    body = request.get_json(force=True, silent=True) or {}
    event_id = body.get("event_id", "")
    reviewed_by = (body.get("reviewed_by") or "").strip()

    rows = _read_rows()
    match = None
    for row in rows:
        if row.get("event_id") == event_id:
            match = row
            break

    if match is None:
        return jsonify({"error": "No such events.csv row."}), 404

    # Resolve/validate everything BEFORE mutating `match`, so a rejected
    # save leaves the row exactly as it was found (still "pending", no
    # half-applied edits) rather than partially updated.
    phone_flag = body["phone_flag"] if "phone_flag" in body else match.get("phone_flag")
    evidence_times, error = _resolve_evidence_times(
        body, phone_flag, match.get("phone_evidence_times")
    )
    if error:
        return jsonify({"error": error}), 400

    for field in EDITABLE_FIELDS:
        if field in body:
            match[field] = body[field]

    match["phone_evidence_times"] = evidence_times
    match["review_status"] = "reviewed"
    match["reviewed_by"] = reviewed_by
    match["reviewed_at"] = datetime.now().isoformat(timespec="seconds")

    _write_rows(rows)

    return jsonify({"ok": True, "row": match})


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Per-crossing review tool (docs/SPEC.md §2.7.3, 2026-07-25 redesign)."
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="Directory containing events.csv. Defaults to "
             "config.OUTPUT_DATA_DIR (data/output/) — the same default "
             "run_vision.py itself uses.",
    )
    parser.add_argument("--port", type=int, default=5051)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    data_dir = Path(args.data_dir) if args.data_dir else config.OUTPUT_DATA_DIR
    CSV_PATH = data_dir / "events.csv"
    print(f"events.csv: {CSV_PATH}")
    if not CSV_PATH.exists():
        print("(File doesn't exist yet — it's created the first time run_vision.py logs an event.)")
    # use_reloader=False: this tool is sometimes launched/tracked as a
    # managed subprocess by tools/run_launcher/app.py's "Review
    # crossings" button (docs/SPEC.md §2.8.3) — Werkzeug's debug reloader

    # forks a child process on startup, which would silently orphan that
    # tracked handle (terminating the parent wouldn't stop the actual
    # server). debug=True's nicer error pages are kept; only the
    # auto-restart-on-file-change behavior is disabled.
    app.run(host="127.0.0.1", port=args.port, debug=True, use_reloader=False)
