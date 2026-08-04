"""Tests for tools/review_tool/app.py's events.csv read/write-back logic
(docs/SPEC.md §2.7.3, 2026-07-25 redesign).

The review tool reads AND writes
events.csv directly (see that module's docstring). These tests exercise
the actual file-I/O behavior (a fresh events.csv on disk, a real
Flask test client hitting /api/save) rather than mocking csv module
calls, since the whole point of this tool is correctly round-tripping
that file — a mocked-out test could pass while the real DictWriter call
silently reordered/dropped a column.
"""

import csv
import importlib
import sys
from pathlib import Path

import pytest

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from vision import config  # noqa: E402


def _write_events_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=config.CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _blank_row(**overrides):
    row = {field: "" for field in config.CSV_FIELDNAMES}
    row.update({
        "event_id": "vid_bike1",
        "video_source": "vid",
        "track_id": "1",
        "crossed_frame": "100",
        "crossed_time_sec": "4.0",
        "direction": "correct",
        "claimed_by_line": "main_flow",
        "phone_flag": "False",
        "clip_path": "",
        "review_status": "pending",
        "reviewed_by": "",
        "reviewed_at": "",
        "bike_type": "",
        "bike_type_source": "",
        "created_at": "2026-07-25T10:00:00",
    })
    row.update(overrides)
    return row


@pytest.fixture
def review_app(tmp_path, monkeypatch):
    """A fresh instance of the review_tool Flask app, pointed at an
    events.csv under tmp_path. Reimports the module fresh per-test (rather
    than reusing the process-wide singleton) so each test's CSV_PATH
    global is isolated from every other test."""
    import tools.review_tool.app as review_app_module
    importlib.reload(review_app_module)
    review_app_module.CSV_PATH = tmp_path / "events.csv"
    review_app_module.app.testing = True
    return review_app_module


def test_api_rows_defaults_to_pending_only(review_app, tmp_path):
    _write_events_csv(review_app.CSV_PATH, [
        _blank_row(event_id="vid_bike1", review_status="pending"),
        _blank_row(event_id="vid_bike2", review_status="reviewed"),
    ])
    client = review_app.app.test_client()

    resp = client.get("/api/rows")
    data = resp.get_json()

    assert data["total_pending"] == 1
    assert [r["event_id"] for r in data["rows"]] == ["vid_bike1"]


def test_api_rows_all_returns_every_row(review_app):
    _write_events_csv(review_app.CSV_PATH, [
        _blank_row(event_id="vid_bike1", review_status="pending"),
        _blank_row(event_id="vid_bike2", review_status="reviewed"),
    ])
    client = review_app.app.test_client()

    resp = client.get("/api/rows?all=1")
    data = resp.get_json()

    assert {r["event_id"] for r in data["rows"]} == {"vid_bike1", "vid_bike2"}


def test_api_meta_serves_the_crossing_window(review_app):
    """The clip timeline draws the judgment window (§2.4's
    at-the-crossing policy) from /api/meta rather than hardcoding a
    second copy of the policy — so the payload contract is load-bearing
    for review.js's crossingWindowInClip()."""
    client = review_app.app.test_client()
    data = client.get("/api/meta").get_json()

    assert data["phone_judge_window_before_sec"] == config.PHONE_JUDGE_WINDOW_BEFORE_SEC
    assert data["phone_judge_window_after_sec"] == config.PHONE_JUDGE_WINDOW_AFTER_SEC
    assert data["clip_seconds_before"] == config.CLIP_SECONDS_BEFORE


def test_api_rows_includes_phone_probability_and_source(review_app):
    """review.js's "model phone" field + confidence-carrying override chip
    read phone_flag_prob/phone_flag_source/phone_flag_pred straight off
    the row payload — this guards that contract (the JS itself has no
    test harness)."""
    _write_events_csv(review_app.CSV_PATH, [
        _blank_row(
            event_id="vid_bike1",
            phone_flag_prob="0.9731",
            phone_flag_source="model:phone_classifier_v1",
            phone_flag_pred="True",
        ),
    ])
    client = review_app.app.test_client()

    row = client.get("/api/rows").get_json()["rows"][0]
    assert row["phone_flag_prob"] == "0.9731"
    assert row["phone_flag_source"] == "model:phone_classifier_v1"
    assert row["phone_flag_pred"] == "True"


def test_api_save_confirms_prefilled_values_unchanged(review_app):
    """The fast path: a reviewer hits Confirm without touching any
    control — whatever the algorithm's own prefilled guess already was
    gets written back verbatim, alongside review_status/reviewed_by/
    reviewed_at."""
    _write_events_csv(review_app.CSV_PATH, [
        _blank_row(event_id="vid_bike1", direction="correct", phone_flag="False", bike_type=""),
    ])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "direction": "correct",
        "phone_flag": False,
        "bike_type": "",
    })
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    row = rows[0]
    assert row["review_status"] == "reviewed"
    assert row["reviewed_by"] == "alice"
    assert row["reviewed_at"] != ""
    assert row["direction"] == "correct"
    assert row["phone_flag"] == "False"


def test_api_save_applies_reviewer_corrections(review_app):
    """A reviewer catching a wrong algorithm guess edits the controls
    before confirming — api_save must persist the CORRECTED values, not
    the original prefilled ones."""
    _write_events_csv(review_app.CSV_PATH, [
        _blank_row(event_id="vid_bike1", direction="correct", phone_flag="False", bike_type=""),
    ])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "bob",
        "direction": "wrong",
        "phone_flag": True,
        # Correcting phone_flag up to True also requires a marked evidence
        # frame — see the phone_evidence_times tests below.
        "phone_evidence_times": 3.25,
        "bike_type": "electric_citibike",
    })
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    row = rows[0]
    assert row["direction"] == "wrong"
    assert row["phone_flag"] == "True"
    assert row["bike_type"] == "electric_citibike"
    assert row["review_status"] == "reviewed"
    assert row["reviewed_by"] == "bob"


# ---- phone_evidence_times (docs/SPEC.md §2.4.1, §2.7.3) ------------------
# The anchors the phone-classifier dataset builder centers each positive's
# training-frame windows on: the clip timestamps the reviewer deliberately
# marked as the clearest phone-use frames. A True row without any would send
# the builder back to blind whole-clip sampling, so api_save enforces at
# least one — and normalizes the list it stores (sorted, deduped by
# PHONE_EVIDENCE_WINDOW_SEC, capped at PHONE_EVIDENCE_MAX_MARKS) rather
# than trusting whatever the caller sent.


def test_api_save_persists_marked_phone_evidence_times(review_app):
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "direction": "correct",
        "phone_flag": True,
        "phone_evidence_times": [2.5],
        "bike_type": "",
    })
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["phone_flag"] == "True"
    assert rows[0]["phone_evidence_times"] == "2.5"


def test_api_save_persists_several_marks_sorted(review_app):
    """Multiple marks per crossing are the point of the plural column — one
    crossing can show phone use at several genuinely different-looking
    moments. Stored ascending and ";"-separated regardless of the order the
    reviewer marked them in."""
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "phone_flag": True,
        "phone_evidence_times": [4.25, 1.5, 2.75],
        "bike_type": "",
    })
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["phone_evidence_times"] == "1.5;2.75;4.25"


def test_api_save_dedupes_marks_within_one_window(review_app):
    """Two marks closer together than PHONE_EVIDENCE_WINDOW_SEC would give
    the builder overlapping sampling windows — near-duplicate frames of one
    instant, not the extra pose diversity multi-marking is for. Collapsed to
    the earlier one."""
    gap = config.PHONE_EVIDENCE_WINDOW_SEC
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "phone_flag": True,
        # second is inside the first's window, third is clear of it
        "phone_evidence_times": [2.0, 2.0 + gap / 2, 2.0 + gap * 2],
        "bike_type": "",
    })
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    marks = rows[0]["phone_evidence_times"].split(";")
    assert [float(m) for m in marks] == [2.0, 2.0 + gap * 2]


def test_api_save_caps_marks_per_crossing(review_app):
    """One crossing is one rider, one bike, one jacket — past the cap, extra
    marks mostly let a single crossing dominate the (rare) positive class.
    Capped silently: every mark sent was legitimate, there were just too
    many of them."""
    gap = config.PHONE_EVIDENCE_WINDOW_SEC
    over_cap = config.PHONE_EVIDENCE_MAX_MARKS + 3
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "phone_flag": True,
        "phone_evidence_times": [i * gap * 2 for i in range(over_cap)],
        "bike_type": "",
    })
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    marks = rows[0]["phone_evidence_times"].split(";")
    assert len(marks) == config.PHONE_EVIDENCE_MAX_MARKS


def test_api_save_accepts_a_bare_single_mark(review_app):
    """A scalar (not a list) is accepted as a one-element list — keeps
    hand-rolled curl calls and the pre-plural single-anchor format working
    rather than 400ing on a shape that's unambiguous."""
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "phone_flag": True,
        "phone_evidence_times": 2.5,
        "bike_type": "",
    })
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["phone_evidence_times"] == "2.5"


def test_api_save_blanks_phone_evidence_times_for_negative(review_app):
    """A reviewer who marked a moment and then decided it wasn't phone use
    after all (or one confirming an already-marked row back down to False)
    must not leave a stale anchor behind — a timestamp on a negative row
    points at a frame nobody is claiming shows anything."""
    _write_events_csv(review_app.CSV_PATH, [
        _blank_row(event_id="vid_bike1", phone_flag="True", phone_evidence_times="2.5"),
    ])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "direction": "correct",
        "phone_flag": False,
        "phone_evidence_times": 2.5,  # sent anyway; must be ignored
        "bike_type": "",
    })
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["phone_flag"] == "False"
    assert rows[0]["phone_evidence_times"] == ""


def test_api_save_rejects_positive_with_no_marked_moments(review_app):
    """The server-side half of the guard (the UI blocks this too). A
    rejected save must leave the row completely untouched — still pending,
    not half-updated with the new phone_flag."""
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "direction": "correct",
        "phone_flag": True,
        "bike_type": "",
    })
    assert resp.status_code == 400
    assert "mark" in resp.get_json()["error"].lower()

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["review_status"] == "pending"
    assert rows[0]["phone_flag"] == "False"
    assert rows[0]["reviewed_by"] == ""


def test_api_save_allows_positive_without_moment_when_clip_unplayable(review_app):
    """Escape hatch: with no playable clip there's no frame to scrub to, so
    refusing the save would leave a reviewer unable to record phone use
    they can see in the still crop. The anchors stay blank (that row just
    contributes no positive training frames) — and the sentinel itself is
    never persisted, so the column stays "numbers or blank"."""
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "direction": "correct",
        "phone_flag": True,
        "phone_evidence_unavailable": True,
        "bike_type": "",
    })
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["phone_flag"] == "True"
    assert rows[0]["review_status"] == "reviewed"
    assert rows[0]["phone_evidence_times"] == ""


def test_api_save_keeps_existing_marks_when_payload_omits_them(review_app):
    """A payload that says nothing about the anchors keeps the row's — same
    fallback phone_flag itself gets. Re-confirming an already-marked row to
    fix some unrelated field must not be rejected for "no marks", and must
    not wipe them either. The stored ";"-separated list has to survive that
    round trip intact, not just a single value."""
    _write_events_csv(review_app.CSV_PATH, [
        _blank_row(event_id="vid_bike1", phone_flag="True", phone_evidence_times="4.0;9.5"),
    ])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "bike_type": "road",
    })
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["bike_type"] == "road"
    assert rows[0]["phone_evidence_times"] == "4.0;9.5"


@pytest.mark.parametrize("bad_value", [
    "not-a-number",
    -1.0,
    [2.5, "not-a-number"],  # one bad element rejects the whole list
    [2.5, -1.0],
])
def test_api_save_rejects_unusable_phone_evidence_times(review_app, bad_value):
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "alice",
        "direction": "correct",
        "phone_flag": True,
        "phone_evidence_times": bad_value,
        "bike_type": "",
    })
    assert resp.status_code == 400

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["review_status"] == "pending"
    assert rows[0]["phone_evidence_times"] == ""


def test_api_save_leaves_other_rows_untouched(review_app):
    """Rewriting the whole CSV in place (api_save's _write_rows) must not
    disturb any row other than the one being confirmed."""
    _write_events_csv(review_app.CSV_PATH, [
        _blank_row(event_id="vid_bike1", review_status="pending"),
        _blank_row(event_id="vid_bike2", review_status="pending", direction="wrong"),
    ])
    client = review_app.app.test_client()

    client.post("/api/save", json={
        "event_id": "vid_bike1",
        "reviewed_by": "carol",
        "direction": "correct",
        "phone_flag": False,
        "bike_type": "",
    })

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = {r["event_id"]: r for r in csv.DictReader(f)}

    assert rows["vid_bike2"]["review_status"] == "pending"
    assert rows["vid_bike2"]["direction"] == "wrong"
    assert rows["vid_bike2"]["reviewed_by"] == ""


def test_api_save_unknown_event_id_returns_404(review_app):
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.post("/api/save", json={"event_id": "does_not_exist", "reviewed_by": "dave"})
    assert resp.status_code == 404


def test_api_crop_serves_existing_crop_image(review_app):
    """api_crop's repo-root containment check (mirrors api_clip's) means
    the crop_path under test has to actually resolve under the real repo
    root — a scratch file under data/output/ is created here and cleaned
    up at the end, same reasoning tmp_path itself can't be used for
    events.csv's clip/crop path tests."""
    crop_dir = config.OUTPUT_DATA_DIR / "_test_scratch_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_path = crop_dir / "scratch_crop.jpg"
    crop_path.write_bytes(b"\xff\xd8\xff\xe0fakejpegbytes")
    try:
        _write_events_csv(review_app.CSV_PATH, [
            _blank_row(event_id="vid_bike1", crop_path=str(crop_path)),
        ])
        client = review_app.app.test_client()

        resp = client.get("/api/crop?event_id=vid_bike1")

        assert resp.status_code == 200
        assert resp.mimetype == "image/jpeg"
    finally:
        crop_path.unlink(missing_ok=True)
        crop_dir.rmdir()


def test_api_crop_missing_crop_path_returns_404(review_app):
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1", crop_path="")])
    client = review_app.app.test_client()

    resp = client.get("/api/crop?event_id=vid_bike1")
    assert resp.status_code == 404


def test_api_crop_unknown_event_id_returns_404(review_app):
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.get("/api/crop?event_id=does_not_exist")
    assert resp.status_code == 404


def test_api_unreview_reverts_row_to_pending(review_app):
    """The review UI's "Undo last confirm" action (review.js's `u` key /
    Undo button) hits this endpoint — it must clear review_status back to
    "pending" plus reviewed_by/reviewed_at, while leaving whatever
    direction/phone_flag/bike_type was last saved untouched."""
    _write_events_csv(review_app.CSV_PATH, [
        _blank_row(
            event_id="vid_bike1", review_status="reviewed", reviewed_by="alice",
            reviewed_at="2026-07-26T10:00:00", direction="wrong", bike_type="scooter",
        ),
    ])
    client = review_app.app.test_client()

    resp = client.post("/api/unreview", json={"event_id": "vid_bike1"})
    assert resp.status_code == 200

    with open(review_app.CSV_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    row = rows[0]
    assert row["review_status"] == "pending"
    assert row["reviewed_by"] == ""
    assert row["reviewed_at"] == ""
    # Untouched by the revert:
    assert row["direction"] == "wrong"
    assert row["bike_type"] == "scooter"


def test_api_unreview_unknown_event_id_returns_404(review_app):
    _write_events_csv(review_app.CSV_PATH, [_blank_row(event_id="vid_bike1")])
    client = review_app.app.test_client()

    resp = client.post("/api/unreview", json={"event_id": "does_not_exist"})
    assert resp.status_code == 404



# --- Bike-type colour coding (2026-07-30 glanceability pass) -------------
#
# Every bike_type option carries a colour (a dot on the button, the fill when
# selected, and the decision bar's accent). The class list lives in config.py
# and the palette lives in review.css, so the two can drift: adding a class is
# a one-line config change that silently ships a grey button. Nothing breaks
# when that happens — the fallback is deliberate — but it's not what anyone
# intended, so it should fail here rather than be noticed months later.

_REVIEW_CSS = _PYTHON_DIR / "tools" / "review_tool" / "static" / "review.css"


def _bike_type_colour_rules():
    """{bike_type: colour} from review.css.

    Matches the attribute selector wherever it appears rather than anchoring
    on `.opt-btn`: the rules are declared on the bare `[data-bike-type=...]`
    so that the option buttons AND the live readout over the clip resolve the
    same --bike-color from one definition.
    """
    import re
    return dict(re.findall(
        r'\[data-bike-type="([^"]+)"\][^{]*\{[^}]*?--bike-color:\s*([^;]+);',
        _REVIEW_CSS.read_text(),
    ))


def test_every_bike_type_class_has_its_own_colour():
    rules = _bike_type_colour_rules()
    missing = [c for c in config.BIKE_TYPE_CLASSES if c not in rules]
    assert not missing, (
        f"bike types with no --bike-color rule in review.css (they'd render as "
        f"an anonymous grey dot): {missing}"
    )


def test_no_two_bike_types_share_a_colour():
    """The colours exist to tell the classes apart at a glance; two classes on
    the same hue defeats that more quietly than having no colour at all."""
    rules = _bike_type_colour_rules()
    scoped = {c: v.strip().lower() for c, v in rules.items() if c in config.BIKE_TYPE_CLASSES}
    duplicates = {
        colour: sorted(c for c, v in scoped.items() if v == colour)
        for colour in set(scoped.values())
    }
    clashes = {k: v for k, v in duplicates.items() if len(v) > 1}
    assert not clashes, f"bike types sharing a colour: {clashes}"


def test_the_two_citibike_blues_are_distinguishable():
    """The regular/electric distinction is the most common call a reviewer
    makes, and the whole reason these two are sampled from real crops rather
    than picked — so their difference is the one worth asserting."""
    rules = _bike_type_colour_rules()
    regular = rules["regular_citibike"].strip().lstrip("#")
    electric = rules["electric_citibike"].strip().lstrip("#")

    def luminance(hexcolour):
        r, g, b = (int(hexcolour[i:i + 2], 16) for i in (0, 2, 4))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    # "Regular is the darker blue" — the reviewer-visible fact the palette is
    # built on, and the thing a well-meaning tweak could quietly invert.
    assert luminance(regular) < luminance(electric)


def test_the_live_overlay_cannot_intercept_clicks():
    """The readout is drawn over the top-left of the clip. If it ever became
    click-catching it would silently swallow presses aimed at the video —
    including the scrub bar, which is how phone moments get marked (§2.7.3).
    Nothing in it is interactive, so this should never need to change."""
    import re
    css = _REVIEW_CSS.read_text()
    block = re.search(r"\.live-overlay\s*\{([^}]*)\}", css)
    assert block, ".live-overlay rule is gone from review.css"
    assert "pointer-events: none" in block.group(1)


def test_overlay_and_crop_are_nested_in_the_video_frame():
    """Both must live inside #video-frame, which review.js sizes to the clip's
    RENDERED image. The clip is object-fit: contain in a pane it rarely
    matches, so anything positioned against the pane instead sits in a black
    letterbox band — measured at 0-118px depending on window shape, i.e. the
    chips can be over 100px clear of the picture. Nesting is what makes them
    track it; pulling either back out looks fine at one window size and wrong
    at the next."""
    import re
    html = (_PYTHON_DIR / "tools" / "review_tool" / "templates" / "review.html").read_text()
    frame = re.search(r'<div id="video-frame".*?</div>\s*</div>', html, re.DOTALL)
    assert frame, "#video-frame is gone from review.html"
    assert 'id="live-overlay"' in frame.group(0)
    assert 'id="crop-still"' in frame.group(0)


def test_video_frame_is_repositioned_on_every_trigger_that_can_move_it():
    """Three things change where the picture is: a new clip (each is cropped
    around its own rider, so dimensions differ per row), the pane resizing,
    and a clip failing to load. Miss any one and the overlay is stranded at
    the previous row's geometry."""
    js = (_PYTHON_DIR / "tools" / "review_tool" / "static" / "review.js").read_text()
    assert "positionVideoFrame" in js
    assert 'addEventListener("loadedmetadata", positionVideoFrame)' in js
    assert "ResizeObserver(positionVideoFrame)" in js


# --- /api/accuracy: live model-vs-reviewer cross-check (§5.3) -------------
#
# The endpoint is a thin wrapper over vision/reviewed_accuracy.py, which is
# also what training/evaluate_reviewed_slice.py calls. These tests are mostly
# about keeping it thin — the moment the tool computes a metric of its own,
# the number on screen and the number that CLI prints can disagree.


def _reviewed(event_id, actual, predicted):
    return _blank_row(
        event_id=event_id, review_status="reviewed",
        bike_type=actual, bike_type_pred=predicted,
    )


def test_api_accuracy_scores_predictions_against_reviewer_answers(review_app):
    _write_events_csv(review_app.CSV_PATH, [
        _reviewed("a", "electric_citibike", "electric_citibike"),
        _reviewed("b", "electric_citibike", "electric_citibike"),
        _reviewed("c", "scooter", "other_ebike"),
    ])
    body = review_app.app.test_client().get("/api/accuracy?field=bike_type").get_json()

    assert body["n_pairs"] == 3
    assert body["accuracy"] == pytest.approx(2 / 3)
    assert body["disagreements"] == [
        {"predicted": "other_ebike", "actual": "scooter", "count": 1}
    ]


def test_api_accuracy_matches_the_shared_module_exactly(review_app):
    """The point of the wrapper. If this ever diverges, the review tool has
    started computing its own metrics and the CLI's numbers stop being
    comparable to the ones on screen."""
    from vision.reviewed_accuracy import summarize_bike_type

    _write_events_csv(review_app.CSV_PATH, [
        _reviewed("a", "electric_citibike", "regular_citibike"),
        _reviewed("b", "other_ebike", "other_ebike"),
    ])
    body = review_app.app.test_client().get("/api/accuracy?field=bike_type").get_json()
    direct = summarize_bike_type(review_app.CSV_PATH)

    assert body["n_pairs"] == direct["n_pairs"]
    assert body["confusion_matrix"] == direct["confusion_matrix"]
    assert body["per_class"] == direct["per_class"]
    assert body["accuracy"] == pytest.approx(direct["accuracy"])
    assert body["coverage"] == pytest.approx(direct["coverage"])


def test_api_accuracy_excludes_unsure_rather_than_counting_it_wrong(review_app):
    """"unsure" is a legitimate reviewer answer meaning "no reliable ground
    truth here" — scoring it as a disagreement would punish the model for a
    call the human declined to make."""
    _write_events_csv(review_app.CSV_PATH, [
        _reviewed("a", "unsure", "electric_citibike"),
        _reviewed("b", "other_ebike", "other_ebike"),
    ])
    body = review_app.app.test_client().get("/api/accuracy?field=bike_type").get_json()

    assert body["n_pairs"] == 1
    assert body["accuracy"] == 1.0
    assert body["excluded"]["non_answer"] == 1


def test_api_accuracy_reports_rows_with_no_prediction_separately(review_app):
    """A reviewed row with a blank _pred can't be scored. It must land in
    `no_prediction`, not silently shrink the denominator — that count is how
    you tell "the model is accurate" from "almost nothing was measured"."""
    _write_events_csv(review_app.CSV_PATH, [
        _reviewed("a", "other_ebike", "other_ebike"),
        _blank_row(event_id="b", review_status="reviewed",
                   bike_type="scooter", bike_type_pred=""),
    ])
    body = review_app.app.test_client().get("/api/accuracy?field=bike_type").get_json()

    assert body["n_pairs"] == 1
    assert body["excluded"]["no_prediction"] == 1
    assert body["coverage"] == pytest.approx(0.5)


def test_api_accuracy_phone_flag_is_offered_and_empty_until_a_model_exists(review_app):
    """phone_flag has a _pred column but no trained model yet, so the endpoint
    must answer with an empty-but-valid report rather than 400 — the frontend
    renders that as "not scored yet" plus the reason."""
    _write_events_csv(review_app.CSV_PATH, [
        _blank_row(event_id="a", review_status="reviewed", phone_flag="False"),
    ])
    body = review_app.app.test_client().get("/api/accuracy?field=phone_flag").get_json()

    assert body["n_pairs"] == 0
    assert body["excluded"]["no_prediction"] == 1
    assert "phone_flag" in body["fields"]


def test_api_accuracy_rejects_a_field_with_no_prediction_column(review_app):
    _write_events_csv(review_app.CSV_PATH, [_blank_row()])
    resp = review_app.app.test_client().get("/api/accuracy?field=direction")
    assert resp.status_code == 400
