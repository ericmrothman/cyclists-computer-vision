"""Tripwire editor — Phase 3 tooling (docs/SPEC.md §2.8.1).

Named "Tripline profile editor" until 2026-07-30. Renamed for the UI's sake:
"tripwire" is what the pipeline that CONSUMES these files calls the lines
(`vision/triplines.py`'s own docstring describes "a list of ANY number of
tripwires"), and it's the more common word across the codebase, so the tool
that authors them shouldn't be the one place saying "tripline". The rename is
user-facing only - this directory, `vision/triplines.py`, and the profile
JSON's `lines` key are all untouched, so nothing that reads or writes a
profile changed.

Small local Flask app + a single-page canvas UI (no build tooling, per
§2.8.1) for drawing/naming/ordering camera-profile triplines over an
actual extracted video frame, instead of hand-typing ratio tuples into
`data/camera_profiles/*.json` (or, worse, `config.py` constants, the old
pre-Phase-3/4 way). This becomes the sole way profiles get authored going
forward (§2.6's "authored via the profile editor tool, not by hand").

Deliberately reuses `vision.camera_profile.validate_profile` for the save
endpoint's validation — the editor's save format IS
`vision/camera_profile.py`'s schema, not a separate/parallel one that
could silently drift out of sync with what `vision/triplines.py` and
`run_vision.py --profile` actually consume.

Run with:

    python3 python/tools/profile_editor/app.py

then open http://127.0.0.1:5050/ in a browser - or just press "Tripwire
editor" in the batch launcher (docs/SPEC.md §2.8.3), which spawns this as a
tracked subprocess on a fresh ephemeral port (`--port`) and opens the tab for
you. Reads video files from
`data/input/video/` (recursively, skipping the `_old/` archive
subdirectory — see `list_videos()`) and reads/writes profile JSON files
under `data/camera_profiles/` (see vision/config.py's
DEFAULT_CAMERA_PROFILE_PATH, which lives in that same directory).

This tool
only ever reads video files and reads/writes camera profile JSON — it
never touches events.csv, crops, or checkpoints.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    Response,
    send_from_directory,
)

# python/tools/profile_editor/app.py -> up three levels is python/, which
# is where the `vision` package (vision/camera_profile.py, vision/
# config.py) actually lives — added to sys.path explicitly rather than
# relying on cwd, so this app runs correctly regardless of which
# directory it's launched from.
_PYTHON_DIR = Path(__file__).resolve().parent.parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from vision import config  # noqa: E402
from vision.camera_profile import ProfileError, validate_profile  # noqa: E402

app = Flask(__name__)

# --- Shared static assets (tools/_shared/static) -------------------------
# The fonts and the type-token stylesheet are shared with the batch launcher
# and the review tool rather than duplicated into each tool's own static/
# dir - see tools/_shared/static/type.css for why. Each app serves that
# directory at /shared/ so all three templates can link the same sheet;
# Flask's built-in `static` route only covers this tool's own folder.
_SHARED_STATIC = _PYTHON_DIR / "tools" / "_shared" / "static"


@app.route("/shared/<path:filename>")
def shared_static(filename):
    return send_from_directory(_SHARED_STATIC, filename)


_REPO_ROOT = config._REPO_ROOT
VIDEO_ROOT = _REPO_ROOT / "data" / "input" / "video"
PROFILES_DIR = _REPO_ROOT / "data" / "camera_profiles"
PROFILES_DIR.mkdir(parents=True, exist_ok=True)

_VALID_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def list_videos():
    """Every .mp4 under data/input/video/, recursively, EXCLUDING the
    _old/ archive subdirectory (old test footage not worth drawing
    profiles against) — paths returned relative to VIDEO_ROOT so the
    frontend has a stable, portable identifier to send back in
    /api/frame and /api/video_info requests."""
    if not VIDEO_ROOT.exists():
        return []
    videos = []
    for p in sorted(VIDEO_ROOT.rglob("*.mp4")):
        if "_old" in p.relative_to(VIDEO_ROOT).parts:
            continue
        videos.append(str(p.relative_to(VIDEO_ROOT)))
    return videos


def _resolve_video_path(rel_path):
    """Resolve a frontend-supplied relative video path back to an
    absolute path, rejecting anything that tries to escape VIDEO_ROOT
    (e.g. via '..' segments) — this app binds to localhost only, but
    there's no reason to accept a path traversal anyway."""
    candidate = (VIDEO_ROOT / rel_path).resolve()
    if VIDEO_ROOT.resolve() not in candidate.parents and candidate != VIDEO_ROOT.resolve():
        raise ValueError("Invalid video path.")
    if not candidate.exists():
        raise FileNotFoundError(f"Video not found: {rel_path}")
    return candidate


def list_profiles():
    """Every *.json under data/camera_profiles/, by filename stem — the
    frontend's "load existing profile" dropdown."""
    return sorted(p.stem for p in PROFILES_DIR.glob("*.json"))


@app.route("/")
def index():
    return render_template("editor.html")


@app.route("/api/videos")
def api_videos():
    return jsonify({"videos": list_videos()})


@app.route("/api/video_info")
def api_video_info():
    rel_path = request.args.get("path", "")
    try:
        abs_path = _resolve_video_path(rel_path)
    except (ValueError, FileNotFoundError) as e:
        return jsonify({"error": str(e)}), 400

    cap = cv2.VideoCapture(str(abs_path))
    if not cap.isOpened():
        return jsonify({"error": f"Could not open video: {rel_path}"}), 400

    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS) or 0,
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return jsonify(info)


@app.route("/api/frame")
def api_frame():
    """Grab a single frame (by frame index) from a video and return it
    as a JPEG — the "point it at a folder of source videos; pick one;
    grab (or scrub to) a frame" step of §2.8.1. Frame-accurate seeking
    via CAP_PROP_POS_FRAMES; good enough for line placement, no need for
    exact frame-perfect seeking precision here."""
    rel_path = request.args.get("path", "")
    frame_idx = int(request.args.get("frame", 0))

    try:
        abs_path = _resolve_video_path(rel_path)
    except (ValueError, FileNotFoundError) as e:
        return jsonify({"error": str(e)}), 400

    cap = cv2.VideoCapture(str(abs_path))
    if not cap.isOpened():
        return jsonify({"error": f"Could not open video: {rel_path}"}), 400

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = max(0, min(frame_idx, max(total_frames - 1, 0)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    success, frame = cap.read()
    cap.release()

    if not success or frame is None:
        return jsonify({"error": f"Could not read frame {frame_idx} from {rel_path}"}), 400

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return jsonify({"error": "JPEG encoding failed."}), 500

    return Response(buf.tobytes(), mimetype="image/jpeg")


@app.route("/api/profiles")
def api_profiles():
    return jsonify({"profiles": list_profiles()})


@app.route("/api/profile")
def api_profile_get():
    name = request.args.get("name", "")
    if not _VALID_NAME_RE.match(name):
        return jsonify({"error": "Invalid profile name."}), 400
    path = PROFILES_DIR / f"{name}.json"
    if not path.exists():
        return jsonify({"error": f"No such profile: {name}"}), 404
    with open(path, "r") as f:
        data = json.load(f)
    return jsonify(data)


@app.route("/api/profile", methods=["POST"])
def api_profile_save():
    """Validate (via the EXACT same vision.camera_profile.validate_profile
    the runtime pipeline uses to load a profile before a batch run — see
    that module's docstring) and write a profile JSON. Refuses to save
    anything that wouldn't also load cleanly in run_vision.py --profile,
    so a profile authored here is never silently invalid until someone
    tries to actually run it."""
    body = request.get_json(force=True, silent=True) or {}
    name = body.get("name", "")
    data = body.get("profile", {})

    if not _VALID_NAME_RE.match(name or ""):
        return jsonify({"error": "Profile name must be non-empty and contain only letters, numbers, '_', '-'."}), 400

    try:
        validate_profile(data)
    except ProfileError as e:
        return jsonify({"error": str(e)}), 400

    path = PROFILES_DIR / f"{name}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")

    return jsonify({"ok": True, "path": str(path)})


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Tripwire editor (docs/SPEC.md §2.8.1)."
    )
    # --port exists because the batch launcher spawns this as a tracked
    # subprocess on a FRESH ephemeral port every time rather than on a fixed
    # one - see tools/run_launcher/app.py's module docstring for what a
    # fixed port plus a detached child used to do (an orphan squatting the
    # port and being mistaken for a live server). 5050 stays the default so
    # running this by hand is unchanged.
    parser.add_argument("--port", type=int, default=5050)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    print(f"Video root:    {VIDEO_ROOT}")
    print(f"Profiles dir:  {PROFILES_DIR}")
    # use_reloader=False for the same reason tools/review_tool/app.py sets
    # it: when this is launched as a subprocess tracked by the batch
    # launcher, Werkzeug's debug reloader forks a child on startup, which
    # would orphan that tracked handle - terminating the parent wouldn't
    # stop the actual server. debug=True's nicer error pages are kept; only
    # auto-restart-on-file-change is given up.
    app.run(host="127.0.0.1", port=args.port, debug=True, use_reloader=False)
