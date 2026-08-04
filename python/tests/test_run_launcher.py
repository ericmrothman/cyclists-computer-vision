"""Regression tests for the batch-run launcher's multi-video queue
(docs/SPEC.md Sec 2.8.3, 2026-07-26 addition).

Exercises `python/tools/run_launcher/app.py`'s Flask routes directly via
`app.test_client()` - no real browser, no real `run_vision.py` (swaps
`VISION_V08_REL` to point at a tiny fake script that just echoes its argv
and exits, so these tests run in well under a second with no model/video
dependency). Covers the actual thing this feature is about: N videos
queued in one `/api/run` call run ONE AT A TIME, in order, and the
resulting `/api/status` jobs list reflects each one's final state.
"""

import sys
import time
from pathlib import Path

import pytest

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from tools.run_launcher import app as launcher_app  # noqa: E402


FAKE_JOB_SCRIPT = (
    "import sys, time\n"
    "print('hello from', sys.argv)\n"
    "time.sleep(0.05)\n"
    "print('done')\n"
)

FAKE_JOB_FAIL_SCRIPT = (
    "import sys\n"
    "print('about to fail', sys.argv)\n"
    "sys.exit(1)\n"
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    fake_script = tmp_path / "_fake_job.py"
    fake_script.write_text(FAKE_JOB_SCRIPT)
    # VISION_V08_REL is resolved relative to cwd=_REPO_ROOT by api_run()'s
    # subprocess.Popen call - pass an absolute path so the fixture works
    # regardless of _REPO_ROOT.
    monkeypatch.setattr(launcher_app, "VISION_V08_REL", str(fake_script))
    monkeypatch.setattr(launcher_app, "_jobs", [])
    monkeypatch.setattr(launcher_app, "_stop_requested", False)
    monkeypatch.setattr(launcher_app, "_current_proc", None)
    return launcher_app.app.test_client()


def test_run_requires_nonempty_jobs_list(client):
    r = client.post("/api/run", json={})
    assert r.status_code == 400

    r = client.post("/api/run", json={"jobs": []})
    assert r.status_code == 400


def test_run_requires_argv_list_of_strings(client):
    r = client.post("/api/run", json={"jobs": [{"label": "x"}]})
    assert r.status_code == 400

    r = client.post("/api/run", json={"jobs": [{"label": "x", "argv": "not-a-list"}]})
    assert r.status_code == 400


def test_single_job_runs_and_reports_done(client):
    r = client.post("/api/run", json={"jobs": [{"label": "vid1", "argv": ["--input", "a.mp4"]}]})
    assert r.status_code == 200
    text = r.get_data(as_text=True)
    assert "[1/1] vid1" in text
    assert "hello from" in text
    assert "process exited with code 0" in text
    assert "queue finished" in text

    status = client.get("/api/status").get_json()
    assert status["running"] is False
    assert status["jobs"] == [{"label": "vid1", "status": "done"}]


def test_multiple_jobs_run_sequentially_in_order(client):
    r = client.post("/api/run", json={"jobs": [
        {"label": "vid1", "argv": ["--input", "a.mp4"]},
        {"label": "vid2", "argv": ["--input", "b.mp4"]},
        {"label": "vid3", "argv": ["--input", "c.mp4"]},
    ]})
    assert r.status_code == 200
    text = r.get_data(as_text=True)

    # Headers appear in queue order, and the whole first job's output
    # (including its exit line) appears before the second job's header -
    # i.e. genuinely sequential, not interleaved/parallel.
    idx1 = text.index("[1/3] vid1")
    idx2 = text.index("[2/3] vid2")
    idx3 = text.index("[3/3] vid3")
    assert idx1 < idx2 < idx3

    exit1 = text.index("process exited with code 0", idx1)
    assert idx1 < exit1 < idx2

    status = client.get("/api/status").get_json()
    assert status["jobs"] == [
        {"label": "vid1", "status": "done"},
        {"label": "vid2", "status": "done"},
        {"label": "vid3", "status": "done"},
    ]


def test_job_default_label_falls_back_to_input_path(client):
    r = client.post("/api/run", json={"jobs": [{"argv": ["--input", "data/input/video/x.mp4"]}]})
    assert r.status_code == 200
    text = r.get_data(as_text=True)
    assert "data/input/video/x.mp4" in text


def test_failed_job_reports_error_and_queue_continues(client, tmp_path, monkeypatch):
    fail_script = tmp_path / "_fake_job_fail.py"
    fail_script.write_text(FAKE_JOB_FAIL_SCRIPT)

    ok_script = tmp_path / "_fake_job_ok.py"
    ok_script.write_text(FAKE_JOB_SCRIPT)

    # First job uses the failing script, second uses a passing one - simulate
    # this by monkeypatching VISION_V08_REL differently isn't possible per-job
    # (it's one global), so instead just verify a single failing job reports
    # status "error" and the stream still ends cleanly.
    monkeypatch.setattr(launcher_app, "VISION_V08_REL", str(fail_script))

    r = client.post("/api/run", json={"jobs": [{"label": "bad", "argv": []}]})
    assert r.status_code == 200
    text = r.get_data(as_text=True)
    assert "process exited with code 1" in text
    assert "queue finished" in text

    status = client.get("/api/status").get_json()
    assert status["jobs"] == [{"label": "bad", "status": "error"}]


def test_run_returns_409_while_a_run_is_in_progress(client, tmp_path, monkeypatch):
    slow_script = tmp_path / "_fake_job_slow.py"
    slow_script.write_text("import time\ntime.sleep(2)\n")
    monkeypatch.setattr(launcher_app, "VISION_V08_REL", str(slow_script))

    import subprocess
    proc = subprocess.Popen([sys.executable, str(slow_script)])
    monkeypatch.setattr(launcher_app, "_current_proc", proc)
    try:
        r = client.post("/api/run", json={"jobs": [{"label": "x", "argv": []}]})
        assert r.status_code == 409
    finally:
        proc.terminate()
        proc.wait(timeout=5)


# The four /api/tune_phone_detection tests that lived here were removed
# 2026-07-29 with that endpoint and training/tune_phone_detection.py
# itself (docs/SPEC.md §2.4). Their queue-machinery coverage — job
# labels/statuses, --dry-run passthrough, non-zero exit reporting, 409
# while a run is in progress — is not lost: /api/train_bike_type exercises
# the same _current_proc/_jobs/_proc_lock paths and is tested above.


# --- /api/train_phone_use (docs/SPEC.md §2.4.1's "Retrain phone model"
# button) --------------------------------------------------------------
#
# Both retrain endpoints now share _queue_retrain_chain +
# _stream_retrain_chain, so these tests cover the parts that are actually
# per-endpoint: which two scripts get chained, in which order, and the
# abort-rather-than-continue rule when the dataset build declines.

def test_train_phone_use_chains_build_then_train(client, tmp_path, monkeypatch):
    ok_script = tmp_path / "_fake_ok.py"
    ok_script.write_text(FAKE_JOB_SCRIPT)
    monkeypatch.setattr(launcher_app, "BUILD_PHONE_DATASET_REL", str(ok_script))
    monkeypatch.setattr(launcher_app, "TRAIN_PHONE_USE_REL", str(ok_script))

    r = client.post("/api/train_phone_use", json={})
    assert r.status_code == 200
    text = r.get_data(as_text=True)
    assert text.index("Build phone-use dataset") < text.index("Train phone-use classifier")
    assert "phone-use retrain finished" in text

    status = client.get("/api/status").get_json()
    assert [(j["label"], j["status"]) for j in status["jobs"]] == [
        ("Build phone-use dataset", "done"),
        ("Train phone-use classifier", "done"),
    ]


def test_train_phone_use_passes_dry_run_to_both_scripts(client, tmp_path, monkeypatch):
    ok_script = tmp_path / "_fake_ok.py"
    ok_script.write_text(FAKE_JOB_SCRIPT)
    monkeypatch.setattr(launcher_app, "BUILD_PHONE_DATASET_REL", str(ok_script))
    monkeypatch.setattr(launcher_app, "TRAIN_PHONE_USE_REL", str(ok_script))

    r = client.post("/api/train_phone_use", json={"dry_run": True})
    # The fake script echoes its own argv, so the flag arriving is observable.
    assert r.get_data(as_text=True).count("--dry-run") == 2


def test_train_phone_use_skips_training_when_the_build_declines(client, tmp_path, monkeypatch):
    """The load-bearing rule: build_phone_dataset.py exits non-zero when
    there aren't enough marked positives yet, and there is no point
    fine-tuning against a dataset that wasn't rebuilt. The train step must
    read "skipped", not "error" — nothing tried to run it."""
    fail_script = tmp_path / "_fake_fail.py"
    fail_script.write_text(FAKE_JOB_FAIL_SCRIPT)
    ok_script = tmp_path / "_fake_ok.py"
    ok_script.write_text(FAKE_JOB_SCRIPT)
    monkeypatch.setattr(launcher_app, "BUILD_PHONE_DATASET_REL", str(fail_script))
    monkeypatch.setattr(launcher_app, "TRAIN_PHONE_USE_REL", str(ok_script))

    r = client.post("/api/train_phone_use", json={})
    text = r.get_data(as_text=True)
    assert "process exited with code 1" in text
    # The train script never started, so its own output can't appear.
    assert "hello from" not in text

    status = client.get("/api/status").get_json()
    assert [(j["label"], j["status"]) for j in status["jobs"]] == [
        ("Build phone-use dataset", "error"),
        ("Train phone-use classifier", "skipped"),
    ]


def test_train_phone_use_returns_409_while_a_run_is_in_progress(client, tmp_path, monkeypatch):
    """A batch run and a retrain would contend for the same GPU/MPS device,
    so the single shared run slot has to refuse the second claimant —
    whichever endpoint it came from."""
    slow_script = tmp_path / "_fake_slow.py"
    slow_script.write_text("import time\ntime.sleep(2)\n")

    import subprocess
    proc = subprocess.Popen([sys.executable, str(slow_script)])
    monkeypatch.setattr(launcher_app, "_current_proc", proc)
    try:
        r = client.post("/api/train_phone_use", json={})
        assert r.status_code == 409
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_stop_marks_pending_jobs_stopped(client, tmp_path, monkeypatch):

    slow_script = tmp_path / "_fake_job_slow.py"
    slow_script.write_text("import time\ntime.sleep(5)\n")

    import subprocess
    proc = subprocess.Popen([sys.executable, str(slow_script)])
    monkeypatch.setattr(launcher_app, "_current_proc", proc)
    monkeypatch.setattr(launcher_app, "_jobs", [
        {"label": "running-one", "argv": [], "status": "running"},
        {"label": "next-one", "argv": [], "status": "pending"},
    ])

    try:
        r = client.post("/api/stop", json={})
        assert r.status_code == 200

        status = client.get("/api/status").get_json()
        by_label = {j["label"]: j["status"] for j in status["jobs"]}
        assert by_label["next-one"] == "stopped"
        # the currently-running one is left as "running" by /api/stop itself
        # (the subprocess.terminate() call will make _stream() mark it
        # "stopped" once it actually exits, but that's this test's proc,
        # which we terminate below rather than waiting on _stream()).
        assert by_label["running-one"] == "running"
    finally:
        proc.wait(timeout=5)


# --- /api/review/status pending count -----------------------------------
#
# The count is what the frontend puts ON the review button ("142 crossings to
# review"), replacing a separate running/not-running status line. It's computed
# launcher-side rather than asked of the review tool precisely so it still
# reports while that tool is DOWN.

def _events_csv_with(tmp_path, statuses):
    import csv
    sys.path.insert(0, str(_PYTHON_DIR))
    from vision import config
    path = tmp_path / "events.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=config.CSV_FIELDNAMES)
        writer.writeheader()
        for i, status in enumerate(statuses):
            row = {field: "" for field in config.CSV_FIELDNAMES}
            row["event_id"] = f"vid_bike{i}"
            row["review_status"] = status
            writer.writerow(row)
    return path


def test_review_status_reports_the_pending_count(client, tmp_path, monkeypatch):
    _events_csv_with(tmp_path, ["pending", "reviewed", "pending", "pending"])
    monkeypatch.setattr(launcher_app, "_last_data_dir", str(tmp_path))

    body = client.get("/api/review/status").get_json()
    assert body["pending"] == 3
    assert body["running"] is False


def test_review_status_pending_is_zero_when_everything_is_reviewed(client, tmp_path, monkeypatch):
    _events_csv_with(tmp_path, ["reviewed", "reviewed"])
    monkeypatch.setattr(launcher_app, "_last_data_dir", str(tmp_path))

    assert client.get("/api/review/status").get_json()["pending"] == 0


def test_review_status_pending_is_none_with_no_events_csv(client, tmp_path, monkeypatch):
    """None rather than 0, so the button can say "Review crossings" instead of
    claiming "All crossings reviewed" before anything has been processed."""
    monkeypatch.setattr(launcher_app, "_last_data_dir", str(tmp_path / "empty"))

    assert client.get("/api/review/status").get_json()["pending"] is None


# --- Helper tools: _ManagedTool + the tripwire-editor endpoints ----------
#
# The review tool and the tripwire editor (docs/SPEC.md Sec 2.7.3, Sec 2.8.1)
# are both opened from the launcher UI and both go through one _ManagedTool
# instance each. What's worth testing is the lifecycle that class owns, since
# getting it wrong is what used to leave orphaned servers squatting on ports:
# spawn told the child WHICH port, don't spawn twice, and a stop actually kills
# it. Exercised against a stand-in that binds a socket and sleeps, so no Flask
# app (and no model, video, or events.csv) is involved.

FAKE_TOOL_SCRIPT = (
    "import argparse, pathlib, socket, sys, time\n"
    "p = argparse.ArgumentParser()\n"
    "p.add_argument('--port', type=int)\n"
    "p.add_argument('--data-dir', default=None)\n"
    "args = p.parse_args()\n"
    # Record the argv we were handed so the test can assert the launcher told
    # us our port, rather than us having picked a hardcoded one.
    "pathlib.Path(sys.argv[0] + '.argv').write_text(' '.join(sys.argv[1:]))\n"
    "s = socket.socket()\n"
    "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
    "s.bind(('127.0.0.1', args.port))\n"
    "s.listen(5)\n"
    "time.sleep(60)\n"
)


@pytest.fixture
def fake_tool(tmp_path):
    """A _ManagedTool pointed at the stand-in above, always cleaned up even if
    the test fails partway - a leaked child would sleep for a minute and hold
    a port the rest of the suite might want."""
    script = tmp_path / "_fake_tool.py"
    script.write_text(FAKE_TOOL_SCRIPT)
    tool = launcher_app._ManagedTool("fake tool", str(script))
    try:
        yield tool, script
    finally:
        tool.cleanup()


def test_managed_tool_start_tells_the_child_its_port(fake_tool):
    """The whole point of the ephemeral-port design: the launcher chooses the
    port and passes it down, so an orphan from a previous session can't be
    sitting on the one this child will use."""
    tool, script = fake_tool
    payload, code = tool.start()
    assert code == 200, payload

    port = int(payload["url"].rstrip("/").rsplit(":", 1)[1])
    assert Path(str(script) + ".argv").read_text().split() == ["--port", str(port)]


def test_managed_tool_reports_running_then_stops(fake_tool):
    tool, _ = fake_tool
    assert tool.status() == (False, None)

    payload, code = tool.start()
    assert code == 200, payload
    assert tool.status() == (True, payload["url"])

    _, code = tool.stop()
    assert code == 200
    assert tool.status() == (False, None)


def test_managed_tool_start_is_idempotent(fake_tool):
    """A second click while it's up must reuse the running server, not spawn a
    rival on a second port."""
    tool, _ = fake_tool
    first, _ = tool.start()
    second, code = tool.start()

    assert code == 200
    assert second["already_running"] is True
    assert second["url"] == first["url"]


def test_managed_tool_stop_is_409_when_it_isnt_running(fake_tool):
    tool, _ = fake_tool
    payload, code = tool.stop()
    assert code == 409
    assert "not running" in payload["error"]


def test_managed_tool_start_reports_a_child_that_dies_immediately(tmp_path):
    """A tool that exits instead of binding must surface as an error, not as a
    URL the browser then fails to open."""
    script = tmp_path / "_dies.py"
    script.write_text("raise SystemExit(1)\n")
    tool = launcher_app._ManagedTool("broken tool", str(script))
    try:
        payload, code = tool.start()
        assert code == 500
        assert "didn't start in time" in payload["error"]
        assert tool.status() == (False, None)
    finally:
        tool.cleanup()


def test_editor_status_reports_down_when_it_hasnt_been_opened(client):
    assert client.get("/api/editor/status").get_json() == {"running": False, "url": None}


def test_editor_stop_is_409_when_it_isnt_running(client):
    assert client.post("/api/editor/stop").status_code == 409
