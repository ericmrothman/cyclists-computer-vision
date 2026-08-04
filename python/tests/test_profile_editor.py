"""Regression tests for the tripwire editor (docs/SPEC.md Sec 2.8.1).

Covers only what changed when this tool stopped being a standalone thing you
started by hand and became something the batch launcher can open as a tracked
subprocess (Sec 2.8.3): the `--port` flag, the shared type layer it now serves,
and the reloader being off. Its actual editing behaviour - frame extraction,
profile validation on save - is unchanged and untested here; save-time
validation is `vision.camera_profile.validate_profile`, which
tests/test_triplines.py already covers directly.
"""

import sys
from pathlib import Path

import pytest

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from tools.profile_editor import app as editor_app  # noqa: E402


@pytest.fixture
def client():
    return editor_app.app.test_client()


def test_port_defaults_to_5050(monkeypatch):
    """Running it by hand is unchanged - the flag exists for the launcher."""
    monkeypatch.setattr(sys, "argv", ["app.py"])
    assert editor_app._parse_args().port == 5050


def test_port_is_overridable(monkeypatch):
    """This is how the launcher hands it a fresh ephemeral port instead of
    letting it sit on a fixed one (see run_launcher/app.py's _ManagedTool)."""
    monkeypatch.setattr(sys, "argv", ["app.py", "--port", "5199"])
    assert editor_app._parse_args().port == 5199


def test_launched_without_the_debug_reloader():
    """Werkzeug's reloader forks a child on startup. When this app is a
    subprocess handle the launcher is tracking, that fork orphans the handle -
    terminating the parent would leave the real server running. Asserted
    against the source because the alternative is actually starting a server."""
    src = Path(editor_app.__file__).read_text()
    assert "use_reloader=False" in src


def test_shared_static_route_serves_the_type_stylesheet(client):
    """The fonts and type tokens are shared with the other two tools rather
    than copied per-tool (see tools/_shared/static/type.css); each app needs
    its own /shared/ route because Flask's built-in static route only covers
    the tool's own folder."""
    r = client.get("/shared/type.css")
    assert r.status_code == 200
    assert b"--font-mono" in r.data


def test_shared_fonts_are_served_too(client):
    """The @font-face urls in type.css are relative to it, so they resolve
    through this same route - if it only served the stylesheet, every weight
    would silently fall back to a system face."""
    r = client.get("/shared/fonts/IBMPlexMono-Regular.woff2")
    assert r.status_code == 200


def test_index_links_the_shared_type_layer_before_its_own_sheet(client):
    """Order matters: editor.css consumes the custom properties type.css
    defines."""
    html = client.get("/").get_data(as_text=True)
    assert "/shared/type.css" in html
    assert html.index("/shared/type.css") < html.index("editor.css")
