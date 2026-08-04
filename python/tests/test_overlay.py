"""Tests for vision/overlay.py — the two drawing helpers left after the
2026-07-29 phone-heuristic removal (docs/SPEC.md §2.4): `draw_hud_panel`
(fixed top-left running-total counters) and `draw_alert_banner` (the big
"WRONG WAY!" label).

Deliberately light smoke/contract tests, not pixel-perfect rendering
tests — cv2 drawing itself is trusted; what's worth locking down is that
each helper runs without raising across the input shapes it actually sees
(a range of frame sizes, zero counts, a banner anchored hard against a
frame edge), since the panel-geometry math is the part that could
plausibly break on an out-of-bounds slice.

This file used to be ~215 lines covering `draw_debug_panel`'s SEALED BY
tally and LIVE SIGNALS spreadsheet, `_signal_color`/`_signal_readout_map`/
`_signal_row_plan`, and `draw_config_panel` — all of which were the phone
heuristic's on-video explanation surface and are gone with it.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import overlay


def _blank_frame(w=1920, h=1080):
    return np.zeros((h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("w,h", [
    (1920, 1080),   # the anchor resolution the type scale is tuned at
    (3840, 2160),   # 4K source footage — scale factor > 1
    (640, 360),     # small frame — exercises _scale_for's 0.6x clamp
])
def test_draw_hud_panel_runs_at_any_frame_size(w, h):
    frame = _blank_frame(w, h)
    overlay.draw_hud_panel(frame, 3, 1, 2)
    assert frame.any(), "panel should have drawn something"


def test_draw_hud_panel_runs_with_zero_counts():
    """The state every run starts in — and, with the heuristic removed and
    the trained classifier not yet wired in, the state `num_phone_users`
    stays in for a whole run (see that function's docstring)."""
    frame = _blank_frame()
    overlay.draw_hud_panel(frame, 0, 0, 0)
    assert frame.any()


def test_draw_alert_banner_runs_above_and_below_anchor():
    frame = _blank_frame()
    overlay.draw_alert_banner(frame, 100, 200, "WRONG WAY!")
    overlay.draw_alert_banner(frame, 100, 400, "WRONG WAY!", above=False)
    assert frame.any()


@pytest.mark.parametrize("anchor_x,anchor_y", [
    (0, 0),          # top-left corner — panel would extend off two edges
    (1900, 1070),    # bottom-right — panel would extend past both bounds
    (-50, -50),      # fully negative anchor
])
def test_draw_alert_banner_tolerates_anchors_at_frame_edges(anchor_x, anchor_y):
    """A bike box tracked right up against the frame edge puts the banner's
    panel partly outside the frame — `_draw_panel` clamps to the frame's
    own bounds specifically so that can't raise on an out-of-bounds slice."""
    frame = _blank_frame()
    overlay.draw_alert_banner(frame, anchor_x, anchor_y, "WRONG WAY!")


# --- Typeface (docs/SPEC.md — 2026-07-29 overlay font pass) -------------
#
# Burned-in text is drawn in IBM Plex Mono via Pillow, because cv2.putText can
# only use OpenCV's built-in Hershey fonts and this build has no cv2.freetype.
# The two properties that matter: the panel behind the text is sized by the
# SAME renderer that draws it, and a missing font degrades instead of raising.

def test_overlay_uses_the_real_typeface(tmp_path):
    overlay._font_cache.clear()
    font = overlay._pil_font(1.0)
    assert font is not None, "expected the vendored TTF to load"
    assert font.getname()[0] == "IBM Plex Mono"


def test_text_measurement_agrees_with_what_gets_drawn():
    """Measuring with one font and drawing with another is exactly how text
    ends up overflowing its own background panel, so the measurement helper
    has to route through the same renderer."""
    overlay._font_cache.clear()
    scale, thickness = overlay._scale_for(1080)["hud"]
    w, h = overlay._text_size("Confirmed Riders: 42", scale, thickness)

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    overlay._put_text(frame, "Confirmed Riders: 42", (100, 500),
                      scale, (255, 255, 255), thickness)
    painted = np.argwhere((frame != 0).any(axis=2))
    ys, xs = painted[:, 0], painted[:, 1]
    # Everything drawn falls inside the box that was measured for it.
    assert xs.min() >= 100 - thickness - 2
    assert xs.max() <= 100 + w + thickness + 2
    assert ys.min() >= 500 - h - thickness - 2
    assert ys.max() <= 500 + thickness + 2


def test_hud_text_fits_inside_its_own_panel():
    """Deliberately derives nothing from the padding constants — it asserts the
    property that actually matters (no glyph escapes the panel drawn behind it),
    so retuning the padding can't break the test without breaking the layout."""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    overlay.draw_hud_panel(frame, 42, 7, 3)

    # The panel is a translucent tint, so on a black frame every non-zero pixel
    # is either panel or text; the text is exactly the two accent colours.
    lit = np.argwhere((frame != 0).any(axis=2))
    text_mask = np.zeros(frame.shape[:2], dtype=bool)
    for role in ("accent", "accent_dim"):
        text_mask |= (frame == np.array(overlay.PALETTE[role], dtype=np.uint8)).all(axis=2)
    text = np.argwhere(text_mask)
    assert len(text) > 0, "no text drawn"

    # Text is strictly inside the lit (panel) region on every side.
    assert text[:, 1].min() > lit[:, 1].min(), "text touches the panel's left edge"
    assert text[:, 1].max() < lit[:, 1].max(), "text overflows the panel's right edge"
    assert text[:, 0].max() <= lit[:, 0].max()


def test_missing_font_falls_back_instead_of_raising(monkeypatch):
    """A cosmetic overlay must never be able to kill a multi-hour run."""
    overlay._font_cache.clear()
    monkeypatch.setattr(overlay.config, "OVERLAY_FONT_PATHS",
                        {"regular": "/nope/not-a-font.ttf", "bold": "/nope/also-not.ttf"})
    assert overlay._pil_font(1.0) is None

    frame = np.zeros((200, 600, 3), dtype=np.uint8)
    overlay.draw_hud_panel(frame, 1, 2, 3)          # must not raise
    assert (frame != 0).any(), "fallback renderer drew nothing"
    overlay._font_cache.clear()


def test_font_load_failure_is_cached_not_retried(monkeypatch):
    """Otherwise a missing font logs and re-attempts an open on every frame of
    every video."""
    overlay._font_cache.clear()
    calls = []

    def counting_truetype(path, size):
        calls.append(path)
        raise OSError("nope")

    import PIL.ImageFont
    monkeypatch.setattr(PIL.ImageFont, "truetype", counting_truetype)
    for _ in range(5):
        overlay._pil_font(1.0)
    assert len(calls) == 1, f"font load attempted {len(calls)} times, expected 1"
    overlay._font_cache.clear()


def test_text_partly_off_frame_does_not_raise():
    overlay._font_cache.clear()
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    scale, thickness = overlay._scale_for(1080)["hud"]
    # Origin beyond both edges, and negative — the ROI slice must clamp.
    overlay._put_text(frame, "WRONG WAY!", (190, 10), scale, (0, 0, 255), thickness)
    overlay._put_text(frame, "WRONG WAY!", (-500, -500), scale, (0, 0, 255), thickness)


def test_hud_draws_labels_and_values_in_different_weights():
    """The counter hierarchy: the label recedes (regular, dim blue) and the
    number lands (semibold, bright blue). Both weights of a monospace family
    share one advance width, which is what lets the value start exactly at the
    label's measured width — so this also guards that alignment."""
    overlay._font_cache.clear()
    scale, thickness = overlay._scale_for(1080)["hud"]
    regular = overlay._pil_font(scale, "regular")
    bold = overlay._pil_font(scale, "bold")
    assert regular.getname()[1] != bold.getname()[1], "expected two distinct weights"
    assert regular.getlength("Confirmed Riders: ") == bold.getlength("Confirmed Riders: ")

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    overlay.draw_hud_panel(frame, 42, 7, 3)
    painted = frame[(frame != 0).any(axis=2)]
    # Both brightnesses of the one accent hue are present.
    assert (painted == np.array(overlay.PALETTE["accent"], dtype=np.uint8)).all(axis=1).any()
    assert (painted == np.array(overlay.PALETTE["accent_dim"], dtype=np.uint8)).all(axis=1).any()


def test_overlay_text_has_no_outline_pass():
    """The dark stroke behind every glyph is gone — the translucent panel does
    that job now. Drawn on a black frame a stroke is invisible, so this checks
    on a WHITE frame, where an outline would leave dark pixels."""
    overlay._font_cache.clear()
    scale, thickness = overlay._scale_for(1080)["hud"]
    frame = np.full((300, 900, 3), 255, dtype=np.uint8)
    overlay._put_text(frame, "Confirmed", (40, 150), scale,
                      overlay.PALETTE["accent"], thickness)
    drawn = frame.reshape(-1, 3)
    near_black = (drawn.max(axis=1) < 60).sum()
    assert near_black == 0, f"{near_black} dark pixels — an outline is still being drawn"


def test_bike_tag_scales_with_frame_height():
    """The bug this replaced: run_vision.py drew the ID with a fixed cv2 scale
    of 0.5 regardless of resolution, so a 4K frame got the same tiny text as a
    540p one. Everything drawn through overlay.py scales with the frame."""
    small = overlay._scale_for(1080)["tag"][0]
    large = overlay._scale_for(2160)["tag"][0]
    assert large == pytest.approx(small * 2, rel=0.01)


def test_size_ramp_is_tight_and_ordered():
    """banner > hud > tag, but within a narrow band — the old ramp had the
    counters at 1.4 and the tags effectively at 0.5, which is what made one
    unreadable and the other overbearing."""
    s = overlay._scale_for(1080)
    banner, hud, tag = s["banner"][0], s["hud"][0], s["tag"][0]
    assert banner > hud > tag
    assert banner / tag < 2.0, "ramp is too wide to read as one system"


def test_bike_box_and_hud_share_one_accent_colour():
    """The point of the recolour: the HUD should read as a readout OF the boxes,
    which only works if it's literally the same colour."""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    overlay.draw_bike_box(frame, (400, 400, 600, 700), 7)
    box_pixels = frame[(frame != 0).any(axis=2)]
    accent = np.array(overlay.PALETTE["accent"], dtype=np.uint8)
    assert (box_pixels == accent).all(axis=1).any()

    hud = np.zeros((1080, 1920, 3), dtype=np.uint8)
    overlay.draw_hud_panel(hud, 1, 2, 3)
    hud_pixels = hud[(hud != 0).any(axis=2)]
    assert (hud_pixels == accent).all(axis=1).any()


def test_bike_tag_drops_below_the_box_when_there_is_no_room_above():
    """A bike tracked at the very top of the frame would otherwise have its tag
    drawn off-frame and silently lost."""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    overlay.draw_bike_box(frame, (300, 2, 500, 300), 12)
    painted = np.argwhere((frame != 0).any(axis=2))
    # Something was drawn below the box's top edge, i.e. the tag moved down.
    assert painted[:, 0].max() > 2


def test_wrong_way_banner_does_not_cover_the_bike_tag():
    """The regression this fixes: the banner and the ID tag both anchored a few
    pixels above the box's top edge, so the banner sat directly on top of the
    tag — hiding the ID of the one bike you most want to identify. draw_bike_box
    reports a safe y and the caller stacks above it."""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    stack_above = overlay.draw_bike_box(frame, (400, 500, 600, 800), 2219, wrong_way=True)
    tag_rows = set(np.argwhere((frame != 0).any(axis=2))[:, 0])

    banner_only = np.zeros((1080, 1920, 3), dtype=np.uint8)
    overlay.draw_alert_banner(banner_only, 400, stack_above, "WRONG WAY!")
    banner_rows = set(np.argwhere((banner_only != 0).any(axis=2))[:, 0])

    # The banner (panel included) occupies rows strictly above the tag's.
    assert max(banner_rows) < min(r for r in tag_rows if r < 500), (
        "banner overlaps the bike tag"
    )


def test_panel_tints_exactly_its_requested_rectangle():
    """The panel blends only its own ROI rather than the whole frame (that cost
    ~5ms/frame on 4K, tinting 8.3M pixels to change ~0.3M). Asserts the tinted
    region is exactly w x h and that nothing outside it moved — the old
    full-frame version also overdrew by 1px via cv2.rectangle's inclusive
    corners, which this no longer does."""
    frame = np.full((400, 600, 3), 200, dtype=np.uint8)
    overlay._draw_panel(frame, 50, 30, 200, 100, alpha=0.6)

    changed = np.argwhere((frame != 200).any(axis=2))
    assert changed[:, 0].min() == 30 and changed[:, 0].max() == 30 + 100 - 1
    assert changed[:, 1].min() == 50 and changed[:, 1].max() == 50 + 200 - 1


def test_panel_clamps_to_the_frame_without_raising():
    frame = np.full((200, 300, 3), 128, dtype=np.uint8)
    overlay._draw_panel(frame, -40, -40, 100, 100)     # off the top-left
    overlay._draw_panel(frame, 280, 180, 100, 100)     # off the bottom-right
    overlay._draw_panel(frame, 500, 500, 50, 50)       # entirely outside
    assert frame.shape == (200, 300, 3)
