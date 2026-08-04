"""All cv2 drawing helpers: the top-left HUD counter panel and the big
"WRONG WAY!" alert banner.

Nothing in this module computes signals or makes decisions — it only
draws onto `annotated_frame` given values decided elsewhere. In
particular, this module is the ONLY place that ever picks a color, a
section header, or a font size: callers hand it structured facts (a
count, a label, a color role), never pre-rendered text or colors.

--- Shared visual design system ---
Every helper below draws through the same small set of primitives
(`PALETTE`, `_scale_for`, `_draw_panel`, `_put_text`) so the
counters, banners, and panels read as one cohesive visual language
instead of independently-tuned styles bolted on over time (this used to
be a real problem here — see git history/docs/SPEC.md's 2026-07-29
changelog entry for `draw_hud_counters` alone needing a consistency
pass; this system generalizes that fix to every helper in the module).
Font sizes/line heights scale with the frame's own height (anchored at
1080p) so an overlay drawn on 4K source footage isn't comically tiny
relative to the frame.

--- 2026-07-29: phone-heuristic overlays removed ---
This module used to be much larger, because it also rendered the
explanation surface for the pose-geometry phone heuristic (docs/SPEC.md
§2.4): a pose skeleton per rider, a "SEALED BY" tier tally, a LIVE
SIGNALS spreadsheet of per-rider signal internals (one column per
on-screen bike_id), a top-right panel burning the live phone thresholds
into the footage, and a "PHONE USAGE!" banner. All of it was gated behind
`--phone-debug` and all of it existed to explain a decision this pipeline
no longer makes per-frame — phone use is now judged by a trained
classifier over each crossing's finished evidence clip, and the place to
inspect THAT decision is the review tool (§2.7.3) plus the classifier's
own `metrics.json` (§2.5.5), not burned-in video overlays. Removed
wholesale along with the heuristic; `draw_debug_panel` collapsed back to
`draw_hud_panel`, which is just the counters.
"""

import logging

import cv2
import numpy as np

from . import config

logger = logging.getLogger(__name__)

# Fallback only — see _pil_font below. cv2.putText can't load a TTF, so the
# real typeface is rendered through Pillow; this is what gets used if that
# font can't be loaded for any reason.
_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Every text call still takes a cv2-style `scale` (see _scale_for), because
# all of this module's layout arithmetic — line heights, panel padding,
# baseline offsets — was written in those units. This converts one to a Pillow
# pixel size. The value is approximate on purpose: nothing needs to match
# Hershey's metrics, because panels are sized from MEASURED text (_text_size)
# using the same font that draws it. Change it to make the overlay text
# bigger or smaller overall; the panels follow.
_SCALE_TO_PX = 26

# {(px_size, weight): ImageFont} — loading a TTF is slow enough to matter when
# it would otherwise happen several times per frame, and _scale_for only ever
# yields a handful of distinct sizes per run. `False` means "already tried and
# failed", so a missing font doesn't retry on every frame of a long run.
_font_cache = {}


def _pil_font(scale, weight="regular"):
    """The Pillow font for a given cv2-style scale and weight, or None to fall
    back to cv2's built-in Hershey font.

    Never raises. Burned-in overlay text is cosmetic, and a missing or
    unreadable font file must not be able to kill a multi-hour batch run —
    same "degrade, don't raise" contract as the classifiers
    (vision/phone_classifier.py). The first failure is logged once and then
    cached, so it doesn't spam a log line per frame."""
    px = max(8, int(round(scale * _SCALE_TO_PX)))
    key = (px, weight)
    if key in _font_cache:
        return _font_cache[key] or None
    path = config.OVERLAY_FONT_PATHS.get(weight, config.OVERLAY_FONT_PATHS["regular"])
    try:
        from PIL import ImageFont
        font = ImageFont.truetype(path, px)
    except Exception:
        logger.warning(
            "Could not load overlay font %s — falling back to OpenCV's built-in "
            "font for burned-in text this run.", path,
        )
        font = False
    _font_cache[key] = font
    return font or None


def _text_size(text, scale, thickness=1, weight="regular"):
    """`(width, height_above_baseline)` for a string, measured with whichever
    renderer will actually draw it.

    Callers use this to size the panel behind their text, so it MUST agree
    with `_put_text` — measuring with cv2 and drawing with Pillow is exactly
    how you get text overflowing its own background."""
    font = _pil_font(scale, weight)
    if font is None:
        (w, h), _ = cv2.getTextSize(text, _FONT, scale, thickness)
        return w, h
    # anchor="ls" = origin at the left end of the BASELINE, which is what
    # cv2.putText's `org` means too — so every existing baseline calculation in
    # this module stays valid. `top` is negative (above the baseline).
    left, top, right, _bottom = font.getbbox(text, anchor="ls")
    return int(right - left), int(-top)

# BGR (cv2 convention). Semantic roles, not raw color names, so every
# helper below asks for "the alert color" / "the ok color" rather than
# hardcoding a tuple itself — one place to retune the whole overlay's
# palette.
PALETTE = {
    "ok": (90, 220, 90),          # green  — under threshold / not fired
    "alert": (60, 60, 235),       # red    — over threshold / fired
    "warn": (0, 200, 255),        # gold   — wrong-way / caution
    "neutral": (255, 255, 255),   # white  — plain informational text
    "muted": (150, 150, 150),     # gray   — "n/a" / signal unavailable
    "header": (255, 210, 90),     # panel section headers
    "panel_bg": (20, 20, 20),     # near-black panel background
    # The project's blue, used for every structural marking: bike boxes, the
    # per-bike ID tags, and the HUD counters. Sharing one colour across all
    # three is what makes the HUD read as a readout OF the boxes rather than as
    # unrelated chrome sitting on top of them.
    #
    # Named "orange" here until 2026-07-29 and drawn as such in comments, which
    # was simply wrong: these tuples are BGR, so (255, 165, 0) is B=255 G=165
    # R=0 — an azure blue, which is what it has always rendered as on screen.
    #
    # Two brightnesses, one hue: the dim one recedes to a label, the bright one
    # is the number you're actually reading. That leaves HUE free to mean
    # something again — "alert" is still the only red on screen.
    "accent": (255, 165, 0),      # bright azure — boxes, ID tags, HUD numbers
    "accent_dim": (200, 140, 30), # recessed same-hue blue — HUD labels
}


def _scale_for(frame_height):
    """`(font_scale, thickness)` per text ROLE, anchored at 1080p and scaled by
    the actual frame height — an overlay on 4K footage should look
    proportionally the same as one on 1080p, not comically tiny. Clamped at the
    low end (0.6x) so a much-smaller-than-1080p frame stays legible.

    Named by role rather than by size, so a caller asks for "a bike tag" and
    gets whatever that's currently worth. Three steps, deliberately close
    together — a tight ramp:

      banner  the WRONG WAY! alert. Biggest, because interrupting is its job.
      hud     the top-left counters.
      tag     the per-bike ID label riding above each box.

    Retuned 2026-07-29. The old ramp was 1.4 / 0.55 / 0.42 with only the first
    ever used, and the bike IDs weren't in it at all — run_vision.py drew them
    with a hardcoded scale of 0.5 that never scaled with the frame, so on 4K
    footage the counters were enormous while the IDs were unreadable. Pulling
    the top down and the tags up puts everything in one legible range."""
    k = max(0.6, frame_height / 1080.0)
    return {
        "banner": (1.1 * k, max(2, round(2 * k))),
        "hud": (0.85 * k, max(1, round(2 * k))),
        "tag": (0.6 * k, max(1, round(2 * k))),
    }


def _draw_panel(frame, x, y, w, h, alpha=0.6, color=None):
    """Shared translucent panel background primitive — every panel/
    banner in this module draws its background through this one
    function, clamped to the frame's own bounds so a panel positioned
    near an edge never raises on
    an out-of-bounds slice."""
    color = color or PALETTE["panel_bg"]
    frame_h, frame_w = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame_w, x + w), min(frame_h, y + h)
    if x1 <= x0 or y1 <= y0:
        return

    # Blend ONLY the panel's own rectangle. This used to copy the entire frame,
    # draw the rect onto the copy, and addWeighted the two full frames together
    # — so tinting a ~940x290 panel did 8.3M pixels of work per call on 4K
    # footage, every frame. Outside the rectangle that blend was mixing the
    # frame with an identical copy of itself, i.e. computing nothing, and it
    # cost ~5ms/frame, more than every piece of text in this module combined.
    #
    # One deliberate 1px behaviour change: the old version filled via
    # cv2.rectangle(thickness=-1), which is INCLUSIVE of both corner pixels, so
    # a panel asked for at 400x200 was actually drawn 401x201. This slice draws
    # exactly the requested w x h. Everything inside is bit-for-bit the same;
    # the only difference is that one extra row and column no longer get tinted.
    roi = frame[y0:y1, x0:x1]
    tint = np.empty_like(roi)
    tint[:] = color
    cv2.addWeighted(tint, alpha, roi, 1 - alpha, 0, dst=roi)


def _put_text(frame, text, pos, scale, color, thickness=1, weight="regular"):
    """Draw one string. Every piece of overlay text in this module goes through
    here, so the typeface, weight handling and renderer choice live in one
    place.

    Was `_put_text_outlined`: it used to draw a fat dark pass behind every
    string for legibility over bright footage. That's gone (2026-07-29) — the
    translucent panel each caller already draws behind its text does the same
    job without the outline's cost, which is that a heavy stroke thickens the
    glyphs and flattens the weight difference between a label and its value.
    Anything drawn WITHOUT a panel behind it would want the outline back."""
    font = _pil_font(scale, weight)
    if font is None:
        # Hershey has no weights, so approximate one with stroke thickness.
        cv_thickness = thickness + 1 if weight == "bold" else thickness
        cv2.putText(frame, text, pos, _FONT, scale, color, cv_thickness, cv2.LINE_AA)
        return
    _put_text_pil(frame, text, pos, font, color)


def _put_text_pil(frame, text, pos, font, color):
    """Draw one string into `frame` (a BGR numpy array, modified in place)
    with Pillow, so a real TTF can be used.

    Only the text's own bounding box is round-tripped through Pillow, not the
    whole frame. That matters: this is called several times per frame for the
    whole length of a video, and converting a full 1080p/4K frame each time
    would be a real cost, whereas a counter-sized patch is nothing.

    NOTE ON COLOUR — this looks like a bug and isn't. The array is BGR and
    Pillow will treat it as RGB, but neither actually inspects the channel
    meanings: Pillow writes the three bytes of `fill` in order, and cv2 reads
    the same three bytes in order. So passing this module's BGR palette tuple
    straight through puts the right byte in the right place. Reversing it here
    is what would break it."""
    from PIL import Image, ImageDraw

    x, y = int(pos[0]), int(pos[1])
    left, top, right, bottom = font.getbbox(text, anchor="ls")

    frame_h, frame_w = frame.shape[:2]
    # 1px of slack each way so antialiased edge pixels aren't clipped.
    x0, y0 = max(0, x + int(left) - 1), max(0, y + int(top) - 1)
    x1, y1 = min(frame_w, x + int(right) + 2), min(frame_h, y + int(bottom) + 2)
    if x1 <= x0 or y1 <= y0:
        return  # entirely off-frame

    # ascontiguousarray because a numpy slice is a strided view, which
    # Image.fromarray can't take directly.
    patch = np.ascontiguousarray(frame[y0:y1, x0:x1])
    image = Image.fromarray(patch)
    ImageDraw.Draw(image).text(
        (x - x0, y - y0), text, font=font, anchor="ls",
        fill=tuple(int(c) for c in color),
    )
    frame[y0:y1, x0:x1] = np.asarray(image)


def draw_alert_banner(frame, anchor_x, anchor_y, label, color=None, above=True):
    """Draw a big, bold label with a dark panel behind it, so it reads as
    an eye-catching alert over busy footage.

    CURRENTLY UNCALLED (2026-07-29). This drew the "WRONG WAY!" alert until the
    per-bike labels became a stack of solid chips (see draw_bike_box) — a
    full-width banner alongside chips read as two different design languages on
    one frame, and it also had to be manually kept from landing on top of the ID
    tag. Wrong-way is now a red chip in that stack. Kept because it is the only
    thing here that renders a frame-level callout, which is a shape this overlay
    will want again (a "SEGMENT 3/12" or "TRIPLINE MISSING" notice has no box to
    hang a chip on), and because deleting and re-deriving it is pure churn.

    `anchor_y` bounds the whole banner — PANEL INCLUDED — rather than being the
    text's baseline: with `above=True` nothing is drawn below `anchor_y`, and
    with `above=False` nothing is drawn above it. That's the contract callers
    actually want, and getting it wrong is what let this banner sit on top of
    the per-bike ID tag (run_vision.py stacks the two; see draw_bike_box). A
    baseline-anchored version silently extended 8px of panel past its own
    anchor, so "put it above the tag" wasn't enough to keep it off the tag.

    Clamped so a banner near the top of the frame slides down into view rather
    than being drawn off-screen.
    """
    color = color or PALETTE["alert"]
    scale, thickness = _scale_for(frame.shape[0])["banner"]
    text_w, text_h = _text_size(label, scale, thickness, weight="bold")

    pad_y = 8          # panel padding above the ascender / below the baseline
    panel_h = text_h + pad_y * 2

    if above:
        panel_top = anchor_y - panel_h
    else:
        panel_top = anchor_y
    panel_top = max(0, min(panel_top, frame.shape[0] - panel_h))
    text_y = panel_top + pad_y + text_h

    _draw_panel(frame, anchor_x - 5, panel_top, text_w + 10, panel_h, alpha=0.7)
    _put_text(frame, label, (anchor_x, text_y), scale, color, thickness, weight="bold")


# --- Top-left HUD counter panel -----------------------------------------


def draw_hud_panel(frame, num_riders, num_wrong_way, num_phone_users):
    """Fixed top-left panel of running-total counters, drawn every frame.

    `num_phone_users` is whatever the caller counted from events.csv state
    (see run_vision.py) — this module has no opinion on how phone use is
    decided, and as of 2026-07-29 nothing in the per-frame pipeline decides
    it at all (docs/SPEC.md §2.4). The counter stays because it goes live
    again as soon as the trained classifier writes phone_flag; it just
    reads 0 until then.

    Was `draw_debug_panel`, which layered two `--phone-debug`-only blocks
    (a "SEALED BY" tier tally and a LIVE SIGNALS spreadsheet) under these
    same counters. Both are gone with the heuristic they explained — see
    this module's docstring — so this is back to being just the counters,
    as `draw_hud_counters` originally was.
    """
    frame_h = frame.shape[0]
    k = max(0.6, frame_h / 1080.0)
    title_scale, title_thickness = _scale_for(frame_h)["hud"]
    title_line_h = int(46 * k)
    # Separate axes: one shared `pad` for both meant the only way to give the
    # text breathing room at the sides was to also inflate the panel's height.
    pad_x = int(22 * k)
    pad_y = int(10 * k)

    x0, y0 = int(15 * k), int(15 * k)

    # (label, value) rather than one pre-joined string: the label is drawn in
    # regular at the dim green and the value in semibold at the bright one, so
    # the number is what your eye lands on. Both weights of a monospace family
    # share an advance width, so the value starts exactly at the label's
    # measured width with no fudge factor.
    rows = [
        ("Confirmed Riders: ", str(num_riders)),
        ("Wrong Way Riders: ", str(num_wrong_way)),
        ("Phone Users: ", str(num_phone_users)),
    ]
    panel_w = max(
        _text_size(label, title_scale, title_thickness)[0]
        + _text_size(value, title_scale, title_thickness, weight="bold")[0]
        for label, value in rows
    ) + pad_x * 2
    panel_h = len(rows) * title_line_h + pad_y * 2

    _draw_panel(frame, x0, y0, panel_w, panel_h, alpha=0.6)

    y_cursor = y0 + pad_y
    for label, value in rows:
        ty = y_cursor + title_line_h - int(12 * k)
        _put_text(frame, label, (x0 + pad_x, ty), title_scale, PALETTE["accent_dim"],
                  title_thickness)
        label_w = _text_size(label, title_scale, title_thickness)[0]
        _put_text(frame, value, (x0 + pad_x + label_w, ty), title_scale, PALETTE["accent"],
                  title_thickness, weight="bold")
        y_cursor += title_line_h


# --- Per-bike box + ID tag ----------------------------------------------


def _draw_chip(frame, left, top, text, fill, scale, thickness):
    """One solid label chip: a filled rounded-off rect in `fill` with white text.

    Chips rather than bare coloured text on the footage, for two reasons. The
    fill guarantees contrast no matter what's behind it — coloured text over a
    similarly-coloured jacket simply disappears — and a chip that shares its
    box's colour is what visually binds the two, which is what lets the text be
    small and still unambiguous about which box it belongs to.

    Returns `(width, height)` so a stacker can lay several out."""
    frame_h, frame_w = frame.shape[:2]
    k = max(0.6, frame_h / 1080.0)
    pad_x, pad_y = int(7 * k), int(5 * k)
    text_w, text_h = _text_size(text, scale, thickness, weight="bold")
    w, h = text_w + pad_x * 2, text_h + pad_y * 2

    # Pulled back on-frame rather than clipped, so a chip on a box at the very
    # edge is still readable.
    left = min(max(0, int(left)), max(0, frame_w - w))
    top = min(max(0, int(top)), max(0, frame_h - h))

    cv2.rectangle(frame, (left, top), (left + w, top + h), fill, -1)
    _put_text(frame, text, (left + pad_x, top + pad_y + text_h), scale,
              PALETTE["neutral"], thickness, weight="bold")
    return w, h


def draw_bike_box(frame, box, bike_id, color=None, wrong_way=False, phone=False):
    """Draw one tracked bike's box plus its stack of label chips.

    Lives here rather than inline in run_vision.py's frame loop because this
    module's whole contract is that it is the ONLY place that picks a colour or
    a font size (see the module docstring) — and run_vision was quietly
    breaking that, hardcoding both plus a fixed cv2 font scale of 0.5 that
    never scaled with frame height. On 4K footage that made the IDs unreadable
    while everything drawn through here was correctly sized.

    Chips stack UPWARD from the box's top-left, ID innermost:

        ┌──────────┐
        │ PHONE    │   flags, outermost
        ├──────────┤
        │ WRONG WAY│
        ├──────────┤
        │ 2219     │   the ID, always closest to its box
        ╞══════════╡
        │  the box │

    Vertical rather than a horizontal row because the flag words are long
    relative to a bike box — "WRONG WAY" is wider than most boxes in this
    footage, so a row would overhang into the neighbouring rider's box and it
    would stop being obvious which box a chip belonged to. Stacking keeps every
    chip flush with its own box's left edge. The ID sits closest to the box
    because it's the one chip that's always present, so its position is stable
    whether or not a bike is flagged.

    The whole stack flips to BELOW the box top when there isn't room above (a
    bike tracked at the frame's top edge), rather than being drawn off-screen.

    Returns the y coordinate of the top of the stack, for anything a caller
    wants to put above it."""
    x1, y1, x2, y2 = (int(v) for v in box)
    color = color or PALETTE["accent"]
    if wrong_way:
        color = PALETTE["alert"]

    frame_h = frame.shape[0]
    k = max(0.6, frame_h / 1080.0)
    scale, thickness = _scale_for(frame_h)["tag"]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness * 2 if wrong_way else thickness)

    # Innermost first; each entry carries its own fill so a flag keeps its
    # meaning-colour even when the box itself has gone red.
    chips = [(str(bike_id), color)]
    if wrong_way:
        chips.append(("WRONG WAY", PALETTE["alert"]))
    if phone:
        chips.append(("PHONE", PALETTE["warn"]))

    # A hairline gap between chips: adjacent chips of the SAME fill (a wrong-way
    # bike's ID chip and its WRONG WAY chip are both red) otherwise merge into
    # one block and stop reading as two separate labels.
    gap = max(1, int(2 * k))
    heights = [
        _text_size(text, scale, thickness, weight="bold")[1] + int(5 * k) * 2 + gap
        for text, _ in chips
    ]
    total_h = sum(heights)

    if y1 - total_h >= 0:
        # Room above: lay them out downward from the top of the stack so the ID
        # ends up adjacent to the box.
        top = y1 - total_h
        order = list(reversed(list(zip(chips, heights))))
    else:
        # No room: same order, starting at the box's top edge and running down
        # into it.
        top = y1
        order = list(reversed(list(zip(chips, heights))))

    stack_top = top
    for (text, fill), h in order:
        _draw_chip(frame, x1, top, text, fill, scale, thickness)
        top += h

    # Minus a hair, so anything a caller stacks above doesn't share a row with
    # the stack's own top edge.
    return stack_top - max(1, int(2 * k))
