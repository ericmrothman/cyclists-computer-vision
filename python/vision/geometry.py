"""Pure math/image helper functions with no cv2-drawing side effects.

Everything here is a small, independently-testable function: given plain
numbers/arrays in, plain numbers/arrays out.

Ported verbatim from the pre-rebuild codebase — spec.md §2.2 says the IoU
rider-matching rationale in particular needs no changes going forward.
"""

import math

import cv2


def calculate_angle(A, B, C):
    """Calculate the angle (in degrees) at point B, formed by points A-B-C."""
    angle = math.degrees(
        math.atan2(C[1] - B[1], C[0] - B[0]) - math.atan2(A[1] - B[1], A[0] - B[0])
    )
    angle = abs(angle)
    if angle > 180:
        angle = 360 - angle
    return angle


def compute_ioa(box1, box2):
    """Intersection-over-area of box1: how much of box1 is covered by the
    overlap with box2.

    NOTE: a poor metric for "which person box is riding this bike box"
    (see compute_iou below) — IOA is trivially maxed out by any small box
    fully contained inside a much larger one, regardless of whether it
    has anything to do with the larger box's actual footprint/position.
    Still the right metric for a genuinely containment-shaped question
    (e.g. "is this box entirely swallowed by another box").
    """
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])

    return intersection_area / box1_area if box1_area > 0 else 0.0


def compute_iou(box1, box2):
    """Intersection-over-union of box1/box2: how much the two boxes'
    footprints actually agree, as a fraction of their combined area.

    Used to find which detected person box is riding a given bike box,
    and (detection.py) to find bike-candidate box pairs that are really
    the same physical object — unlike compute_ioa above, IoU can't be
    gamed by a small box fully contained inside a much larger one (that
    scores a LOW iou, since the union is dominated by the large box).
    """
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - intersection_area

    return intersection_area / union_area if union_area > 0 else 0.0


def pad_and_clip_box(box, width, height, pad_ratio=0.25):
    """Expand a bbox by pad_ratio on each side, clamped to frame bounds."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    pad_x, pad_y = w * pad_ratio, h * pad_ratio

    px1 = max(0, int(x1 - pad_x))
    py1 = max(0, int(y1 - pad_y))
    px2 = min(width, int(x2 + pad_x))
    py2 = min(height, int(y2 + pad_y))

    return px1, py1, px2, py2


def expand_box_to_aspect(box, aspect_ratio, max_width, max_height):
    """Grow (never shrink) a box (x1, y1, x2, y2) around its own center
    so its width/height ratio matches `aspect_ratio` (width / height),
    clamped to stay inside [0, max_width] x [0, max_height].

    Used by clips.py right after pad_and_clip_box(): a tracked bounding
    box can legitimately be an extreme shape for a frame or two (a bike
    seen nearly edge-on, a partial detection at the frame's edge), and
    padding that box proportionally (pad_and_clip_box's own job) keeps
    that same extreme shape rather than fixing it. Left uncorrected, the
    evidence clip's frames end up cropped to a barely-viewable sliver —
    exactly the "clip too stretched to tell what it's of" failure this
    exists to prevent. This only ever GROWS the shorter axis to capture
    more surrounding context; it never distorts pixels itself (no
    resampling happens here at all) and never crops content away that
    pad_and_clip_box already decided to keep.

    Growing is capped at the frame's own bounds (never asks for more
    context than actually exists), and if centering the grown box would
    push either edge out of bounds, the box is SHIFTED back inside
    bounds (not shrunk) — so the target aspect ratio is still hit
    whenever the frame is big enough to allow it, and degrades gracefully
    (falls back to "as close as the frame allows") when it isn't.
    """
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return box

    if w / h < aspect_ratio:
        new_w, new_h = h * aspect_ratio, h
    else:
        new_w, new_h = w, w / aspect_ratio

    # Never ask for more context than the frame itself has to offer.
    new_w = min(new_w, max_width)
    new_h = min(new_h, max_height)

    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    nx1, nx2 = cx - new_w / 2, cx + new_w / 2
    ny1, ny2 = cy - new_h / 2, cy + new_h / 2

    # Shift (not shrink) back inside frame bounds if centering the grown
    # box pushed an edge out of range — each axis is independent since
    # new_w/new_h were already capped to max_width/max_height above.
    if nx1 < 0:
        nx2 -= nx1
        nx1 = 0
    if nx2 > max_width:
        nx1 -= nx2 - max_width
        nx2 = max_width
    if ny1 < 0:
        ny2 -= ny1
        ny1 = 0
    if ny2 > max_height:
        ny1 -= ny2 - max_height
        ny2 = max_height

    return (
        max(0, int(round(nx1))), max(0, int(round(ny1))),
        min(max_width, int(round(nx2))), min(max_height, int(round(ny2))),
    )


def side_of_line(line_start, line_end, point):

    """2D cross product of (line_end - line_start) x (point - line_start).
    Sign indicates which side of the infinite line through
    line_start->line_end `point` falls on.

    Used by vision/triplines.py's "unconditional_wrong_side" rule to test
    whether a bike box's center is currently on a configured trap-corner
    side of a tripwire — ported from tripwire.py's private `_cross`
    static method (same formula), shared here since it's a general-
    purpose pure-math helper, not something specific to that module."""
    lx, ly = line_start
    ex, ey = line_end
    px, py = point
    return (ex - lx) * (py - ly) - (ey - ly) * (px - lx)


def make_thumbnail(image, max_dim=160):

    """Resize an image so its longest side is max_dim, preserving aspect ratio."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return image
    scale = max_dim / max(h, w)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(image, (new_w, new_h))
