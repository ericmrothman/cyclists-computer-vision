"""Tests for vision/geometry.py's pure math helpers.

expand_box_to_aspect specifically guards against the "review tool clip is
a barely-viewable sliver" failure mode (see vision/clips.py's use of it):
a tracked bounding box padded by CLIP_PAD_RATIO can still end up an
extreme shape if the box itself was extreme (a bike seen nearly edge-on,
a partial detection), and clips.py's _canonical_size has no way to fix
that after the fact — it just picks a MEDIAN of whatever shapes it's
handed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision.geometry import expand_box_to_aspect  # noqa: E402


def test_expand_narrow_tall_box_grows_width_to_match_aspect():
    # A tall sliver (20 wide x 200 tall), far from any frame edge, should
    # grow WIDER (not shorter) to hit the target ratio, keeping the same
    # horizontal center — box is centered at x=500 with plenty of room on
    # both sides so no edge-clamping/shifting kicks in.
    box = (490, 0, 510, 200)
    result = expand_box_to_aspect(box, aspect_ratio=4 / 3, max_width=1000, max_height=1000)
    x1, y1, x2, y2 = result
    w, h = x2 - x1, y2 - y1
    assert h == 200  # shorter axis (height here) is untouched
    # Allow a little slack for integer pixel rounding.
    assert abs((w / h) - 4 / 3) < 0.01
    # Still centered on the original box's horizontal center (500).
    assert abs((x1 + x2) / 2 - 500) < 1


def test_expand_wide_flat_box_grows_height_to_match_aspect():
    # A flat sliver (200 wide x 20 tall) should grow TALLER to hit the
    # target ratio.
    box = (0, 100, 200, 120)
    result = expand_box_to_aspect(box, aspect_ratio=4 / 3, max_width=1000, max_height=1000)
    x1, y1, x2, y2 = result
    w, h = x2 - x1, y2 - y1
    assert w == 200
    assert abs((w / h) - 4 / 3) < 1e-6


def test_expand_never_exceeds_frame_bounds():
    # A box already close to the frame edge can't grow past it — the
    # result must still degrade gracefully (clamped, not out of bounds)
    # rather than requesting an impossible size.
    box = (0, 0, 10, 100)
    result = expand_box_to_aspect(box, aspect_ratio=4 / 3, max_width=50, max_height=100)
    x1, y1, x2, y2 = result
    assert x1 >= 0 and y1 >= 0
    assert x2 <= 50 and y2 <= 100


def test_expand_shifts_rather_than_shrinks_near_an_edge():
    # Box sits right at the left edge — growing it around its own center
    # would want to go negative on the x1 side; it should SHIFT right
    # instead of shrinking the requested width.
    box = (0, 0, 20, 200)
    result = expand_box_to_aspect(box, aspect_ratio=4 / 3, max_width=1000, max_height=1000)
    x1, y1, x2, y2 = result
    w, h = x2 - x1, y2 - y1
    assert x1 >= 0
    assert h == 200
    # Allow a little slack for integer pixel rounding.
    assert abs((w / h) - 4 / 3) < 0.01


def test_expand_already_matching_aspect_is_effectively_unchanged():
    box = (0, 0, 400, 300)  # already exactly 4:3
    result = expand_box_to_aspect(box, aspect_ratio=4 / 3, max_width=1000, max_height=1000)
    x1, y1, x2, y2 = result
    assert (x2 - x1, y2 - y1) == (400, 300)


def test_expand_degenerate_zero_area_box_returned_unchanged():
    box = (10, 10, 10, 50)  # zero width
    result = expand_box_to_aspect(box, aspect_ratio=4 / 3, max_width=1000, max_height=1000)
    assert result == box
