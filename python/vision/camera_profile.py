"""Camera profile loading/validation — target schema per docs/SPEC.md §2.6.

A camera profile is a small JSON file describing an ordered LIST of
tripwires (see vision/triplines.py for the runtime engine that actually
consumes this), replacing the old hand-typed `TRIPWIRE_X`/
`TRIPWIRE_2_START_RATIO`/`TRIPWIRE_2_END_RATIO` constants in config.py —
switching to a new camera angle is now "author a new profile JSON," not
"edit config.py and re-eyeball a debug overlay" (§2.6).

Top-level shape:

    {
      "lines": [ <line spec>, <line spec>, ... ]
    }

Each `<line spec>` is a dict with:

    name                str, unique within the profile. Recorded in
                        events.csv's `claimed_by_line` column so a given
                        direction/count claim can always be traced back
                        to exactly which tripwire produced it (§3, §6.1).
    start_ratio         [x_ratio, y_ratio] — line start point, as a
                        fraction of frame width/height (NOT fixed
                        pixels), same pattern as the old
                        `TRIPWIRE_X = width * 0.5`. Scales correctly to
                        any input resolution.
    end_ratio           [x_ratio, y_ratio] — line end point, same units.
    rule                one of "counting_only" / "bidirectional" /
                        "unconditional_wrong_side" — see
                        vision/triplines.py's module docstring for the
                        full semantics of each (§2.3).
    trap_side           [x_ratio, y_ratio] — REQUIRED (and only
                        meaningful) for "unconditional_wrong_side": a
                        point ratio known to sit on the "wrong-way trap"
                        side of the line (e.g. [1.0, 1.0] for the
                        bottom-right frame corner). Resolved once per
                        video (against its actual width/height) and
                        compared via cross-product sign against every
                        bike box's center, every frame — see
                        `geometry.side_of_line`. null/omitted for the
                        other two rule types.
    triggering_anchors  "corners" (default) or "center" — only consulted
                        for "counting_only"/"bidirectional" (both backed
                        by `sv.LineZone`); ignored for
                        "unconditional_wrong_side", which never
                        instantiates a LineZone at all. See
                        triplines.py for why a tangentially-crossed line
                        may need "center" — a box that straddles a line
                        for many consecutive frames can go a long time
                        without ever satisfying LineZone's default
                        all-4-corners-agree requirement.
    correct_direction   "in" (default) or "out" — only consulted for
                        "bidirectional": whether sv.LineZone's
                        crossed_in or crossed_out maps to direction
                        "correct" (the other direction always maps to
                        "wrong").

List order matters: per §2.3, a track_id is claimed permanently by
whichever line's condition it satisfies FIRST, evaluated in this list's
order, every frame, among not-yet-claimed track_ids. Put trap-style
("unconditional_wrong_side") lines earlier in the list if there's ever a
real ambiguity on a given camera's footage about which line should win a
same-frame tie.

Authored via the profile editor tool (§2.8.1, `python/tools/
profile_editor/`) once that lands — not hand-typed, the same way this
module's schema is deliberately the editor's save format, not just an
internal implementation detail.
"""

import json
from pathlib import Path

VALID_RULES = {"counting_only", "bidirectional", "unconditional_wrong_side"}


class ProfileError(ValueError):
    """Raised for a malformed/invalid camera profile file — deliberately
    a distinct exception type (rather than a bare ValueError/KeyError)
    so callers can catch profile-authoring mistakes specifically, e.g. to
    surface a friendlier CLI error message than a raw traceback."""


def load_profile(path):
    """Load and validate a camera profile JSON file. Returns the parsed
    dict as-is (see module docstring for the schema) — resolving ratios
    to actual pixel coordinates for a given frame size is
    triplines.TriplineSet's job, not this function's; a profile is
    resolution-independent by design."""
    path = Path(path)
    with open(path, "r") as f:
        data = json.load(f)
    validate_profile(data)
    return data


def validate_profile(data):
    """Raise ProfileError on any structural problem. Deliberately checks
    everything up front (rather than failing lazily partway through a
    batch run) — a bad profile should fail loudly before any frames are
    processed, not silently misbehave on whichever line happens to be
    malformed."""
    if not isinstance(data, dict) or "lines" not in data:
        raise ProfileError(
            "Camera profile must be a JSON object with a top-level 'lines' list."
        )
    lines = data["lines"]
    if not isinstance(lines, list) or len(lines) == 0:
        raise ProfileError("Camera profile 'lines' must be a non-empty list.")

    seen_names = set()
    for i, line in enumerate(lines):
        for required in ("name", "start_ratio", "end_ratio", "rule"):
            if required not in line:
                raise ProfileError(f"Line #{i} is missing required field '{required}'.")

        name = line["name"]
        if name in seen_names:
            raise ProfileError(
                f"Duplicate tripline name '{name}' — names must be unique within a profile."
            )
        seen_names.add(name)

        rule = line["rule"]
        if rule not in VALID_RULES:
            raise ProfileError(
                f"Line '{name}' has invalid rule '{rule}' — must be one of {sorted(VALID_RULES)}."
            )

        if rule == "unconditional_wrong_side" and not line.get("trap_side"):
            raise ProfileError(
                f"Line '{name}' has rule 'unconditional_wrong_side' but no "
                f"'trap_side' point was given — see module docstring."
            )

        for ratio_field in ("start_ratio", "end_ratio"):
            ratio = line[ratio_field]
            if not (isinstance(ratio, (list, tuple)) and len(ratio) == 2):
                raise ProfileError(
                    f"Line '{name}' field '{ratio_field}' must be a 2-element [x, y] ratio."
                )
