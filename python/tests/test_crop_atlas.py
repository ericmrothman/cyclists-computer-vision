"""Tests for tools/build_crop_atlas.py — the sprite atlas behind the web mosaic.

Two properties are load-bearing, and both fail silently rather than loudly.

The first is the filter. The mosaic claims to show verified crossings, so a
row that a reviewer left as `unsure` — or that never got a direction — must
not become a circle in the grid. A drifted filter still produces a valid
atlas; it just quietly overstates how much was confirmed.

The second is manifest/atlas alignment. The page addresses tiles by their
position in the manifest, so entry i must be the crop pasted at tile i. If the
two orders ever diverge, every circle shows the wrong rider's photo under the
right rider's label — and it still looks like a working chart.
"""

import csv
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.build_crop_atlas import build, verified_rows  # noqa: E402

COLUMNS = [
    "event_id",
    "video_source",
    "crossed_time_sec",
    "direction",
    "phone_flag",
    "crop_path",
    "review_status",
    "bike_type",
]


class Args:
    """Stand-in for the argparse namespace build() consumes."""

    def __init__(self, **kw):
        self.tile = 8
        self.quality = 80
        self.keep_unsure = False
        self.__dict__.update(kw)


def _event(event_id, *, direction="correct", bike_type="regular_citibike",
           review_status="reviewed", crop="a.jpg", t=1.0, video="vid-01"):
    return {
        "event_id": event_id,
        "video_source": video,
        "crossed_time_sec": t,
        "direction": direction,
        "phone_flag": "False",
        "crop_path": f"/anywhere/data/output/crops/{video}/{crop}" if crop else "",
        "review_status": review_status,
        "bike_type": bike_type,
    }


def _write_csv(path, rows):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_crops(crops_dir, rows, color_of):
    """One flat-color crop per row, so a tile's color identifies its rider."""
    for r in rows:
        if not r["crop_path"]:
            continue
        dest = crops_dir / r["crop_path"].split("/crops/")[-1]
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 30), color_of(r["event_id"])).save(dest)


# --- the filter ------------------------------------------------------------


def test_verified_rows_drops_unreviewable(tmp_path):
    rows = [
        _event("keep"),
        _event("no_direction", direction=""),
        _event("unsure_type", bike_type="unsure"),
        _event("blank_type", bike_type=""),
        _event("not_reviewed", review_status="pending"),
        _event("no_crop", crop=""),
    ]
    kept = verified_rows(_write_csv(tmp_path / "e.csv", rows), keep_unsure=False)
    assert [r["event_id"] for r in kept] == ["keep"]


def test_keep_unsure_admits_unclassified_but_still_needs_a_direction(tmp_path):
    rows = [
        _event("keep"),
        _event("unsure_type", bike_type="unsure"),
        _event("no_direction", direction="", bike_type="unsure"),
    ]
    kept = verified_rows(_write_csv(tmp_path / "e.csv", rows), keep_unsure=True)
    assert [r["event_id"] for r in kept] == ["keep", "unsure_type"]


def test_rows_are_ordered_by_video_then_time(tmp_path):
    rows = [
        _event("b_late", video="vid-02", t=9.0),
        _event("a_late", video="vid-01", t=9.0),
        _event("a_early", video="vid-01", t=0.5),
        _event("b_early", video="vid-02", t=0.5),
    ]
    kept = verified_rows(_write_csv(tmp_path / "e.csv", rows), keep_unsure=False)
    assert [r["event_id"] for r in kept] == ["a_early", "a_late", "b_early", "b_late"]


# --- manifest/atlas alignment ---------------------------------------------


def test_manifest_index_matches_tile_position(tmp_path):
    """Entry i in the manifest must be the crop pasted at tile i."""
    colors = {
        "r0": (255, 0, 0),
        "r1": (0, 255, 0),
        "r2": (0, 0, 255),
        "r3": (255, 255, 0),
        "r4": (255, 0, 255),
    }
    rows = [_event(k, t=float(i), crop=f"{k}.jpg") for i, k in enumerate(colors)]
    crops = tmp_path / "crops"
    crops.mkdir()
    _write_crops(crops, rows, lambda eid: colors[eid])

    out = tmp_path / "out"
    build(Args(
        events=_write_csv(tmp_path / "e.csv", rows),
        crops=crops,
        out=out,
        tile=8,
    ))

    manifest = json.loads((out / "riders.json").read_text())
    atlas = Image.open(out / manifest["atlas"]).convert("RGB")

    assert manifest["count"] == len(colors)
    assert len(manifest["riders"]) == len(colors)

    tile, cols = manifest["tile"], manifest["atlasColumns"]
    for i, entry in enumerate(manifest["riders"]):
        centre = atlas.getpixel(
            ((i % cols) * tile + tile // 2, (i // cols) * tile + tile // 2)
        )
        want = colors[entry["id"]]
        # JPEG is lossy; flat blocks stay well inside this.
        assert all(abs(a - b) < 40 for a, b in zip(centre, want)), (
            f"tile {i} holds {centre}, manifest says {entry['id']} ({want})"
        )


def test_missing_crop_file_is_an_error_not_a_blank_tile(tmp_path):
    rows = [_event("present", crop="present.jpg"), _event("gone", crop="gone.jpg", t=2.0)]
    crops = tmp_path / "crops"
    crops.mkdir()
    _write_crops(crops, [rows[0]], lambda eid: (10, 20, 30))

    with pytest.raises(SystemExit, match="not under"):
        build(Args(
            events=_write_csv(tmp_path / "e.csv", rows),
            crops=crops,
            out=tmp_path / "out",
            tile=8,
        ))


def test_tiles_are_a_centred_square_crop(tmp_path):
    """A 40x30 source keeps its middle 30x30 — the rider, not the road edge."""
    rows = [_event("wide", crop="wide.jpg")]
    crops = tmp_path / "crops"
    (crops / "vid-01").mkdir(parents=True)
    img = Image.new("RGB", (40, 30), (0, 0, 0))
    for x in range(5, 35):  # the centred square, painted white
        for y in range(30):
            img.putpixel((x, y), (255, 255, 255))
    img.save(crops / "vid-01/wide.jpg")

    out = tmp_path / "out"
    build(Args(events=_write_csv(tmp_path / "e.csv", rows), crops=crops, out=out, tile=16))

    atlas = Image.open(out / "riders-atlas.jpg").convert("RGB")
    assert atlas.size == (16, 16)
    assert all(c > 200 for c in atlas.getpixel((8, 8)))
    assert all(c > 200 for c in atlas.getpixel((1, 8)))  # left edge is inside the square
