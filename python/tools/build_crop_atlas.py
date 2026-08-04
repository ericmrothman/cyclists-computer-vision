#!/usr/bin/env python3
"""Bake the reviewed rider crops into one sprite atlas for the web mosaic.

The mosaic chart draws one circle per verified crossing, so the browser needs
~500 crops. Shipping them as individual files means ~500 requests and 76 MB;
instead every crop becomes a square tile in a single JPEG, and the page slices
it with one drawImage() per cell.

Verified means the reviewer left BOTH a direction and a real bike type — the
same bar the published counts use. Rows still marked `unsure`, or with either
field blank, are dropped (see --keep-unsure to look at them anyway).

Tiles are a centred square crop. Median source crop is 282 px on its short
side, so 128 px tiles are a downscale for 98% of riders and hold up at 2x on
a ~64 px circle. The handful of tiny crops (20-90 px) get upscaled and look
soft — that is the footage, not the resize.

Usage:
    python python/tools/build_crop_atlas.py
    python python/tools/build_crop_atlas.py --tile 160 --quality 88
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[2]

DEFAULT_EVENTS = REPO / "data/output/backup/2026-07-30/events.csv"
DEFAULT_CROPS = REPO / "data/output/backup/2026-07-30/crops"
DEFAULT_OUT = REPO / "docs/data/crops"

# Bike types that count as classified. `unsure` and "" are deliberately absent.
BIKE_TYPES = {
    "electric_citibike",
    "regular_citibike",
    "other_ebike",
    "other_road_bike",
    "scooter",
}
DIRECTIONS = {"correct", "wrong"}


def short(path: Path) -> str:
    """Repo-relative when it can be, absolute otherwise — --events may point anywhere."""
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def verified_rows(events_csv: Path, keep_unsure: bool) -> list[dict]:
    """Reviewed crossings with a usable direction and bike type, in time order."""
    with events_csv.open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    kept = [
        r
        for r in rows
        if r["review_status"] == "reviewed"
        and r["direction"] in DIRECTIONS
        and (keep_unsure or r["bike_type"] in BIKE_TYPES)
        and r["crop_path"]
    ]
    # Chronological within each video. The page can re-sort from the manifest,
    # but the atlas order has to be stable or cached tiles point at the wrong
    # rider after a rebuild.
    kept.sort(key=lambda r: (r["video_source"], float(r["crossed_time_sec"])))
    return kept


def resolve_crop(crop_path: str, crops_dir: Path) -> Path:
    """Re-root an absolute crop_path from the CSV onto the crops dir we were given."""
    tail = crop_path.split("/crops/")[-1]
    return crops_dir / tail


def square_tile(src: Path, tile: int) -> Image.Image:
    """Centred square crop, resized to `tile`."""
    im = Image.open(src)
    im = im.convert("RGB")
    side = min(im.width, im.height)
    left = (im.width - side) // 2
    top = (im.height - side) // 2
    im = im.crop((left, top, left + side, top + side))
    return im.resize((tile, tile), Image.LANCZOS)


def build(args: argparse.Namespace) -> None:
    rows = verified_rows(args.events, args.keep_unsure)
    if not rows:
        raise SystemExit(f"no verified crossings found in {args.events}")

    missing = [r for r in rows if not resolve_crop(r["crop_path"], args.crops).exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} crops referenced by the CSV are not under {args.crops}, "
            f"first: {missing[0]['crop_path']}"
        )

    n = len(rows)
    cols = math.ceil(math.sqrt(n))
    grid_rows = math.ceil(n / cols)
    tile = args.tile

    atlas = Image.new("RGB", (cols * tile, grid_rows * tile), (20, 18, 16))
    entries = []

    for i, r in enumerate(rows):
        img = square_tile(resolve_crop(r["crop_path"], args.crops), tile)
        atlas.paste(img, ((i % cols) * tile, (i // cols) * tile))
        entries.append(
            {
                "id": r["event_id"],
                "video": r["video_source"],
                "t": round(float(r["crossed_time_sec"]), 2),
                "type": r["bike_type"],
                "dir": r["direction"],
                "phone": r["phone_flag"] == "True",
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    atlas_path = args.out / "riders-atlas.jpg"
    atlas.save(atlas_path, "JPEG", quality=args.quality, optimize=True, progressive=True)

    manifest = {
        "atlas": atlas_path.name,
        "tile": tile,
        "atlasColumns": cols,
        "atlasRows": grid_rows,
        "count": n,
        "source": short(args.events),
        "riders": entries,
    }
    (args.out / "riders.json").write_text(json.dumps(manifest, indent=1) + "\n")

    mb = atlas_path.stat().st_size / 1e6
    print(f"{n} riders -> {cols}x{grid_rows} atlas of {tile}px tiles")
    print(f"{short(atlas_path)}  {mb:.2f} MB")
    print(f"{short(args.out / 'riders.json')}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    p.add_argument("--crops", type=Path, default=DEFAULT_CROPS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--tile", type=int, default=128, help="tile edge in px (default 128)")
    p.add_argument("--quality", type=int, default=85, help="JPEG quality (default 85)")
    p.add_argument(
        "--keep-unsure",
        action="store_true",
        help="also include rows whose bike_type is unsure/blank",
    )
    build(p.parse_args())


if __name__ == "__main__":
    main()
