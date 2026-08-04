#!/usr/bin/env python3
"""CLI: build a versioned bike-type training split — Phase 6, first slice
(docs/SPEC.md §2.5.4, §4 Phase 6).

Reads reviewed rows straight out of the pipeline's own `events.csv` (see
`vision/dataset.py`'s module docstring for why there's deliberately no
separate `labels.csv` to read from — that file was retired in the
2026-07-25 review redesign, §2.5.3), applies the minimum-images-per-class
guardrail, and writes a stratified train/val split to a fresh
`data/training/bike_type/v{N}/{train,val}/{class}/*.jpg` directory.

All the actual decision-making (which rows count, which classes have
enough data, how the split is stratified) lives in `vision/dataset.py`,
fully pure/testable on its own (see `python/tests/test_dataset.py`) —
this script is just argument parsing + printing a human-readable report
+ the one call that copies files to disk.

Usage:

    python3 python/training/build_bike_type_dataset.py
    python3 python/training/build_bike_type_dataset.py --dry-run
    python3 python/training/build_bike_type_dataset.py --min-per-class 10

Deliberately does NOT train anything — see
`python/training/train_bike_type.py` (§2.5.5) for the next slice, which
consumes whatever this script's most recent `v{N}/` produced.
"""

import argparse
import sys
from pathlib import Path

# python/training/build_bike_type_dataset.py -> up two levels is python/,
# where the `vision` package lives — same sys.path pattern as
# tools/run_launcher/app.py, so this runs correctly regardless of which
# directory it's invoked from.
_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from vision import config  # noqa: E402
from vision.dataset import build_dataset_plan, materialize_dataset, next_version_dir  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--events-csv", default=str(config.OUTPUT_DATA_DIR / "events.csv"),
        help="Path to events.csv to read reviewed rows from "
             f"(default: {config.OUTPUT_DATA_DIR / 'events.csv'}).",
    )
    parser.add_argument(
        "--out-dir", default=str(config.BIKE_TYPE_TRAINING_DIR),
        help="Base directory for versioned splits — a new v{N}/ subdirectory "
             f"is created each run (default: {config.BIKE_TYPE_TRAINING_DIR}).",
    )
    parser.add_argument(
        "--min-per-class", type=int, default=config.BIKE_TYPE_MIN_IMAGES_PER_CLASS,
        help="Minimum reviewed images required before a class is included "
             f"in the split (default: {config.BIKE_TYPE_MIN_IMAGES_PER_CLASS}).",
    )
    parser.add_argument(
        "--val-ratio", type=float, default=config.BIKE_TYPE_VAL_RATIO,
        help="Fraction of each usable class's images held out for validation "
             f"(default: {config.BIKE_TYPE_VAL_RATIO}).",
    )
    parser.add_argument(
        "--seed", type=int, default=config.BIKE_TYPE_SPLIT_SEED,
        help=f"Shuffle seed for the train/val split (default: {config.BIKE_TYPE_SPLIT_SEED}).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report what would be built (and why any class was excluded) "
             "without copying any files or creating a new v{N}/ directory.",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    plan = build_dataset_plan(
        args.events_csv,
        min_per_class=args.min_per_class,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    skipped = plan["skipped_rows"]
    print(f"Read {args.events_csv}")
    print(
        f"  skipped rows: {skipped['unreviewed']} not-yet-reviewed, "
        f"{skipped['blank_or_unsure']} blank/unsure bike_type, "
        f"{skipped['missing_crop']} crop file no longer on disk"
    )

    if plan["no_data_classes"]:
        print(f"\nNo reviewed examples at all yet for: {', '.join(plan['no_data_classes'])}")

    if plan["insufficient_classes"]:
        print(f"\nBelow the --min-per-class floor of {plan['min_per_class']} (excluded from this split):")
        for label, count in plan["insufficient_classes"].items():
            print(f"  {label}: {count} reviewed image(s)")

    if not plan["splits"]:
        print(
            "\nNo class has enough reviewed images yet to build a training split. "
            "Nothing written. Keep reviewing crossings (python3 python/tools/review_tool/app.py) "
            "and re-run this script once more examples exist."
        )
        return 1

    print("\nUsable classes for this split:")
    for label, split in plan["splits"].items():
        print(f"  {label}: {len(split['train'])} train / {len(split['val'])} val")

    if args.dry_run:
        print("\n--dry-run: not writing any files.")
        return 0

    version_dir = next_version_dir(args.out_dir)
    counts = materialize_dataset(plan, version_dir)

    print(f"\nWrote dataset to {version_dir}")
    for split_name in ("train", "val"):
        if split_name in counts:
            print(f"  {split_name}: {counts[split_name]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
