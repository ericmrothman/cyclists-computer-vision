#!/usr/bin/env python3
"""CLI: build a versioned phone-use training split — Phase 7
(docs/SPEC.md §2.4.1).

Reads reviewer-confirmed `phone_flag` rows out of the pipeline's own
`events.csv`, samples frames from each crossing's evidence clip — a short
window around each reviewer-marked anchor for positives (§2.7.3), free
across the clip for negatives — quality-gates them, and writes a
train/val split grouped by crossing to a fresh
`data/training/phone_use/v{N}/{train,val}/{true,false}/*.jpg`.

All the decision-making (which rows count, which frames to pull, how the
split falls, the negative:positive cap) lives in `vision/phone_dataset.py`,
pure and testable on its own (`python/tests/test_phone_dataset.py`) — this
script is argument parsing, a human-readable report, and the one call that
decodes video and writes files.

Usage:

    python3 python/training/build_phone_dataset.py
    python3 python/training/build_phone_dataset.py --dry-run
    python3 python/training/build_phone_dataset.py --min-positives 10

Deliberately does NOT train anything — see `python/training/train_phone_use.py`
(the next slice), which consumes whatever this script's most recent v{N}/
produced.
"""

import argparse
import sys
from pathlib import Path

# python/training/build_phone_dataset.py -> up two levels is python/, where
# the `vision` package lives — same sys.path pattern as its bike-type
# sibling, so this runs correctly regardless of the invoking directory.
_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from vision import config  # noqa: E402
from vision.dataset import next_version_dir  # noqa: E402
from vision.phone_dataset import build_dataset_plan, materialize_dataset  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--events-csv", default=str(config.OUTPUT_DATA_DIR / "events.csv"),
        help="Path to events.csv to read reviewed rows from "
             f"(default: {config.OUTPUT_DATA_DIR / 'events.csv'}).",
    )
    parser.add_argument(
        "--out-dir", default=str(config.PHONE_TRAINING_DIR),
        help="Base directory for versioned splits — a new v{N}/ subdirectory "
             f"is created each run (default: {config.PHONE_TRAINING_DIR}).",
    )
    parser.add_argument(
        "--min-positives", type=int, default=config.PHONE_MIN_POSITIVE_EXAMPLES,
        help="Minimum reviewer-confirmed phone-use crossings required before a "
             f"split is built at all (default: {config.PHONE_MIN_POSITIVE_EXAMPLES}).",
    )
    parser.add_argument(
        "--val-ratio", type=float, default=config.PHONE_VAL_RATIO,
        help="Fraction of each class's CROSSINGS held out for validation "
             f"(default: {config.PHONE_VAL_RATIO}).",
    )
    parser.add_argument(
        "--seed", type=int, default=config.PHONE_SPLIT_SEED,
        help=f"Shuffle seed for the split (default: {config.PHONE_SPLIT_SEED}).",
    )
    parser.add_argument(
        "--max-negative-ratio", type=float, default=config.PHONE_MAX_NEGATIVE_FRAME_RATIO,
        help="Cap on how far negative frames may outnumber positive frames; "
             "negative crossings are subsampled to fit "
             f"(default: {config.PHONE_MAX_NEGATIVE_FRAME_RATIO}). 0 disables the cap.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report what would be built (and why anything was excluded) without "
             "decoding any video, writing any frames, or creating a v{N}/ directory.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    plan = build_dataset_plan(
        args.events_csv,
        min_positives=args.min_positives,
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_negative_ratio=args.max_negative_ratio,
    )

    skipped = plan["skipped_rows"]
    print(f"Read {args.events_csv}")
    print(
        f"  usable crossings: {plan['counts']['true']} phone-use, "
        f"{plan['counts']['false']} not-phone-use"
    )
    print(
        f"  skipped rows: {skipped['unreviewed']} not-yet-reviewed, "
        f"{skipped['blank_phone_flag']} blank/uninterpretable phone_flag, "
        f"{skipped['missing_clip']} clip file no longer on disk, "
        f"{skipped['positive_without_marks']} phone-use with no marked moment, "
        f"{skipped['positive_all_marks_outside_window']} phone-use with every "
        f"mark outside the crossing window"
    )
    if skipped["positive_without_marks"]:
        print(
            "    (a phone-use row with no marked moment can't contribute training "
            "frames — there's no way to know which frames show the phone. It still "
            "counts as a confirmed observation everywhere else. See SPEC §2.7.3's "
            "unplayable-clip escape hatch.)"
        )
    if skipped["marks_outside_window"]:
        print(
            f"  dropped {skipped['marks_outside_window']} individual mark(s) outside "
            f"the crossing window (±{config.PHONE_JUDGE_WINDOW_BEFORE_SEC:g}s around "
            "the crossing — SPEC §2.4's at-the-crossing policy: phone use away from "
            "the line is acceptable behavior and is neither judged nor trained on)."
        )

    if plan["insufficient"]:
        have = plan["insufficient"]["true"]
        print(
            f"\nOnly {have} confirmed phone-use crossing(s) — below the "
            f"--min-positives floor of {plan['min_positives']}. Nothing written.\n"
            "Keep reviewing crossings (python3 python/tools/review_tool/app.py), "
            "marking the clearest phone-use moment on each positive, and re-run."
        )
        return 1

    if not plan["splits"]:
        print("\nNo usable crossings yet. Nothing written.")
        return 1

    if plan["dropped_negatives"]:
        print(
            f"\nSubsampled negatives: dropped {plan['dropped_negatives']} "
            f"not-phone-use crossing(s) to hold the negative:positive frame ratio at "
            f"{plan['max_negative_ratio']}:1 (see config.PHONE_MAX_NEGATIVE_FRAME_RATIO). "
            "The training script still applies class weighting on top of this."
        )

    print("\nSplit (by CROSSING — every frame of a crossing stays on one side):")
    for label in ("true", "false"):
        if label in plan["splits"]:
            split = plan["splits"][label]
            print(
                f"  {label}: {len(split['train'])} train / {len(split['val'])} val crossings"
                f"  (~{plan['estimated_frames'].get(label, 0)} frames before the quality gate)"
            )

    if args.dry_run:
        print("\n--dry-run: not decoding video or writing any files.")
        return 0

    version_dir = next_version_dir(args.out_dir)
    result = materialize_dataset(plan, version_dir)

    print(f"\nWrote dataset to {version_dir}")
    for split_name in ("train", "val"):
        if split_name in result["counts"]:
            print(f"  {split_name}: {result['counts'][split_name]}")
    if result["dropped_blurry"]:
        print(
            f"  quality gate dropped {result['dropped_blurry']} frame(s) below "
            f"variance-of-Laplacian {config.PHONE_BLUR_MIN_VARIANCE}"
        )
    if result["unreadable_clips"]:
        print(
            f"  {len(result['unreadable_clips'])} clip(s) could not be decoded and "
            f"contributed nothing: {', '.join(result['unreadable_clips'][:5])}"
            + (" ..." if len(result["unreadable_clips"]) > 5 else "")
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
