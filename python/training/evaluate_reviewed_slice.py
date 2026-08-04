#!/usr/bin/env python3
"""CLI: cross-check each classifier's prefilled guess against what reviewers
actually said — docs/SPEC.md §5.3's reviewed-slice evaluation.

§5.3 calls this "the actual ground truth that matters for the story, not just
held-out-split performance", and the distinction is not pedantic. A val split
is drawn from the same reviewed pool the model trained on and then reshaped by
the dataset builder — the negative-frame cap and positive oversampling both
push it away from the real distribution deliberately. The reviewed slice of
`events.csv` has had nothing done to it: it's every crossing a human looked
at, in the mix the footage actually contains. A phone-use classifier can post
excellent val precision on a 3:1 capped split and still be wrong most times it
fires in a world where phone use is 1-in-50, because precision moves with base
rate and the val split has had the base rate engineered out.

Reads `{field}_pred` (the algorithm's guess, write-once) against `{field}`
(the published value, which is the reviewer's after review). Pure read — this
script never writes to events.csv or anywhere else.

Usage:

    python3 python/training/evaluate_reviewed_slice.py
    python3 python/training/evaluate_reviewed_slice.py --field phone_flag
    python3 python/training/evaluate_reviewed_slice.py --json

Expect low COVERAGE at first, and take it seriously rather than reading the
percentages: rows reviewed before the `_pred` columns existed had their guess
overwritten and can never contribute (see CSV_FIELDNAMES' comment in
config.py). Coverage is printed first for that reason — high agreement over a
handful of rows is not evidence.
"""

import argparse
import json
import sys
from pathlib import Path

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from vision import config  # noqa: E402
from vision.reviewed_accuracy import summarize_bike_type, summarize_phone_use  # noqa: E402

FIELDS = {
    "phone_flag": summarize_phone_use,
    "bike_type": summarize_bike_type,
}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--events-csv", default=str(config.OUTPUT_DATA_DIR / "events.csv"),
        help=f"events.csv to read (default: {config.OUTPUT_DATA_DIR / 'events.csv'}).",
    )
    parser.add_argument(
        "--field", choices=sorted(FIELDS), default=None,
        help="Only evaluate this field (default: both).",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Emit the raw report dicts instead of the human-readable table.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    fields = [args.field] if args.field else sorted(FIELDS)

    reports = {field: FIELDS[field](args.events_csv) for field in fields}

    if args.json:
        print(json.dumps(reports, indent=2))
        return 0

    print(f"Reviewed-slice cross-check (§5.3) over {args.events_csv}\n")
    for field in fields:
        report = reports[field]
        excluded = report["excluded"]
        print(f"=== {field} ===")
        print(
            f"  coverage: {report['n_pairs']}/{report['reviewed_rows']} reviewed rows "
            f"({report['coverage'] * 100:.1f}%)"
        )
        print(
            f"    excluded: {excluded['no_prediction']} with no stored prediction, "
            f"{excluded['non_answer']} where the reviewer gave no scoreable answer; "
            f"{excluded['unreviewed']} rows not yet reviewed"
        )
        if excluded["no_prediction"] and not report["n_pairs"]:
            print(
                "    -> every reviewed row predates the *_pred columns, so there is\n"
                "       nothing to compare yet. Rows reviewed from here on will\n"
                "       populate this. Not a failure; just no data."
            )
            print()
            continue

        if not report["n_pairs"]:
            print("    -> no scoreable rows yet.\n")
            continue

        print(f"  agreement: {report['accuracy'] * 100:.1f}% over {report['n_pairs']} rows")
        print("  per-class (against the reviewer as truth):")
        for label in report["labels"]:
            m = report["per_class"][label]
            print(f"    {label:<22} precision={m['precision']:.2f} "
                  f"recall={m['recall']:.2f} f1={m['f1']:.2f} (n={m['support']})")

        if report["disagreements"]:
            print("  most common disagreements (model said -> human said):")
            for d in report["disagreements"][:8]:
                print(f"    {d['predicted']} -> {d['actual']}: {d['count']}")
            print("  (this list, not the F1, is what tells you what to fix)")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
