#!/usr/bin/env python3
"""CLI: sweep the phone-use DECISION THRESHOLD over per-crossing
probabilities against reviewed truth — docs/SPEC.md §5.3.

This is the table `PHONE_DECISION_THRESHOLD` must be read off of. NOT the
one in metrics.json: that sweep is per-FRAME over the val split, and the
deployed decision compares the per-crossing AGGREGATE (2nd-highest
sampled frame, `aggregate_probability`) against the threshold — a
different distribution. Measured on v1, the per-frame table said P=.558
at 0.7 while the per-crossing truth was P=.317: reading the wrong table
is how a run flags 82 crossings with 56 false.

Truth defaults to the events CSV's own reviewed rows. `--labels-csv`
joins an external reviewed file by event_id instead — the fresh-run
case, where predictions live in the live events.csv but the human labels
live in an earlier review pass's backup:

    python3 python/training/sweep_phone_threshold.py
    python3 python/training/sweep_phone_threshold.py \\
        --labels-csv data/output/backup/2026-07-30/events.csv
    python3 python/training/sweep_phone_threshold.py --min-precision 0.95 --json

Check the UNMATCHED counts before believing anything: event_id embeds the
tracker's bike id, which only matches across runs if tracking reproduced
it. High unmatched -> the join is invalid, not merely smaller. Pure read;
never writes anywhere.
"""

import argparse
import json
import sys
from pathlib import Path

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from vision import config  # noqa: E402
from vision.threshold_sweep import sweep_events_csv  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--events-csv", default=str(config.OUTPUT_DATA_DIR / "events.csv"),
        help="events.csv holding the run's phone_flag_prob predictions "
             f"(default: {config.OUTPUT_DATA_DIR / 'events.csv'}).",
    )
    parser.add_argument(
        "--labels-csv", default=None,
        help="Optional external reviewed events.csv supplying the TRUTH side, "
             "joined by event_id (e.g. a backup from an earlier review pass). "
             "Default: the --events-csv's own reviewed rows.",
    )
    parser.add_argument(
        "--min-precision", type=float, default=None,
        help="Precision floor the recommendation obeys "
             f"(default: config.PHONE_SWEEP_MIN_PRECISION = {config.PHONE_SWEEP_MIN_PRECISION}).",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Emit the raw report dict instead of the human-readable table.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    report = sweep_events_csv(
        args.events_csv, labels_csv_path=args.labels_csv, min_precision=args.min_precision,
    )

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    excluded = report["excluded"]
    truth_desc = args.labels_csv or f"{args.events_csv} (its own reviewed rows)"
    print(f"Per-crossing threshold sweep (§5.3)")
    print(f"  predictions: {args.events_csv}")
    print(f"  truth:       {truth_desc}\n")

    print(
        f"  coverage: {report['n_pairs']}/{report['reviewed_rows']} reviewed rows "
        f"({report['coverage'] * 100:.1f}%), {report['n_positive']} true positives in truth"
    )
    print(
        f"    excluded: {excluded['no_probability']} with no stored probability, "
        f"{excluded['non_answer']} with no scoreable phone_flag; "
        f"{excluded['unreviewed']} rows not yet reviewed"
    )
    if args.labels_csv:
        print(
            f"    unmatched: {excluded['unmatched_label_rows']} label row(s) with no "
            f"events row, {excluded['unmatched_event_rows']} events row(s) with no label row"
        )
        if excluded["unmatched_label_rows"] or excluded["unmatched_event_rows"]:
            print(
                "    -> event_id embeds the tracker's bike id; if these counts are "
                "more than a handful,\n       the run didn't reproduce the labels "
                "file's tracking and this whole table is invalid."
            )
    if not report["n_pairs"]:
        print("\n  no scoreable crossings — nothing to sweep.")
        return 1

    current = config.PHONE_DECISION_THRESHOLD
    print(f"\n  {'threshold':>9}  {'precision':>9}  {'recall':>7}  {'f1':>6}  {'flagged':>7}")
    for row in report["thresholds"]:
        marks = []
        if row["threshold"] == current:
            marks.append("<- current PHONE_DECISION_THRESHOLD")
        if report["recommended"] is not None and row["threshold"] == report["recommended"]:
            marks.append("<- recommended")
        print(
            f"  {row['threshold']:>9.3f}  {row['precision']:>9.3f}  {row['recall']:>7.3f}  "
            f"{row['f1']:>6.3f}  {row['n_flagged']:>7}  {' '.join(marks)}"
        )

    if report["recommended"] is None:
        print(
            f"\n  NO threshold reaches the {report['min_precision']:.2f} precision floor — "
            "that is the finding:\n  this model isn't precision-viable at any operating "
            "point (§2.4), and needs\n  more/better training data rather than threshold tuning."
        )
    else:
        print(
            f"\n  recommended: {report['recommended']:.3f} "
            f"(max recall with precision >= {report['min_precision']:.2f})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
