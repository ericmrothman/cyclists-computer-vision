"""Per-CROSSING decision-threshold sweep for the phone-use classifier —
docs/SPEC.md §5.3.

`train_phone_use.py` already writes a threshold sweep into metrics.json —
but that one sweeps PER-FRAME probabilities over the val split, and the
number that decides a run's `phone_flag` is a different quantity: the
per-crossing AGGREGATE (`aggregate_probability`, the 2nd-highest of the
sampled frames) compared against `PHONE_DECISION_THRESHOLD`. The two
distributions genuinely diverge — measured on v1, the per-frame sweep
read P=.558 at 0.7 while the per-crossing truth was P=.317 at the same
threshold, because eight samples per crossing give a marginal frame
distribution eight chances per crossing to clear the bar. Picking the
deployment threshold off the per-frame table is how that run ended up
flagging 82 crossings with 56 of them false.

This module sweeps the right quantity: every judged crossing's
`phone_flag_prob` (already in events.csv — no model, no video, no
re-inference) against reviewed truth. Truth comes from the same file's
reviewed rows, or — the case this was built for — from an EXTERNAL
labels CSV joined by `event_id`, so a fresh run's predictions can be
scored against a labels file from an earlier review pass (e.g.
`data/output/backup/<date>/events.csv`) without touching either file.

The join is honest about its own validity: `event_id` is
`{video_stem}_bike{track_id}`, and track ids only match across runs if
tracking reproduced them. `unmatched_*` counts are reported first-class,
and a high unmatched rate means the comparison is invalid — not merely
smaller.

Pure: CSV paths in, dicts out. Same `compute_classification_metrics` as
training and the reviewed-slice check, so all three report the same
"precision".
"""

import csv
from pathlib import Path

from . import config
from .classification_metrics import compute_classification_metrics
from .reviewed_accuracy import normalize_bool_label


def dense_thresholds(step=0.05, anchors=None):
    """The sweep grid: every `step` from `step` to just under 1.0, plus
    the `PHONE_THRESHOLD_SWEEP` anchor points (so this table always
    contains the exact operating points metrics.json reports, making the
    per-frame and per-crossing tables directly comparable row-for-row).
    Rounded to 3dp — a threshold is a policy value, not a float artifact."""
    anchors = config.PHONE_THRESHOLD_SWEEP if anchors is None else anchors
    grid = {round(step * i, 3) for i in range(1, int(round(1.0 / step)))}
    grid.update(round(a, 3) for a in anchors)
    return sorted(grid)


def read_probability_pairs(events_csv_path, labels_csv_path=None):
    """Collect `(prob, truth_label)` pairs — one per judged crossing.

    `prob` is the events CSV's `phone_flag_prob` (the per-crossing
    aggregate the pipeline actually thresholded); `truth_label` is
    `"true"`/`"false"` from the reviewed `phone_flag` — of the SAME file's
    reviewed rows by default, or of `labels_csv_path`'s joined by
    `event_id` when given.

    Returns `(pairs, excluded)`. Every row lands in `pairs` or exactly one
    `excluded` bucket:

    - `unreviewed`: the truth row isn't reviewed — no ground truth.
    - `non_answer`: the truth row's phone_flag doesn't normalize to
      true/false (blank, hand-edited junk).
    - `no_probability`: truth exists but the events row carries no
      parseable `phone_flag_prob` — no judge ran on that crossing (or the
      row predates the column).
    - `unmatched_label_rows`: reviewed labels rows whose event_id has no
      row at all in the events CSV (labels mode only).
    - `unmatched_event_rows`: events rows absent from the labels CSV
      (labels mode only). Both unmatched counts high -> the run didn't
      reproduce the labels file's track ids and this comparison is
      invalid, not merely smaller."""
    events_csv_path = Path(events_csv_path)
    excluded = {
        "unreviewed": 0,
        "non_answer": 0,
        "no_probability": 0,
        "unmatched_label_rows": 0,
        "unmatched_event_rows": 0,
    }
    pairs = []

    if not events_csv_path.exists():
        return pairs, excluded

    with open(events_csv_path, "r", newline="") as f:
        events_by_id = {row.get("event_id", ""): row for row in csv.DictReader(f)}

    if labels_csv_path is None:
        truth_rows = events_by_id
    else:
        labels_csv_path = Path(labels_csv_path)
        if not labels_csv_path.exists():
            return pairs, excluded
        with open(labels_csv_path, "r", newline="") as f:
            truth_rows = {row.get("event_id", ""): row for row in csv.DictReader(f)}
        excluded["unmatched_event_rows"] = sum(
            1 for event_id in events_by_id if event_id not in truth_rows
        )

    for event_id, truth_row in truth_rows.items():
        if labels_csv_path is not None and event_id not in events_by_id:
            excluded["unmatched_label_rows"] += 1
            continue

        if truth_row.get("review_status") != "reviewed":
            excluded["unreviewed"] += 1
            continue

        truth = normalize_bool_label(truth_row.get("phone_flag"))
        if truth is None:
            excluded["non_answer"] += 1
            continue

        try:
            prob = float(events_by_id[event_id].get("phone_flag_prob") or "")
        except ValueError:
            excluded["no_probability"] += 1
            continue

        pairs.append((prob, truth))

    return pairs, excluded


def sweep(pairs, thresholds=None, min_precision=None):
    """The operating table: per-threshold positive-class
    precision/recall/F1 + flagged count over `pairs`, plus a
    recommendation.

    The recommendation is `max recall subject to precision >=
    min_precision` — §2.4's stated policy (precision first: a missed
    positive gets caught at review, a false flag erodes trust in every
    published number) made mechanical. `recommended` is None when NO
    threshold clears the floor, which is itself the finding: the model
    isn't precision-viable at any operating point and needs data/training
    work, not threshold tuning."""
    thresholds = dense_thresholds() if thresholds is None else thresholds
    min_precision = (
        config.PHONE_SWEEP_MIN_PRECISION if min_precision is None else min_precision
    )

    y_true = [truth for _prob, truth in pairs]
    rows = []
    for threshold in thresholds:
        y_pred = [
            config.PHONE_CLASS_POSITIVE if prob >= threshold else config.PHONE_CLASS_NEGATIVE
            for prob, _truth in pairs
        ]
        metrics = compute_classification_metrics(y_true, y_pred, list(config.PHONE_CLASSES))
        positive = metrics["per_class"][config.PHONE_CLASS_POSITIVE]
        rows.append({
            "threshold": threshold,
            "precision": positive["precision"],
            "recall": positive["recall"],
            "f1": positive["f1"],
            "n_flagged": sum(1 for label in y_pred if label == config.PHONE_CLASS_POSITIVE),
        })

    viable = [r for r in rows if r["precision"] >= min_precision and r["n_flagged"] > 0]
    recommended = None
    if viable:
        recommended = max(viable, key=lambda r: (r["recall"], r["precision"]))["threshold"]

    n_positive = sum(1 for _prob, truth in pairs if truth == config.PHONE_CLASS_POSITIVE)
    return {
        "thresholds": rows,
        "n_pairs": len(pairs),
        "n_positive": n_positive,
        "min_precision": min_precision,
        "recommended": recommended,
    }


def sweep_events_csv(events_csv_path, labels_csv_path=None, thresholds=None,
                     min_precision=None):
    """The one-call entrypoint the CLI uses: read pairs, sweep, and report
    coverage in the same first-class way the reviewed-slice check does —
    an impressive table over 5% of the rows is not evidence."""
    pairs, excluded = read_probability_pairs(events_csv_path, labels_csv_path=labels_csv_path)
    report = sweep(pairs, thresholds=thresholds, min_precision=min_precision)

    scoreable_rows = len(pairs) + excluded["non_answer"] + excluded["no_probability"]
    report.update({
        "excluded": excluded,
        "reviewed_rows": scoreable_rows,
        "coverage": (len(pairs) / scoreable_rows) if scoreable_rows else 0.0,
    })
    return report
