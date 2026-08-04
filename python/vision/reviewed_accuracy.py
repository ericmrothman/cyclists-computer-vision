"""Reviewed-slice cross-check — docs/SPEC.md §5.3.

Held-out validation (§2.4.1, §2.5.5) answers "how well does this model score
against its own dataset's val split." This module answers the question §5.3
calls "the actual ground truth that matters for the story": how often did the
classifier's prefilled guess match what a human actually said about a real
crossing?

Those are different numbers and can disagree badly. A val split is drawn from
the same reviewed pool the model trained on, sampled and balanced by the
builder — the negative-frame cap and the positive oversampling both push it
away from the real distribution on purpose. The reviewed slice of
`events.csv` has no such shaping: it's every crossing a human looked at, in
whatever mix the footage actually contains. A phone-use classifier can post
0.9 val precision on a 3:1 capped split and still be wrong most of the time
it fires in a world where phone use is 1-in-50, because precision moves with
base rate and val precision has had the base rate engineered out of it.

**What makes this computable at all.** It reads `{field}_pred` (the
algorithm's guess, write-once) against `{field}` (the published value, which
is the reviewer's after review). Before those `_pred` columns existed the
review tool overwrote the guess in place, so this comparison could not be
computed at all — see CSV_FIELDNAMES' comment in config.py. Which means
coverage is partial by construction: any row reviewed before `_pred` landed
has a blank guess and is excluded. `summarize` reports that exclusion as a
first-class number rather than quietly averaging over a smaller set, because
"87% agreement" means something very different at 12 rows than at 400.

Pure: takes a CSV path, returns dicts. No model, no ultralytics.
"""

import csv
from collections import defaultdict
from pathlib import Path

from . import config
from .classification_metrics import compute_classification_metrics

# Reviewer answers that are not a claim about the world, and so cannot be
# scored against a prediction. "unsure" is a legitimate bike_type answer
# meaning "no reliable ground truth here" (§2.5.3) — counting it as a
# disagreement would punish a model for a call the human declined to make.
_NON_ANSWERS = {"", "unsure"}


def read_prediction_pairs(events_csv_path, field, pred_field=None):
    """Collect `(predicted, actual)` pairs for one field over the reviewed
    slice of `events_csv_path`.

    Returns `(pairs, excluded)`, where `excluded` counts every reviewed row
    that could NOT contribute and why:

    - `unreviewed`: not reviewed yet, so there's no ground truth.
    - `no_prediction`: reviewed, but `{field}_pred` is blank — either no
      model existed when the row was written, or the row predates the
      `_pred` columns. This is the number that says how much of the
      reviewed slice this check can actually see.
    - `non_answer`: the reviewer's value is blank or `unsure`, i.e. not a
      claim to score against.

    Nothing is silently dropped; every row lands in `pairs` or in exactly
    one `excluded` bucket."""
    events_csv_path = Path(events_csv_path)
    pred_field = f"{field}_pred" if pred_field is None else pred_field

    excluded = {"unreviewed": 0, "no_prediction": 0, "non_answer": 0}
    pairs = []

    if not events_csv_path.exists():
        return pairs, excluded

    with open(events_csv_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("review_status") != "reviewed":
                excluded["unreviewed"] += 1
                continue

            predicted = (row.get(pred_field) or "").strip()
            if not predicted:
                excluded["no_prediction"] += 1
                continue

            actual = (row.get(field) or "").strip()
            if actual.lower() in _NON_ANSWERS:
                excluded["non_answer"] += 1
                continue

            pairs.append((predicted, actual))

    return pairs, excluded


def summarize(events_csv_path, field, labels, pred_field=None, normalize=None):
    """Full §5.3 report for one field: per-class precision/recall/F1 plus a
    confusion matrix over the reviewed slice, computed through the same
    `compute_classification_metrics` the training scripts use — so a
    reviewed-slice number and a val-split number are directly comparable
    rather than two different implementations of "precision".

    `normalize` maps a raw cell value to a comparison label; phone_flag needs
    it because `True`/`true`/`False` all appear in a hand-editable CSV while
    the model's class labels are the strings `"true"`/`"false"`.

    Returns the metrics dict plus:

    - `n_pairs` / `excluded` / `reviewed_rows`: what this was computed over.
    - `coverage`: `n_pairs / reviewed_rows` — the fraction of the reviewed
      slice this check could actually see. Reported because a high agreement
      rate over 5% of the reviewed rows is not evidence of anything, and
      that's exactly the state right after the `_pred` columns land.
    - `disagreements`: `{(predicted, actual): count}`, sorted — the actually
      actionable output. "predicted regular_citibike, human said
      electric_citibike, 14 times" tells you what to fix; a single F1 number
      does not."""
    pairs, excluded = read_prediction_pairs(events_csv_path, field, pred_field=pred_field)
    if normalize is not None:
        pairs = [(normalize(p), normalize(a)) for p, a in pairs]
        pairs = [(p, a) for p, a in pairs if p is not None and a is not None]

    y_pred = [p for p, _a in pairs]
    y_true = [a for _p, a in pairs]
    metrics = compute_classification_metrics(y_true, y_pred, list(labels))

    disagreements = defaultdict(int)
    for predicted, actual in pairs:
        if predicted != actual:
            disagreements[(predicted, actual)] += 1

    reviewed_rows = len(pairs) + excluded["no_prediction"] + excluded["non_answer"]
    metrics.update({
        "field": field,
        "n_pairs": len(pairs),
        "excluded": excluded,
        "reviewed_rows": reviewed_rows,
        "coverage": (len(pairs) / reviewed_rows) if reviewed_rows else 0.0,
        "disagreements": [
            {"predicted": p, "actual": a, "count": n}
            for (p, a), n in sorted(disagreements.items(), key=lambda kv: -kv[1])
        ],
    })
    return metrics


def normalize_bool_label(value):
    """`"True"`/`"true"`/`"1"` -> `"true"`, `"False"`/`"false"`/`"0"` ->
    `"false"`, anything else -> `None` (dropped from the comparison).

    Maps onto `config.PHONE_CLASSES` so a reviewed-slice confusion matrix
    uses the same two labels as the trained model's own metrics.json. The
    tolerance is not hypothetical: `phone_flag` is written as a Python bool
    by the pipeline, as a JSON bool by the review tool, and is hand-editable
    in the CSV, so all of these spellings genuinely occur."""
    text = str(value).strip().lower()
    if text in ("true", "1"):
        return config.PHONE_CLASS_POSITIVE
    if text in ("false", "0"):
        return config.PHONE_CLASS_NEGATIVE
    return None


def summarize_phone_use(events_csv_path):
    """§5.3 cross-check for `phone_flag` (§2.4)."""
    return summarize(
        events_csv_path, "phone_flag", config.PHONE_CLASSES,
        normalize=normalize_bool_label,
    )


def summarize_bike_type(events_csv_path):
    """§5.3 cross-check for `bike_type` (§2.5).

    Scored over `BIKE_TYPE_TRAINABLE_CLASSES`, not `BIKE_TYPE_CLASSES` —
    `unsure` is a reviewer answer, not a class the model predicts, and
    `read_prediction_pairs` has already excluded those rows."""
    return summarize(events_csv_path, "bike_type", config.BIKE_TYPE_TRAINABLE_CLASSES)
