"""Shared classification-metrics helpers — extracted out of
`vision/bike_type_training.py` (Phase 6, docs/SPEC.md §2.5.5) so
`vision/phone_use_training.py` (Phase 7, §2.4) can compute the exact same
precision/recall/F1/confusion-matrix report over a binary label without
duplicating the logic (or importing a module named "bike_type_training"
just to get a generic metrics function out of it).

`vision/bike_type_training.py` re-exports `compute_classification_metrics`/
`write_metrics_json` from here rather than redefining them, so every
existing import of those two names keeps working unchanged.

Nothing here imports `ultralytics` or anything phone/bike-type-specific —
just `sklearn.metrics` + `json`, so this is testable with zero GPU/model
cost regardless of which classifier is calling it.
"""

import json
from pathlib import Path

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def compute_classification_metrics(y_true, y_pred, labels):
    """Per-class precision/recall/F1/support + a confusion matrix, over
    a fixed `labels` order (so e.g. a class with zero validation
    examples this run still gets a well-defined, all-zero row rather
    than silently vanishing from the report). Returns a plain,
    JSON-serializable dict:

    - `labels`: the label order used for `confusion_matrix`'s rows/cols.
    - `per_class`: `{label: {precision, recall, f1, support}}`.
    - `accuracy`: overall accuracy (correct / total).
    - `confusion_matrix`: `labels x labels`, rows=true, cols=predicted.
    - `n_samples`: total examples this was computed over.

    `labels` need not be strings — bool labels (phone-use's True/False)
    work exactly the same way as bike-type's string taxonomy, since
    sklearn's metric functions only require `==`-comparable, hashable
    values.

    `y_true`/`y_pred` may be empty (e.g. a dataset version whose val
    split somehow ended up with zero examples) — sklearn's own metric
    functions raise ValueError on empty input rather than returning
    all-zeros, so that case is handled explicitly here instead of
    letting an empty val set crash an otherwise-successful training run.
    """
    if not y_true:
        per_class = {
            label: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
            for label in labels
        }
        return {
            "labels": list(labels),
            "per_class": per_class,
            "accuracy": 0.0,
            "confusion_matrix": [[0] * len(labels) for _ in labels],
            "n_samples": 0,
        }

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {}

    for i, label in enumerate(labels):
        per_class[label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    n_samples = len(y_true)
    n_correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = (n_correct / n_samples) if n_samples else 0.0

    return {
        "labels": [str(label) for label in labels],
        "per_class": {str(label): per_class[label] for label in labels},
        "accuracy": accuracy,
        "confusion_matrix": cm.tolist(),
        "n_samples": n_samples,
    }


def write_metrics_json(metrics, path):
    """Write `metrics` (from `compute_classification_metrics`) to `path`
    as pretty-printed JSON — the on-disk artifact both classifiers write
    alongside their `weights.pt`/`model.joblib`, and the thing §6.2's
    promotion rule will eventually diff two versions of."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
