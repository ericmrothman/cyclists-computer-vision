"""Phone-use classifier training — Phase 7 (docs/SPEC.md §2.4.1).

Same split as its bike-type sibling (`vision/bike_type_training.py` +
`training/train_bike_type.py`): the decision logic that needs no model,
no GPU, and no real images lives here and is unit-tested on its own
(`python/tests/test_phone_use_training.py`); the thin CLI
(`python/training/train_phone_use.py`) makes the two real `ultralytics`
calls and prints a report.

The generic half — `build_train_kwargs`, `iter_val_images`,
`collect_predictions`, `class_from_val_path`, and the metrics functions —
is imported from `vision/classification_training.py` and
`vision/classification_metrics.py` and re-exported below, so a caller
gets everything it needs from this one module. What's left, and the
reason this module exists at all, is the two things a rare-positive
BINARY classifier needs that a balanced 5-way one doesn't:

**1. Rebalancing, done by oversampling.** Positives are inherently rare
(most crossings aren't phone use). §2.4.1 calls for class weighting or
oversampling, and the choice between them isn't a preference — it's a
constraint of the tool. Ultralytics' classification loss is a bare
mean-reduction `F.cross_entropy` with no per-class `weight=` argument
(verified against 8.4.102), so there is no class-weight kwarg for
`train()` to accept. Oversampling achieves the same effective reweighting
with the library as it actually is.

The oversampling is done by **staging a tree of symlinks** into the
dataset version rather than by editing that version in place, for two
reasons. A dataset `v{N}/` is an immutable artifact — §2.5.7's "old
versions are never overwritten" is what makes "trained on v3" a
meaningful citation, and that has to hold for datasets as much as for
models. And putting the staged tree inside the *model's* own directory
means the exact set of images a model trained on, duplicates included, is
recorded next to its weights. Symlinks make this cost effectively no
disk.

`val/` is linked straight through and **never oversampled.** Duplicating
validation frames would inflate the rare class's apparent support and
flatter its precision — corrupting exactly the numbers §6.2's promotion
gate reads to decide whether a new version regressed.

**2. A threshold, reported and recorded.** A binary classifier's
precision and recall are meaningless without stating the operating point.
§2.4 wants a precision-oriented one rather than plain argmax (a missed
phone-use crossing gets caught at human review, §2.7.4; a wrongly-flagged
one erodes trust in every flagged number), so evaluation here thresholds
the positive-class probability instead of taking the top class. The
threshold used goes into `metrics.json`, alongside a sweep over
`PHONE_THRESHOLD_SWEEP` — free, since every val probability is already
computed, and it's what turns picking `PHONE_DECISION_THRESHOLD` into
reading a table rather than guessing. §6.2's gate must compare two
versions at the *same* threshold; recording it is what makes that
checkable.
"""

import math
import os
from collections import defaultdict
from pathlib import Path

from . import config
from .classification_metrics import (  # noqa: F401
    compute_classification_metrics,
    write_metrics_json,
)
from .classification_training import (  # noqa: F401
    build_train_kwargs,
    class_from_val_path,
    collect_predictions,
    iter_val_images,
)

# Suffix marking an oversampled duplicate link. Distinctive on purpose: a
# glob for it tells you exactly which files in a staged tree are repeats,
# and it can't collide with the `{event_id}_f{i}.jpg` names
# `phone_dataset.materialize_dataset` writes.
_DUP_SUFFIX = "__dup"


def count_class_images(split_dir, classes=None):
    """`{label: n_image_files}` for one split directory (`train/` or
    `val/`) of a dataset version. Missing class subdirectories count 0
    rather than being absent, so callers can compare two labels without
    first checking which ones exist."""
    classes = config.PHONE_CLASSES if classes is None else classes
    split_dir = Path(split_dir)
    counts = {}
    for label in classes:
        class_dir = split_dir / label
        if not class_dir.is_dir():
            counts[label] = 0
            continue
        counts[label] = sum(1 for p in class_dir.iterdir() if p.is_file())
    return counts


def plan_oversampling(counts, target_ratio=None, max_factor=None):
    """How many times to repeat each class's training frames so the
    majority class outnumbers each minority class by at most
    `target_ratio` (1.0 = fully balanced).

    Pure: takes the `{label: n}` counts from `count_class_images` and
    returns a plan, so the whole rebalancing policy is testable without
    staging a single file.

    Returns `{"repeats": {label: int >= 1}, "target_ratio",
    "achieved_ratio", "capped": [label, ...], "staged_counts"}`.

    `capped` is the honest part. `max_factor`
    (`PHONE_TRAIN_MAX_OVERSAMPLE_FACTOR`) bounds how many times one frame
    may be repeated, so a degenerate input (six positives against the
    full capped negative set) falls short of the target ratio rather than
    hitting it by 30x-duplicating six images — which would teach the
    classifier those six riders, not the behavior. When that happens the
    label lands in `capped` and `achieved_ratio` reports what was
    actually reached, for the CLI to warn about.

    A class with zero images gets `1` (nothing to repeat) and is ignored
    when computing the ratio — a dataset missing a class entirely is the
    builder's problem to report, not something to paper over here."""
    target_ratio = (
        config.PHONE_TRAIN_TARGET_CLASS_RATIO if target_ratio is None else target_ratio
    )
    max_factor = (
        config.PHONE_TRAIN_MAX_OVERSAMPLE_FACTOR if max_factor is None else max_factor
    )

    present = {label: n for label, n in counts.items() if n > 0}
    repeats = {label: 1 for label in counts}

    if len(present) < 2 or target_ratio <= 0:
        staged = dict(counts)
        return {
            "repeats": repeats,
            "target_ratio": target_ratio,
            "achieved_ratio": _max_ratio(staged),
            "capped": [],
            "staged_counts": staged,
        }

    majority = max(present.values())
    capped = []
    for label, n in present.items():
        # Enough copies that this class reaches majority/target_ratio.
        desired = majority / target_ratio
        factor = max(1, math.ceil(desired / n))
        if factor > max_factor:
            factor = max_factor
            capped.append(label)
        repeats[label] = factor

    staged = {label: counts[label] * repeats[label] for label in counts}
    return {
        "repeats": repeats,
        "target_ratio": target_ratio,
        "achieved_ratio": _max_ratio(staged),
        "capped": sorted(capped),
        "staged_counts": staged,
    }


def _max_ratio(counts):
    """Largest majority:minority ratio among classes that have any images
    — the single number describing how imbalanced a split still is.
    `None` when fewer than two classes are present, since a ratio against
    nothing is meaningless."""
    present = [n for n in counts.values() if n > 0]
    if len(present) < 2:
        return None
    return max(present) / min(present)


def stage_training_dir(dataset_dir, stage_dir, repeats=None):
    """Build `stage_dir/{train,val}/{label}/` as symlinks back into
    `dataset_dir`, repeating each `train/` file `repeats[label]` times.

    The one impure function here. Returns
    `{"counts": {split: {label: n_links}}, "missing": [rel_path, ...]}`.

    `val/` ignores `repeats` entirely and is always linked 1:1 — see this
    module's docstring for why oversampling validation data would corrupt
    §6.2's promotion numbers.

    Idempotent: an existing link of the right name is left alone, so a
    re-run after an interrupted training doesn't fail on `FileExistsError`.
    Falls back to copying when the filesystem refuses a symlink (some
    network and Windows filesystems do) rather than aborting a training
    run over it."""
    repeats = {} if repeats is None else repeats
    dataset_dir = Path(dataset_dir)
    stage_dir = Path(stage_dir)
    counts = defaultdict(lambda: defaultdict(int))
    missing = []

    for split_name in ("train", "val"):
        split_src = dataset_dir / split_name
        if not split_src.is_dir():
            missing.append(split_name)
            continue
        for class_dir in sorted(p for p in split_src.iterdir() if p.is_dir()):
            label = class_dir.name
            dest_dir = stage_dir / split_name / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            # Only the train split is rebalanced.
            n_copies = max(1, int(repeats.get(label, 1))) if split_name == "train" else 1
            for src in sorted(p for p in class_dir.iterdir() if p.is_file()):
                for copy_index in range(n_copies):
                    name = src.name if copy_index == 0 else (
                        f"{src.stem}{_DUP_SUFFIX}{copy_index}{src.suffix}"
                    )
                    _link_or_copy(src.resolve(), dest_dir / name)
                    counts[split_name][label] += 1

    return {
        "counts": {split: dict(labels) for split, labels in counts.items()},
        "missing": missing,
    }


def _link_or_copy(src, dest):
    if dest.exists() or dest.is_symlink():
        return
    try:
        os.symlink(src, dest)
    except OSError:
        import shutil

        shutil.copy2(src, dest)


def positive_probability(prob_by_label, positive_label=None):
    """Pull the positive class's probability out of a `{label: prob}` map.

    Exists to absorb one real failure mode rather than let it become a
    silent wrong answer: a model trained on a dataset version that
    somehow contained only negatives has no positive class at all, so the
    map has no such key. That's 0.0 — no evidence of phone use — not a
    `KeyError` mid-evaluation."""
    positive_label = config.PHONE_CLASS_POSITIVE if positive_label is None else positive_label
    return float(prob_by_label.get(positive_label, 0.0))


def label_from_probability(prob, threshold=None):
    """Threshold a positive-class probability into a class label. `>=`,
    not `>`, so a threshold of 1.0 can still flag a fully-confident
    prediction."""
    threshold = config.PHONE_DECISION_THRESHOLD if threshold is None else threshold
    return config.PHONE_CLASS_POSITIVE if prob >= threshold else config.PHONE_CLASS_NEGATIVE


def threshold_sweep(y_true, probs, thresholds=None, classes=None):
    """Positive-class precision/recall/F1 at each of `thresholds`.

    The table that turns choosing `PHONE_DECISION_THRESHOLD` into reading
    real numbers instead of picking one a priori (§2.4's
    precision-oriented threshold). Computed through the same
    `compute_classification_metrics` as the headline report, so the row at
    the chosen threshold matches `metrics.json`'s `per_class` exactly
    rather than being a second, subtly different implementation.

    `n_predicted_positive` is included because precision at a high
    threshold can look excellent off two predictions, and the count is
    what makes that visible."""
    thresholds = config.PHONE_THRESHOLD_SWEEP if thresholds is None else thresholds
    classes = config.PHONE_CLASSES if classes is None else classes
    positive = config.PHONE_CLASS_POSITIVE

    rows = []
    for threshold in thresholds:
        y_pred = [label_from_probability(p, threshold) for p in probs]
        metrics = compute_classification_metrics(y_true, y_pred, classes)
        per_class = metrics["per_class"].get(positive, {})
        rows.append({
            "threshold": float(threshold),
            "precision": per_class.get("precision", 0.0),
            "recall": per_class.get("recall", 0.0),
            "f1": per_class.get("f1", 0.0),
            "n_predicted_positive": sum(1 for label in y_pred if label == positive),
        })
    return rows


def build_metrics(y_true, probs, threshold=None, thresholds=None, classes=None,
                 extra=None):
    """The full `metrics.json` payload: the standard per-class report at
    `threshold`, plus the threshold itself, plus a `threshold_sweep`.

    Recording `threshold` is not decoration — §6.2's promotion gate
    compares a new version's per-class precision/recall against the
    previous version's, and those numbers only mean the same thing if
    both were computed at the same operating point. Without the value on
    disk there's no way to check that, and a threshold change would read
    as a model regression (or, worse, as an improvement).

    `extra` (the staged/oversampling counts the training script has and
    this function doesn't) is merged in at the top level, so what a model
    trained on travels with how it scored."""
    threshold = config.PHONE_DECISION_THRESHOLD if threshold is None else threshold
    classes = config.PHONE_CLASSES if classes is None else classes

    y_pred = [label_from_probability(p, threshold) for p in probs]
    metrics = compute_classification_metrics(y_true, y_pred, classes)
    metrics["threshold"] = float(threshold)
    metrics["threshold_sweep"] = threshold_sweep(
        y_true, probs, thresholds=thresholds, classes=classes,
    )
    if extra:
        metrics.update(extra)
    return metrics
