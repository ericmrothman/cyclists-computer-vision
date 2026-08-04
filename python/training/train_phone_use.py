#!/usr/bin/env python3
"""CLI: fine-tune the phone-use classifier on the most recent dataset
split — Phase 7 (docs/SPEC.md §2.4.1, §4 Phase 7).

Consumes whatever `training/build_phone_dataset.py`'s most recent
`data/training/phone_use/v{N}/` produced (no `--dataset-dir` needed in the
common case — defaults to the highest existing version). Rebalances the
train split by oversampling the rare positive class, fine-tunes
`config.PHONE_CLASSIFIER_BASE_WEIGHTS` on it, writes the result to a
fresh, never-overwritten `data/models/phone_classifier_v{N}/` (`weights.pt`
+ `metrics.json` + the `dataset/` symlink tree it actually trained on),
and prints a precision/recall report plus a threshold sweep.

Direct sibling of `training/train_bike_type.py` — same shape, same
versioning, same "all the logic that doesn't need a GPU lives in
`vision/` and is unit-tested there" split (`vision/phone_use_training.py`,
`python/tests/test_phone_use_training.py`). Two differences, both
consequences of this being a rare-positive BINARY classifier rather than a
balanced 5-way one:

1. **The train split is oversampled, not class-weighted** — ultralytics'
   classification loss takes no per-class `weight=`, so rebalancing is
   done by staging a tree of symlinks with the minority class repeated.
   The dataset version itself is never modified.
2. **Evaluation thresholds the positive-class probability** rather than
   taking the top class, because §2.4 asks for a precision-oriented
   operating point rather than the accuracy-optimal one. The threshold is
   recorded in `metrics.json`, and a sweep over nearby thresholds is
   printed so the value in config can be chosen from real numbers.

Usage:

    python3 python/training/train_phone_use.py
    python3 python/training/train_phone_use.py --dry-run
    python3 python/training/train_phone_use.py --threshold 0.8 --epochs 60

Deliberately does NOT decide whether this new version should replace the
one currently being used for inference — see §6.2's promotion rule, which
needs two real trained versions to compare before it means anything.
"""

import argparse
import sys
from pathlib import Path

# python/training/train_phone_use.py -> up two levels is python/, where the
# `vision` package lives — same sys.path pattern as its siblings.
_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from vision import config  # noqa: E402
from vision.dataset import latest_version_dir, next_version_dir  # noqa: E402
from vision.phone_use_training import (  # noqa: E402
    build_metrics,
    build_train_kwargs,
    count_class_images,
    iter_val_images,
    plan_oversampling,
    positive_probability,
    stage_training_dir,
    write_metrics_json,
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset-dir", default=None,
        help="Versioned split to train on, e.g. data/training/phone_use/v2 "
             "(default: the highest-numbered existing version under "
             f"{config.PHONE_TRAINING_DIR}).",
    )
    parser.add_argument(
        "--models-dir", default=str(config.PHONE_MODELS_DIR),
        help="Base directory for versioned trained models — a new "
             f"{config.PHONE_MODEL_PREFIX}v{{N}}/ subdirectory is created each "
             f"run (default: {config.PHONE_MODELS_DIR}).",
    )
    parser.add_argument(
        "--base-weights", default=config.PHONE_CLASSIFIER_BASE_WEIGHTS,
        help="Pretrained classification weights to fine-tune from "
             f"(default: {config.PHONE_CLASSIFIER_BASE_WEIGHTS}).",
    )
    parser.add_argument(
        "--epochs", type=int, default=config.PHONE_TRAIN_EPOCHS,
        help=f"Training epochs (default: {config.PHONE_TRAIN_EPOCHS}).",
    )
    parser.add_argument(
        "--imgsz", type=int, default=config.PHONE_TRAIN_IMGSZ,
        help=f"Training/inference image size (default: {config.PHONE_TRAIN_IMGSZ}).",
    )
    parser.add_argument(
        "--seed", type=int, default=config.PHONE_TRAIN_SEED,
        help=f"Training seed (default: {config.PHONE_TRAIN_SEED}).",
    )
    parser.add_argument(
        "--target-class-ratio", type=float, default=config.PHONE_TRAIN_TARGET_CLASS_RATIO,
        help="Majority:minority frame ratio to oversample the TRAIN split down "
             f"to; 1.0 is fully balanced (default: "
             f"{config.PHONE_TRAIN_TARGET_CLASS_RATIO}). 0 disables oversampling.",
    )
    parser.add_argument(
        "--threshold", type=float, default=config.PHONE_DECISION_THRESHOLD,
        help="Positive-class probability at or above which a val frame counts as "
             "phone use, for the reported metrics (default: "
             f"{config.PHONE_DECISION_THRESHOLD}). Recorded in metrics.json.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report the dataset dir, the oversampling plan, and the exact train "
             "kwargs, without staging any files, importing ultralytics, or "
             "training anything.",
    )
    return parser


def resolve_dataset_dir(args):
    if args.dataset_dir:
        return Path(args.dataset_dir)
    return latest_version_dir(config.PHONE_TRAINING_DIR)


def main(argv=None):
    args = build_parser().parse_args(argv)

    dataset_dir = resolve_dataset_dir(args)
    if dataset_dir is None or not dataset_dir.exists():
        print(
            f"No dataset split found under {config.PHONE_TRAINING_DIR}. "
            "Run python3 python/training/build_phone_dataset.py first."
        )
        return 1

    train_counts = count_class_images(dataset_dir / "train")
    val_counts = count_class_images(dataset_dir / "val")
    if not any(train_counts.values()):
        print(f"{dataset_dir}/train has no images — nothing to train on.")
        return 1
    # Both classes are required, and this is worth failing loudly on rather
    # than letting ultralytics train a single-class classifier that predicts
    # one label with total confidence and reports perfect accuracy.
    missing = [label for label, n in train_counts.items() if n == 0]
    if missing:
        print(
            f"{dataset_dir}/train is missing images for: {', '.join(missing)}. "
            "A binary classifier needs both classes — rebuild the dataset once "
            "more crossings are reviewed."
        )
        return 1

    plan = plan_oversampling(train_counts, target_ratio=args.target_class_ratio)
    version_dir = next_version_dir(args.models_dir, prefix=config.PHONE_MODEL_PREFIX)
    stage_dir = version_dir / "dataset"
    kwargs = build_train_kwargs(
        dataset_dir=stage_dir,
        epochs=args.epochs,
        imgsz=args.imgsz,
        seed=args.seed,
        project_dir=args.models_dir,
        run_name=version_dir.name,
    )

    print(f"Dataset: {dataset_dir}")
    print(f"  train frames: {_fmt_counts(train_counts)}")
    print(f"  val frames:   {_fmt_counts(val_counts)}")
    print(
        f"\nOversampling train to a {plan['target_ratio']}:1 ratio "
        f"(repeats: {_fmt_counts(plan['repeats'])})"
    )
    print(f"  staged train frames: {_fmt_counts(plan['staged_counts'])}")
    if plan["achieved_ratio"] is not None:
        print(f"  resulting ratio: {plan['achieved_ratio']:.2f}:1")
    if plan["capped"]:
        print(
            f"  NOTE: {', '.join(plan['capped'])} hit the "
            f"{config.PHONE_TRAIN_MAX_OVERSAMPLE_FACTOR}x per-frame repeat cap, so the "
            "target ratio was NOT reached. That cap exists because repeating one "
            "frame past a point teaches the classifier that rider rather than the "
            "behavior — the real fix is more reviewed positive crossings, not a "
            "higher cap."
        )
    print(f"\nBase weights: {args.base_weights}")
    print(f"Will write to: {version_dir}")
    print(f"train() kwargs: {kwargs}")

    if args.dry_run:
        print("\n--dry-run: nothing staged, ultralytics not imported, nothing trained.")
        return 0

    print(f"\nStaging training tree at {stage_dir} (symlinks into {dataset_dir})...")
    staged = stage_training_dir(dataset_dir, stage_dir, plan["repeats"])
    for split_name in ("train", "val"):
        if split_name in staged["counts"]:
            print(f"  {split_name}: {_fmt_counts(staged['counts'][split_name])}")
    if staged["missing"]:
        print(f"  {dataset_dir} has no {'/'.join(staged['missing'])} split — aborting.")
        return 1

    from ultralytics import YOLO

    print("\nTraining...")
    model = YOLO(args.base_weights)
    model.train(**kwargs)

    best_weights = version_dir / "weights" / "best.pt"
    if not best_weights.exists():
        print(f"\nExpected trained weights at {best_weights} but they're missing — "
              "ultralytics may have written somewhere else. Aborting before "
              "evaluation.")
        return 1

    final_weights = version_dir / "weights.pt"
    final_weights.write_bytes(best_weights.read_bytes())
    print(f"\nSaved weights to {final_weights}")

    print("Evaluating on the val split...")
    trained_model = YOLO(str(final_weights))

    def predict_positive_prob(path):
        result = trained_model.predict(path, verbose=False)[0]
        prob_by_label = {
            result.names[i]: float(p) for i, p in enumerate(result.probs.data.tolist())
        }
        return positive_probability(prob_by_label)

    # Evaluate against the ORIGINAL dataset version's val split, not the
    # staged tree — identical files either way, but reading the source of
    # truth keeps the numbers independent of anything staging did.
    samples = iter_val_images(dataset_dir / "val", config.PHONE_CLASSES)
    y_true = [label for _path, label in samples]
    probs = [predict_positive_prob(path) for path, _label in samples]

    metrics = build_metrics(
        y_true, probs, threshold=args.threshold,
        extra={
            "dataset_dir": str(dataset_dir),
            "train_counts": train_counts,
            "staged_train_counts": plan["staged_counts"],
            "oversample_repeats": plan["repeats"],
            "oversample_capped": plan["capped"],
        },
    )
    metrics_path = version_dir / "metrics.json"
    write_metrics_json(metrics, metrics_path)

    positive = config.PHONE_CLASS_POSITIVE
    print(
        f"\nAt threshold {args.threshold}: accuracy {metrics['accuracy']:.3f} "
        f"({metrics['n_samples']} val frames)"
    )
    print("Per-class:")
    for label in config.PHONE_CLASSES:
        m = metrics["per_class"][label]
        print(f"  {label}: precision={m['precision']:.2f} recall={m['recall']:.2f} "
              f"f1={m['f1']:.2f} (n={m['support']})")

    print(f"\nThreshold sweep (for the {positive} class):")
    print("  thresh  precision  recall     f1   n_pred_pos")
    for row in metrics["threshold_sweep"]:
        print(
            f"  {row['threshold']:>6.2f}  {row['precision']:>9.2f}  "
            f"{row['recall']:>6.2f}  {row['f1']:>5.2f}  {row['n_predicted_positive']:>10d}"
        )
    print(
        "  (§2.4 wants PRECISION over recall — a missed phone-use crossing gets "
        "corrected at review,\n   a wrongly-flagged one erodes trust. Pick "
        "config.PHONE_DECISION_THRESHOLD off this table, watching\n   "
        "n_pred_pos: high precision over two predictions isn't precision.)"
    )
    print(f"\nMetrics written to {metrics_path}")

    return 0


def _fmt_counts(counts):
    return ", ".join(f"{label}={counts[label]}" for label in sorted(counts))


if __name__ == "__main__":
    sys.exit(main())
