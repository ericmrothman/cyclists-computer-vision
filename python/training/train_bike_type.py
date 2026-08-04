#!/usr/bin/env python3
"""CLI: fine-tune the bike-type classifier on the most recent dataset
split — Phase 6, second slice (docs/SPEC.md §2.5.5, §4 Phase 6).

Consumes whatever `training/build_bike_type_dataset.py`'s most recent
`data/training/bike_type/v{N}/` produced (no `--dataset-dir` needed in
the common case — defaults to the highest existing version). Fine-tunes
`config.BIKE_TYPE_CLASSIFIER_BASE_WEIGHTS` (YOLO11's classification
variant) on it, writes the result to a fresh, never-overwritten
`data/models/bike_type_classifier_v{N}/` (weights.pt + metrics.json),
and prints a per-class precision/recall/F1 report.

All the decision logic that doesn't need a real model/GPU (which
directories to read/write, how to turn samples into metrics) lives in
`vision/bike_type_training.py`, fully unit-tested on its own (see
`python/tests/test_bike_type_training.py`) — this script is just
argument parsing + the two real `ultralytics` calls (train, then predict
over the val set for our own metrics) + printing a human-readable
report.

Usage:

    python3 python/training/train_bike_type.py
    python3 python/training/train_bike_type.py --dry-run
    python3 python/training/train_bike_type.py --dataset-dir data/training/bike_type/v2 --epochs 50

Deliberately does NOT decide whether a new version should replace an
existing "production" model — see §6.2's promotion rule, the next slice
once there's more than one real trained version to compare.
"""

import argparse
import sys
from pathlib import Path

# python/training/train_bike_type.py -> up two levels is python/, where
# the `vision` package lives — same sys.path pattern as
# training/build_bike_type_dataset.py.
_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from vision import config  # noqa: E402
from vision.bike_type_training import (  # noqa: E402
    build_train_kwargs,
    collect_predictions,
    compute_classification_metrics,
    iter_val_images,
    write_metrics_json,
)
from vision.dataset import latest_version_dir, next_version_dir  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset-dir", default=None,
        help="Versioned split to train on, e.g. data/training/bike_type/v2 "
             "(default: the highest-numbered existing version under "
             f"{config.BIKE_TYPE_TRAINING_DIR}).",
    )
    parser.add_argument(
        "--models-dir", default=str(config.BIKE_TYPE_MODELS_DIR),
        help="Base directory for versioned trained models — a new "
             f"bike_type_classifier_v{{N}}/ subdirectory is created each run "
             f"(default: {config.BIKE_TYPE_MODELS_DIR}).",
    )
    parser.add_argument(
        "--base-weights", default=config.BIKE_TYPE_CLASSIFIER_BASE_WEIGHTS,
        help="Pretrained classification weights to fine-tune from "
             f"(default: {config.BIKE_TYPE_CLASSIFIER_BASE_WEIGHTS}).",
    )
    parser.add_argument(
        "--epochs", type=int, default=config.BIKE_TYPE_TRAIN_EPOCHS,
        help=f"Training epochs (default: {config.BIKE_TYPE_TRAIN_EPOCHS}).",
    )
    parser.add_argument(
        "--imgsz", type=int, default=config.BIKE_TYPE_TRAIN_IMGSZ,
        help=f"Training/inference image size (default: {config.BIKE_TYPE_TRAIN_IMGSZ}).",
    )
    parser.add_argument(
        "--seed", type=int, default=config.BIKE_TYPE_TRAIN_SEED,
        help=f"Training seed (default: {config.BIKE_TYPE_TRAIN_SEED}).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report which dataset dir would be used and the exact train "
             "kwargs, without importing ultralytics or training anything.",
    )
    return parser


def resolve_dataset_dir(args):
    if args.dataset_dir:
        return Path(args.dataset_dir)
    return latest_version_dir(config.BIKE_TYPE_TRAINING_DIR)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    dataset_dir = resolve_dataset_dir(args)
    if dataset_dir is None or not dataset_dir.exists():
        print(
            f"No dataset split found under {config.BIKE_TYPE_TRAINING_DIR}. "
            "Run python3 python/training/build_bike_type_dataset.py first."
        )
        return 1

    classes = sorted(p.name for p in (dataset_dir / "val").iterdir() if p.is_dir()) \
        if (dataset_dir / "val").is_dir() else []
    if not classes:
        print(f"{dataset_dir} has no val/{{class}}/ subdirectories — nothing to train on.")
        return 1

    version_dir = next_version_dir(args.models_dir, prefix=config.BIKE_TYPE_MODEL_PREFIX)
    kwargs = build_train_kwargs(
        dataset_dir=dataset_dir,
        epochs=args.epochs,
        imgsz=args.imgsz,
        seed=args.seed,
        project_dir=args.models_dir,
        run_name=version_dir.name,
    )

    print(f"Dataset: {dataset_dir} (classes: {', '.join(classes)})")
    print(f"Base weights: {args.base_weights}")
    print(f"Will write to: {version_dir}")
    print(f"train() kwargs: {kwargs}")

    if args.dry_run:
        print("\n--dry-run: not importing ultralytics, not training anything.")
        return 0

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

    def predict_one(path):
        result = trained_model.predict(path, verbose=False)[0]
        return result.names[int(result.probs.top1)]

    samples = iter_val_images(dataset_dir / "val", classes)
    y_true, y_pred = collect_predictions(samples, predict_one)
    metrics = compute_classification_metrics(y_true, y_pred, classes)
    # Which split these numbers came from. Recorded (as train_phone_use.py
    # already does) because §6.2's promotion gate has to re-evaluate the
    # PREVIOUS version on the CANDIDATE's split, and it needs to know which
    # split that is — see training/promote_model.py.
    metrics["dataset_dir"] = str(dataset_dir)

    metrics_path = version_dir / "metrics.json"
    write_metrics_json(metrics, metrics_path)

    print(f"\nOverall accuracy: {metrics['accuracy']:.3f} ({metrics['n_samples']} val images)")
    print("Per-class:")
    for label in classes:
        m = metrics["per_class"][label]
        print(f"  {label}: precision={m['precision']:.2f} recall={m['recall']:.2f} "
              f"f1={m['f1']:.2f} (n={m['support']})")
    print(f"\nMetrics written to {metrics_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
