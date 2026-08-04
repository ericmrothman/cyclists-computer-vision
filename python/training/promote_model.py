#!/usr/bin/env python3
"""CLI: decide whether a newly trained classifier version may replace the
one currently serving inference — docs/SPEC.md §6.2's promotion rule.

Works for either classifier (`--kind phone` / `--kind bike-type`). On a
pass it writes a `promoted.json` marker into the candidate's version
directory, which is what `vision/promotion.py`'s `production_version_dir`
(and therefore both inference wrappers) reads to pick a model. On a refusal
it writes nothing and prints exactly which class regressed by how much.

**Why this re-runs the previous model instead of reading its metrics.json.**
The obvious implementation — diff the two `metrics.json` files — is wrong,
and wrong in a direction that biases toward promoting. Each version's
metrics were computed on its OWN dataset version's val split, and the reason
to retrain at all is that new reviewed crossings arrived, so the candidate's
split is a different and usually easier, better-covered set of frames.
Comparing v1-on-v1's-split with v2-on-v2's-split measures two models on two
different exams. §6.2's "on the same held-out validation split used by the
previous version" is a real instruction, so this script loads the previous
model's weights and evaluates them on the CANDIDATE's val split, then
compares two numbers that finally mean the same thing.

That's the expensive part (one extra full val-set inference pass) and it's
the only reason this needs ultralytics at all. All the decision logic is in
`vision/promotion.py`, unit-tested with no model
(`python/tests/test_promotion.py`).

Usage:

    python3 python/training/promote_model.py --kind phone
    python3 python/training/promote_model.py --kind bike-type --dry-run
    python3 python/training/promote_model.py --kind phone --candidate data/models/phone_classifier_v3

The first version of a classifier is promoted unconditionally — there's
nothing to regress against — but still gets a marker recording that as the
reason, so "why is this in production" is always answerable from disk.
"""

import argparse
import sys
from pathlib import Path

_PYTHON_DIR = Path(__file__).resolve().parent.parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from vision import config  # noqa: E402
from vision.classification_metrics import compute_classification_metrics  # noqa: E402
from vision.classification_training import collect_predictions, iter_val_images  # noqa: E402
from vision.dataset import latest_version_dir  # noqa: E402
from vision.promotion import (  # noqa: E402
    compare_versions,
    previous_promoted_version_dir,
    read_metrics,
    write_promotion_marker,
)

# Per-classifier wiring: everything that differs between the two kinds, in
# one table, so the logic below is kind-agnostic.
KINDS = {
    "phone": {
        "models_dir": config.PHONE_MODELS_DIR,
        "prefix": config.PHONE_MODEL_PREFIX,
        "training_dir": config.PHONE_TRAINING_DIR,
        "classes": config.PHONE_CLASSES,
        "binary": True,
    },
    "bike-type": {
        "models_dir": config.BIKE_TYPE_MODELS_DIR,
        "prefix": config.BIKE_TYPE_MODEL_PREFIX,
        "training_dir": config.BIKE_TYPE_TRAINING_DIR,
        "classes": config.BIKE_TYPE_TRAINABLE_CLASSES,
        "binary": False,
    },
}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=sorted(KINDS), required=True,
                        help="Which classifier to evaluate for promotion.")
    parser.add_argument("--candidate", default=None,
                        help="Version directory to consider promoting "
                             "(default: the highest-numbered one).")
    parser.add_argument("--previous", default=None,
                        help="Version directory to compare against (default: the "
                             "currently-promoted one, else the highest below the "
                             "candidate).")
    parser.add_argument("--val-dir", default=None,
                        help="Validation split to evaluate BOTH models on (default: "
                             "the val/ of the candidate's own dataset version, read "
                             "from its metrics.json, else the latest dataset "
                             "version).")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Positive-class threshold for a binary classifier "
                             f"(default: {config.PHONE_DECISION_THRESHOLD}). Both "
                             "models are scored at this same value — comparing "
                             "across thresholds is meaningless.")
    parser.add_argument("--precision-tolerance", type=float,
                        default=config.MODEL_PROMOTION_PRECISION_TOLERANCE,
                        help="How far a class's precision may fall before the "
                             f"candidate is refused (default: "
                             f"{config.MODEL_PROMOTION_PRECISION_TOLERANCE}). Recall "
                             "gets no tolerance — see §6.2.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report the verdict without writing a promotion marker.")
    return parser


def resolve_val_dir(args, spec, candidate):
    if args.val_dir:
        return Path(args.val_dir)
    # train_phone_use.py records the dataset it trained on; prefer that over
    # guessing, so the split really is the candidate's own.
    metrics = read_metrics(candidate) or {}
    recorded = metrics.get("dataset_dir")
    if recorded and (Path(recorded) / "val").is_dir():
        return Path(recorded) / "val"
    latest = latest_version_dir(spec["training_dir"])
    return (latest / "val") if latest else None


def evaluate(weights_path, val_dir, classes, threshold, binary):
    """Score one model over `val_dir`, returning a metrics dict in the same
    shape both training scripts write — so `compare_versions` sees two
    directly comparable reports regardless of which model produced them."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    samples = iter_val_images(val_dir, classes)
    if not samples:
        return None

    if binary:
        positive = config.PHONE_CLASS_POSITIVE

        def predict_one(path):
            result = model.predict(path, verbose=False)[0]
            probs = {
                result.names[i]: float(p)
                for i, p in enumerate(result.probs.data.tolist())
            }
            return positive if probs.get(positive, 0.0) >= threshold else \
                config.PHONE_CLASS_NEGATIVE
    else:
        def predict_one(path):
            result = model.predict(path, verbose=False)[0]
            return result.names[int(result.probs.top1)]

    y_true, y_pred = collect_predictions(samples, predict_one)
    metrics = compute_classification_metrics(y_true, y_pred, list(classes))
    # Stamped so compare_versions' threshold check has something to compare;
    # for a multi-class model both sides are None, which matches.
    metrics["threshold"] = float(threshold) if binary else None
    return metrics


def main(argv=None):
    args = build_parser().parse_args(argv)
    spec = KINDS[args.kind]
    threshold = config.PHONE_DECISION_THRESHOLD if args.threshold is None else args.threshold

    candidate = Path(args.candidate) if args.candidate else latest_version_dir(
        spec["models_dir"], prefix=spec["prefix"],
    )
    if candidate is None or not candidate.exists():
        print(f"No trained {args.kind} version found under {spec['models_dir']}. "
              f"Nothing to promote.")
        return 1

    previous = Path(args.previous) if args.previous else previous_promoted_version_dir(
        spec["models_dir"], prefix=spec["prefix"], exclude=candidate,
    )

    print(f"Candidate: {candidate}")
    print(f"Previous:  {previous if previous else '(none — first version)'}")

    if previous is None:
        verdict = compare_versions(None, read_metrics(candidate),
                                   precision_tolerance=args.precision_tolerance)
        _report(verdict)
        if not args.dry_run:
            path = write_promotion_marker(candidate, verdict)
            print(f"\nPromoted. Marker written to {path}")
        return 0

    val_dir = resolve_val_dir(args, spec, candidate)
    if val_dir is None or not Path(val_dir).is_dir():
        print(f"\nCould not locate a validation split to compare on (looked for the "
              f"candidate's own dataset version, then the latest under "
              f"{spec['training_dir']}). Pass --val-dir explicitly.")
        return 1

    print(f"Comparing BOTH models on: {val_dir}")
    print("(re-evaluating the previous version here rather than reading its "
          "metrics.json — see this script's docstring for why that would be "
          "measuring two models on two different splits)")

    candidate_weights = candidate / "weights.pt"
    previous_weights = Path(previous) / "weights.pt"
    for label, path in (("candidate", candidate_weights), ("previous", previous_weights)):
        if not path.exists():
            print(f"\n{label} has no weights.pt at {path} — cannot evaluate.")
            return 1

    print("\nEvaluating previous version...")
    previous_metrics = evaluate(
        previous_weights, val_dir, spec["classes"], threshold, spec["binary"],
    )
    print("Evaluating candidate...")
    candidate_metrics = evaluate(
        candidate_weights, val_dir, spec["classes"], threshold, spec["binary"],
    )
    if previous_metrics is None or candidate_metrics is None:
        print(f"\n{val_dir} contains no images for classes "
              f"{', '.join(spec['classes'])} — nothing to compare.")
        return 1

    verdict = compare_versions(
        previous_metrics, candidate_metrics,
        precision_tolerance=args.precision_tolerance,
    )
    verdict["val_dir"] = str(val_dir)
    verdict["candidate"] = str(candidate)
    verdict["previous"] = str(previous)
    _report(verdict)

    if verdict["promote"]:
        if args.dry_run:
            print("\n--dry-run: would promote, but no marker written.")
        else:
            path = write_promotion_marker(candidate, verdict)
            print(f"\nPromoted. Marker written to {path}")
            print("Inference will now load this version "
                  "(vision/promotion.py's production_version_dir).")
        return 0

    print(f"\nNOT promoted. {previous.name} stays in production; treat "
          f"{candidate.name} as still-in-progress (§6.2).")
    return 2


def _report(verdict):
    if verdict.get("reason"):
        print(f"\n{verdict['reason']}")
    per_class = verdict.get("per_class") or {}
    if per_class:
        print("\n  class                    recall            precision         n")
        for label, m in per_class.items():
            recall_mark = " " if m["recall_ok"] else "!"
            precision_mark = " " if m["precision_ok"] else "!"
            print(
                f"  {label:<22} "
                f"{m['previous_recall']:.3f}->{m['candidate_recall']:.3f}"
                f"({m['recall_delta']:+.3f}){recall_mark} "
                f"{m['previous_precision']:.3f}->{m['candidate_precision']:.3f}"
                f"({m['precision_delta']:+.3f}){precision_mark} "
                f"{m['support']:>4}"
            )
    for blocker in verdict.get("blockers") or []:
        print(f"  BLOCKED: {blocker}")


if __name__ == "__main__":
    sys.exit(main())
