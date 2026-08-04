"""Shared image-classification training scaffolding — extracted out of
`vision/bike_type_training.py` (Phase 6, docs/SPEC.md §2.5.5) so
`vision/phone_use_training.py` (Phase 7, §2.4.1) can reuse it without
duplicating it, or importing a module named "bike_type_training" just to
get generic functions out of it.

Exactly the same extraction, for the same reason, as
`vision/classification_metrics.py` — that module took the metrics half,
this one takes the train-kwargs/val-walking half. Both are re-exported
from `vision/bike_type_training.py`, so every existing
`from vision.bike_type_training import ...` keeps working unchanged.

Everything here is deliberately classifier-agnostic: the functions take a
`classes` list rather than knowing about bike types or phone use, and the
`{split}/{class}/*.jpg` directory layout they read is the layout BOTH
dataset builders write (`vision/dataset.py`'s `materialize_dataset`,
§2.5.4, and `vision/phone_dataset.py`'s, §2.4.1). Anything that needs to
know which classifier it is belongs in that classifier's own module.

Nothing here imports `ultralytics` — that import (and the actual
`model.train()`/`model.predict()` calls) lives in the two `training/*.py`
CLI scripts, so every function here is testable with zero GPU/model cost.
"""

from pathlib import Path


def build_train_kwargs(dataset_dir, epochs, imgsz, seed, project_dir, run_name):
    """Build the kwargs dict for `YOLO(base_weights).train(**kwargs)`.

    `project_dir`/`run_name` are passed straight through to ultralytics'
    own `project=`/`name=` — this is what makes ultralytics write
    `{project_dir}/{run_name}/weights/{best,last}.pt` directly into our
    own versioned model directory (§2.5.5's target layout) instead of
    its default `runs/classify/train/` location. `exist_ok=True` because
    the CALLER (the training script) is responsible for having already
    picked a not-yet-existing `run_name` via
    `vision.dataset.next_version_dir` — ultralytics itself would
    otherwise auto-suffix a second `train2`-style directory rather than
    erroring, which would silently break the "one version dir per
    trained model" invariant this whole versioning scheme depends on.
    """
    return {
        "data": str(dataset_dir),
        "epochs": epochs,
        "imgsz": imgsz,
        "seed": seed,
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": True,
    }


def class_from_val_path(path):
    """`.../val/electric_citibike/e123.jpg` -> `"electric_citibike"` —
    the label a validation image belongs to is simply its parent
    directory name, per `materialize_dataset`'s (§2.5.4) own layout."""
    return Path(path).parent.name


def iter_val_images(val_dir, classes):
    """Walk `val_dir/{class}/*` for every `class` in `classes` (in that
    order, so output is deterministic regardless of filesystem iteration
    order) and yield `(path_str, true_label)` pairs. Silently skips a
    class subdirectory that doesn't exist — callers already know which
    classes a given dataset version actually has via that version's own
    `plan["splits"]` keys; this is just the read-back-off-disk
    counterpart once training needs to re-walk the same layout
    `materialize_dataset` wrote.
    """
    val_dir = Path(val_dir)
    samples = []
    for label in classes:
        class_dir = val_dir / label
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.is_file():
                samples.append((str(path), label))
    return samples


def collect_predictions(samples, predict_one_fn):
    """Run `predict_one_fn(path) -> predicted_label` over every
    `(path, true_label)` in `samples`, returning `(y_true, y_pred)` lists
    in the same order. `predict_one_fn` is injected so this function
    (and therefore the whole evaluation pipeline downstream of it) is
    testable with a fake predictor — no real model needed."""
    y_true = []
    y_pred = []
    for path, true_label in samples:
        y_true.append(true_label)
        y_pred.append(predict_one_fn(path))
    return y_true, y_pred
