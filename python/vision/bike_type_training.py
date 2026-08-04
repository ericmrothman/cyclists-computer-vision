"""Bike-type classifier training — Phase 6, second slice (docs/SPEC.md
§2.5.5). Follows the same split established by `vision/dataset.py` +
`training/build_bike_type_dataset.py`: the pure, fully-unit-testable
decision logic lives here; the thin CLI wrapper
(`python/training/train_bike_type.py`) does the actual model
training/inference calls and file I/O.

**This module is now entirely re-exports**, and that's the interesting
thing about it. It originally defined five functions:

1. `build_train_kwargs` — dataset dir + settings -> the exact `dict`
   `YOLO(...).train(**kwargs)` gets called with.
2. `iter_val_images` / `class_from_val_path` — walk a `{dataset_dir}/val/
   {class}/*.jpg` layout (what `materialize_dataset`, §2.5.4, produces)
   into `(path, true_label)` pairs.
3. `collect_predictions` — turn those samples plus an injected
   `predict_one_fn` (real code calls the trained model; tests pass a
   fake) into `(y_true, y_pred)`.
4. `compute_classification_metrics` / `write_metrics_json` — per-class
   precision/recall/F1 + a confusion matrix, as plain JSON-serializable
   dicts rather than any ultralytics-specific result object, so nothing
   downstream needs to know ultralytics' internal APIs to read a
   training run's metrics.json. This is where §6.2's promotion rule
   ("did any class's precision/recall regress against the previous
   version") reads its numbers from.

Not one of those is actually specific to bike types — they all take a
`classes` list and read a directory layout both dataset builders write.
So when Phase 7's phone-use classifier (§2.4.1) needed the identical
report shape and the identical val-set walk over a binary True/False
label, the choice was between re-implementing them a second time or
importing them from a module named "bike_type_training". Both are wrong,
so they were extracted instead:

- `compute_classification_metrics`/`write_metrics_json` ->
  `vision/classification_metrics.py` (extracted 2026-07-28)
- `build_train_kwargs`/`class_from_val_path`/`iter_val_images`/
  `collect_predictions` -> `vision/classification_training.py`
  (extracted 2026-07-29)

They are **re-exported here rather than just moved** so this module's
public API — and every existing `from vision.bike_type_training import
compute_classification_metrics, ...`, including `training/
train_bike_type.py` and `tests/test_bike_type_training.py` — is
unaffected. New code should prefer importing from the two shared modules
directly; this file is the compatibility surface, and the right place for
any genuinely bike-type-specific training logic that shows up later.

Nothing in this module imports `ultralytics` — that import (and the
actual `model.train()`/`model.predict()` calls) lives entirely in
`training/train_bike_type.py`, so every function here can be tested with
zero GPU/model-download cost.
"""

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
