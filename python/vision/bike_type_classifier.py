"""Bike-type classifier inference wrapper — Phase 6, inference
integration (docs/SPEC.md §2.5.6).

`train_bike_type.py` (§2.5.5) already writes a versioned, never-
overwritten `data/models/bike_type_classifier_v{N}/weights.pt`. This
module is the missing other half: load whichever version is most
recent (via `vision.promotion.production_version_dir`, which wraps the same
`vision.dataset` version-lookup `train_bike_type.py` itself uses to find its
own training-data split's counterpart, and additionally honors §6.2's
promotion gate) and run it on a single already-
cropped bike image, so `vision/events.py`'s `EventLogger` can populate
the existing-but-currently-always-blank `bike_type`/`bike_type_source`
columns in `events.csv` at the moment each crossing's row is finalized.

Two things this is deliberately careful about:

- **Never raises.** A bike-type guess is a nice-to-have prefill a human
  reviewer confirms or corrects anyway (§2.7.3) — it must never be able
  to take down an otherwise-successful multi-hour batch run just
  because a model failed to load or a single prediction call raised.
  Every failure mode here (no trained version exists yet, weights file
  missing, ultralytics import/load error, a bad prediction) degrades to
  the exact same blank `("", "")` the pipeline already writes today
  when no classifier is wired in at all.
- **Lazy model load.** Constructing a `BikeTypeClassifier` (and calling
  `load_latest`, which only touches the filesystem to find the right
  `v{N}/weights.pt` path) does NOT import `ultralytics` or load any
  model weights — that only happens on the first real `predict()` call.
  So every test/tool that merely imports `vision.events` (which now
  imports this module) doesn't pay any model-loading cost it doesn't
  need, exactly the same "no ultralytics import needed to test the
  surrounding logic" property `vision/bike_type_training.py` already
  established for training.
"""

import logging

from . import config
from .promotion import production_version_dir

logger = logging.getLogger(__name__)


class BikeTypeClassifier:
    """Wraps one trained bike-type classifier version for inference.
    Construct once per pipeline run (see run_vision.py) and hand the
    same instance to EventLogger — loading/holding the model is the
    expensive part, so it must not be reloaded per-prediction."""

    def __init__(self, weights_path, version_name):
        self.weights_path = weights_path
        # e.g. "bike_type_classifier_v1" — written straight into
        # events.csv's bike_type_source column as
        # f"model:{version_name}" (§2.5.6/§3) so every prediction can
        # always be traced back to exactly which trained version
        # produced it, same "what produced this claim" requirement
        # claimed_by_line already satisfies for `direction` (§6.1).
        self.version_name = version_name
        self._model = None
        self._load_failed = False

    @classmethod
    def load_latest(cls, models_dir=None, prefix=None):
        """Find the version that should serve inference under
        `{models_dir}` (defaults: `config.BIKE_TYPE_MODELS_DIR` /
        `config.BIKE_TYPE_MODEL_PREFIX` — the exact same versioned
        directory `train_bike_type.py` itself writes) and return a
        `BikeTypeClassifier` pointed at it.

        As of 2026-07-29 that means the latest **promoted** version
        (§6.2's gate, `vision.promotion.production_version_dir`), not
        simply the highest `v{N}`: a retrain that regressed a class's
        recall is not served just for being newer. A models dir where
        nothing has been through the gate yet falls back to highest-N, so
        this changed nothing about the currently-deployed
        `bike_type_classifier_v2` on the day it landed.

        Returns `None` (not a raised error) if no trained version
        exists yet at all, or if that version's directory is somehow
        missing its `weights.pt` — both are normal, expected states
        (e.g. before the very first `train_bike_type.py` run) that
        callers should treat as "no classifier available to wire in
        yet," exactly like today's always-blank bike_type before any
        model existed."""
        models_dir = config.BIKE_TYPE_MODELS_DIR if models_dir is None else models_dir
        prefix = config.BIKE_TYPE_MODEL_PREFIX if prefix is None else prefix

        version_dir = production_version_dir(models_dir, prefix=prefix)
        if version_dir is None:
            return None

        weights_path = version_dir / "weights.pt"
        if not weights_path.exists():
            return None

        return cls(weights_path=weights_path, version_name=version_dir.name)

    def _ensure_loaded(self):
        if self._model is not None or self._load_failed:
            return
        try:
            from ultralytics import YOLO
            self._model = YOLO(str(self.weights_path))
        except Exception:
            logger.exception(
                "Failed to load bike-type classifier weights from %s — "
                "bike_type will stay blank on this run's predictions.",
                self.weights_path,
            )
            self._load_failed = True

    def predict(self, bike_crop):
        """Classify one already-cropped bike image (a BGR numpy array,
        exactly the same `bike_crop` `EventLogger._finalize_pending_
        crossing` already computes for saving the crop/thumbnail —
        no separate image loading needed) and return `(label, source)`,
        e.g. `("electric_citibike", "model:bike_type_classifier_v1")`.

        Returns `("", "")` — never raises — if the model failed to
        load, or if the prediction call itself raises for any reason.
        See module docstring for why this is deliberate."""
        self._ensure_loaded()
        if self._model is None:
            return "", ""

        try:
            result = self._model.predict(bike_crop, verbose=False)[0]
            label = result.names[int(result.probs.top1)]
            return label, f"model:{self.version_name}"
        except Exception:
            logger.exception("bike-type prediction failed; leaving bike_type blank for this row.")
            return "", ""
