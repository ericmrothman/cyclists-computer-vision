"""Phone-use classifier inference wrapper — Phase 7, inference integration
(docs/SPEC.md §2.4, §2.4.1).

`train_phone_use.py` (§2.4.1) writes a versioned, never-overwritten
`data/models/phone_classifier_v{N}/weights.pt`. This is the other half:
load whichever version should serve and score rider-crop frames with it,
so `vision/phone_judgment.py` can judge each crossing and `EventLogger`
can populate `phone_flag`, `phone_flag_prob`, and `phone_flag_source` in
`events.csv` (§3).

Deliberately the same shape as `vision/bike_type_classifier.py` (§2.5.6) —
`load_latest()` returning `None` when nothing is trained yet, a lazy model
load so importing this module costs no ultralytics import, and prediction
that **never raises**, because a prefilled guess a human confirms anyway
(§2.7.3) must never be able to take down a multi-hour batch run. Read that
module first; this one only documents where it differs.

**Two differences, both consequences of what phone use is.**

1. **It judges MULTIPLE frames, aggregated.** Bike type is judged from a
   single still; one still is ambiguous for phone use (a hand near a face
   might hold a phone, scratch an ear, or shield from sun), so §2.4
   requires several frames aggregated. Which frames — and when — is NOT
   this module's concern: `PhoneCrossingJudge` (vision/phone_judgment.py)
   gathers crops from the live buffer over the crossing window and calls
   `predict_frames` here. (Until 2026-07-31 this module also owned a
   `predict_clip` that decoded the finished evidence clip and
   free-sampled it — removed when judgment moved to the crossing window;
   see phone_judgment.py's docstring for the two defects that fixed.)

2. **Per-frame probabilities are aggregated, and the aggregate is
   precision-oriented.** See `aggregate_probability` — the choice of
   aggregate is doing real work here, not bookkeeping.

One more property worth stating: a `False` result is a genuine prediction,
not a default. That matters because `phone_flag` starts life `False` in
every row anyway (`_finalize_pending_crossing`), so "False" alone can't be
distinguished from "nothing ran". `phone_flag_source` is what separates
them — populated means a model actually judged this crossing, blank means
no classifier was available, and §6.1's traceability requirement is why
that distinction is written down rather than inferred.
"""

import logging

from . import config
from .promotion import production_version_dir

logger = logging.getLogger(__name__)


def aggregate_probability(frame_probs, top_k=None):
    """Collapse per-frame positive-class probabilities into one
    per-crossing probability: the `top_k`-th highest.

    Pure, and the most consequential decision in this module — so it's
    separated out and unit-tested rather than buried in the predict path.

    Neither obvious aggregate works. The MEAN dilutes true positives: phone
    use is momentary, so a real one may be clearly visible in only 2 of 8
    sampled frames, and averaging in six frames of nothing drags a genuine
    detection under any useful threshold. The MAX is the opposite failure —
    one spuriously confident frame (a hand near a face, a dark blob in the
    right place) decides the whole crossing, which is precisely the
    precision loss §2.4 exists to avoid. The K-th highest sits between
    them: two corroborating frames are enough to take a momentary behavior
    seriously, and no single frame can flag a crossing alone.

    Returns `None` for no frames at all — "couldn't judge this", which the
    caller must not confuse with "judged it as not phone use".

    Degrades sensibly when a clip yielded fewer than `top_k` readable
    frames: falls back to the lowest available probability rather than
    `None`, so a 1-frame clip is judged on that frame instead of being
    silently skipped. That's still the conservative direction — with one
    frame there's nothing to corroborate, so it takes exactly that one
    frame's word and no more."""
    top_k = config.PHONE_AGGREGATE_TOP_K if top_k is None else top_k
    if not frame_probs:
        return None
    ranked = sorted(frame_probs, reverse=True)
    index = min(max(1, int(top_k)), len(ranked)) - 1
    return float(ranked[index])


class PhoneClassifier:
    """Wraps one trained phone-use classifier version for inference.
    Construct once per pipeline run (see run_vision.py) and reuse it —
    loading the model is the expensive part and must not happen
    per-crossing."""

    def __init__(self, weights_path, version_name, threshold=None):
        self.weights_path = weights_path
        # e.g. "phone_classifier_v1" — written into events.csv's
        # phone_flag_source as f"model:{version_name}" (§3, §6.1) so any
        # flagged number can be traced back to the exact version that
        # produced it, same requirement claimed_by_line satisfies for
        # `direction` and bike_type_source for bike type.
        self.version_name = version_name
        # Recorded on the instance rather than read from config at predict
        # time so a run's threshold is fixed for that whole run even if
        # config changes underneath a long batch job.
        self.threshold = config.PHONE_DECISION_THRESHOLD if threshold is None else threshold
        self._model = None
        self._load_failed = False

    @classmethod
    def load_latest(cls, models_dir=None, prefix=None, threshold=None):
        """Point a `PhoneClassifier` at the version that should serve
        inference under `{models_dir}` (defaults: `config.PHONE_MODELS_DIR`
        / `config.PHONE_MODEL_PREFIX` — the same directory
        `train_phone_use.py` writes).

        "Latest" means **latest PROMOTED**, not simply highest `v{N}` — see
        `vision.promotion.production_version_dir`, which this delegates the
        choice to. A candidate that failed §6.2's gate is not served, even
        though its directory number is higher. The one exception is a
        models dir where nothing has ever been through the gate, which
        falls back to highest-N so pre-gate models keep working.

        Returns `None`, never raises, if no trained version exists yet or
        that version has no `weights.pt`. Both are normal states — the
        second is exactly where this project sits until enough positive
        crossings are marked to build a v1 dataset — and callers treat
        `None` as "no classifier available", leaving `phone_flag` at the
        100%-manual-review behavior of §2.5.6's pre-classifier
        `bike_type`."""
        models_dir = config.PHONE_MODELS_DIR if models_dir is None else models_dir
        prefix = config.PHONE_MODEL_PREFIX if prefix is None else prefix

        version_dir = production_version_dir(models_dir, prefix=prefix)
        if version_dir is None:
            return None

        weights_path = version_dir / "weights.pt"
        if not weights_path.exists():
            return None

        return cls(
            weights_path=weights_path, version_name=version_dir.name, threshold=threshold,
        )

    def _ensure_loaded(self):
        if self._model is not None or self._load_failed:
            return
        try:
            from ultralytics import YOLO
            self._model = YOLO(str(self.weights_path))
        except Exception:
            logger.exception(
                "Failed to load phone-use classifier weights from %s — phone_flag "
                "will stay at its default on this run's predictions.",
                self.weights_path,
            )
            self._load_failed = True

    def predict_frames(self, frames):
        """Positive-class probability for each frame in `frames` (BGR numpy
        arrays). Frames that fail to predict are skipped rather than
        scored, so one bad frame costs one frame's worth of evidence
        instead of the whole crossing. Returns `[]` if the model isn't
        loadable at all."""
        self._ensure_loaded()
        if self._model is None:
            return []

        probs = []
        for frame in frames:
            try:
                result = self._model.predict(frame, verbose=False)[0]
                prob_by_label = {
                    result.names[i]: float(p)
                    for i, p in enumerate(result.probs.data.tolist())
                }
                probs.append(prob_by_label.get(config.PHONE_CLASS_POSITIVE, 0.0))
            except Exception:
                logger.exception("phone-use prediction failed on one frame; skipping it.")
        return probs

