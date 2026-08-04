"""Model promotion gate — docs/SPEC.md §6.2.

§6.2: a new classifier version may replace the production version only if,
**on the same held-out validation split used by the previous version**, no
class's recall drops and no class's precision drops by more than a small
tolerance — never on a single aggregate accuracy number, because a rare class
(`scooter`, phone-use positives) is trivially masked by an aggregate the
common classes dominate.

Until this landed, both classifiers served whatever version had the highest
`v{N}`, so a *worse* retrain silently became production. Nothing warned; the
metrics.json files sat there unread.

**The subtlety that shapes this whole module: you cannot implement §6.2 by
diffing two metrics.json files.** That's the obvious reading, and it's wrong.
Each version's metrics.json was computed on ITS OWN dataset version's val
split — and the reason to retrain at all is that new reviewed crossings
arrived, so the candidate's split is a different, larger, differently-drawn
set of frames. Comparing v1-on-v1's-split against v2-on-v2's-split measures
two models on two different exams and calls the difference progress. It would
also be systematically misleading rather than merely noisy: a candidate
trained on more data typically gets an easier, better-covered split, so the
naive diff is biased toward promoting.

"The same held-out validation split" is therefore a real instruction, not a
throwaway phrase. The gate has to re-evaluate the PREVIOUS model on the
CANDIDATE's val split, so both numbers come from the same frames. That
evaluation needs real weights and real images, so it lives in
`training/promote_model.py`; everything here is the pure decision logic over
the two resulting metrics dicts.

**A known limitation of that approach, and why it's the acceptable
direction.** The candidate's val split may contain images the PREVIOUS model
was trained on — the previous version's own train/val boundary was drawn on
an older, smaller dataset, and a grouped split (§2.4.1) only guarantees no
leakage within one dataset version, not across two. So the previous model can
score better here than it truly deserves, which makes the gate CONSERVATIVE:
it's harder to promote, never easier. For a gate whose job is to refuse
regressions that's the correct bias, and it's why the numbers this prints
should be read as "did the candidate clear the incumbent's bar on this exam",
not as an unbiased estimate of either model's quality. The unbiased read is
§5.3's reviewed-slice cross-check, which is drawn from data neither model was
fitted to.

Two further checks fall out of doing this honestly, and both BLOCK rather than
warn:

- **Threshold mismatch** (phone-use). Precision and recall are meaningless
  for a binary classifier without stating the operating point. Two versions
  evaluated at different thresholds are incomparable, and the difference
  would read as a model change when it's a knob change. This is exactly why
  `train_phone_use.py` records `threshold` in metrics.json (§2.4.1).
- **Label-set mismatch.** If the candidate's classes differ from the
  previous version's, per-class comparison is undefined for the symmetric
  difference. A new class isn't a regression, but it isn't something this
  gate can silently rule on either.
"""

import json
from pathlib import Path

from . import config
from .dataset import latest_version_dir, _highest_existing_version, _version_dir_re


def read_metrics(version_dir):
    """Load one version's `metrics.json`, or `None` if it has none (an
    interrupted training run, or a version directory predating metrics)."""
    path = Path(version_dir) / "metrics.json"
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


def compare_versions(previous, candidate, precision_tolerance=None):
    """Apply §6.2's rule to two metrics dicts computed on the SAME val split
    (see module docstring — this function trusts its caller on that and
    cannot verify it).

    Returns a verdict dict: `{promote, blockers, per_class, previous_*,
    candidate_*}`. `blockers` is a list of human-readable strings, empty iff
    `promote` is True — so the reason a candidate was refused is always
    reportable, never just a False.

    Recall is compared with ZERO tolerance while precision gets
    `MODEL_PROMOTION_PRECISION_TOLERANCE`. That asymmetry is deliberate and
    reflects what each failure costs downstream: lost recall means the
    pipeline stops surfacing real events, and an event never surfaced is
    never reviewed, so no human pass can recover it. A precision dip costs
    reviewer time on a false flag, which §2.7.4's review catches by
    construction. The two errors are not symmetric, so the gate isn't
    either."""
    tolerance = (
        config.MODEL_PROMOTION_PRECISION_TOLERANCE
        if precision_tolerance is None else precision_tolerance
    )

    blockers = []

    if previous is None:
        # Nothing to regress against — the first trained version is promoted
        # by definition. Recorded explicitly rather than treated as a pass,
        # so a promotion.json always says WHY it was promoted.
        return {
            "promote": True,
            "blockers": [],
            "reason": "first trained version — no previous version to compare against",
            "per_class": {},
            "precision_tolerance": tolerance,
        }
    if candidate is None:
        return {
            "promote": False,
            "blockers": ["candidate has no metrics.json — training did not complete"],
            "per_class": {},
            "precision_tolerance": tolerance,
        }

    prev_threshold = previous.get("threshold")
    cand_threshold = candidate.get("threshold")
    if prev_threshold != cand_threshold:
        blockers.append(
            f"threshold mismatch: previous was evaluated at {prev_threshold}, "
            f"candidate at {cand_threshold}. Precision/recall are not comparable "
            f"across operating points — re-evaluate both at one threshold."
        )

    prev_labels = list(previous.get("labels") or [])
    cand_labels = list(candidate.get("labels") or [])
    if set(prev_labels) != set(cand_labels):
        only_prev = sorted(set(prev_labels) - set(cand_labels))
        only_cand = sorted(set(cand_labels) - set(prev_labels))
        blockers.append(
            f"label sets differ (previous only: {only_prev}, candidate only: "
            f"{only_cand}) — per-class comparison is undefined, so this gate "
            f"can't rule on it."
        )

    per_class = {}
    shared = [label for label in cand_labels if label in prev_labels]
    for label in shared:
        prev_m = (previous.get("per_class") or {}).get(label, {})
        cand_m = (candidate.get("per_class") or {}).get(label, {})
        prev_recall = float(prev_m.get("recall", 0.0))
        cand_recall = float(cand_m.get("recall", 0.0))
        prev_precision = float(prev_m.get("precision", 0.0))
        cand_precision = float(cand_m.get("precision", 0.0))

        recall_delta = cand_recall - prev_recall
        precision_delta = cand_precision - prev_precision
        recall_ok = recall_delta >= 0
        precision_ok = precision_delta >= -tolerance

        per_class[label] = {
            "previous_recall": prev_recall,
            "candidate_recall": cand_recall,
            "recall_delta": recall_delta,
            "previous_precision": prev_precision,
            "candidate_precision": cand_precision,
            "precision_delta": precision_delta,
            "recall_ok": recall_ok,
            "precision_ok": precision_ok,
            "support": int(cand_m.get("support", 0)),
        }

        if not recall_ok:
            blockers.append(
                f"{label}: recall {prev_recall:.3f} -> {cand_recall:.3f} "
                f"({recall_delta:+.3f}) — any recall drop blocks"
            )
        if not precision_ok:
            blockers.append(
                f"{label}: precision {prev_precision:.3f} -> {cand_precision:.3f} "
                f"({precision_delta:+.3f}) — exceeds the {tolerance} tolerance"
            )

    return {
        "promote": not blockers,
        "blockers": blockers,
        "per_class": per_class,
        "precision_tolerance": tolerance,
        "previous_accuracy": previous.get("accuracy"),
        "candidate_accuracy": candidate.get("accuracy"),
        "threshold": cand_threshold,
    }


def write_promotion_marker(version_dir, verdict):
    """Record that this version passed the gate, inside its own directory
    (`config.PROMOTION_MARKER_FILENAME`). The file's CONTENT is the verdict
    that promoted it, so "why is this the production model" is answerable
    from disk months later without re-deriving anything."""
    path = Path(version_dir) / config.PROMOTION_MARKER_FILENAME
    with open(path, "w") as f:
        json.dump(verdict, f, indent=2)
    return path


def read_promotion_marker(version_dir):
    path = Path(version_dir) / config.PROMOTION_MARKER_FILENAME
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


def is_promoted(version_dir):
    return (Path(version_dir) / config.PROMOTION_MARKER_FILENAME).exists()


def production_version_dir(models_dir, prefix=""):
    """Which version inference should actually load: the highest-numbered
    PROMOTED version, else `None`.

    **The fallback rule is the load-bearing part.** If no version under
    `models_dir` carries a promotion marker at all, this returns the plain
    highest version (`latest_version_dir`) — the pre-gate behavior. That
    keeps every already-trained model working the moment this lands, rather
    than a gate arriving and instantly un-deploying a classifier that has
    been prefilling correctly for weeks (the real `bike_type_classifier_v2`
    is in exactly that position).

    But as soon as ANY version is marked, unmarked ones stop being eligible.
    So the first time `promote_model.py` runs, the directory switches from
    "newest wins" to "newest promoted wins", and a candidate that fails the
    gate is genuinely not served — which is the entire point. There is no
    per-model config flag to forget to flip; running the gate once is what
    opts a model in."""
    models_dir = Path(models_dir)
    promoted = [
        d for d in _version_dirs(models_dir, prefix) if is_promoted(d)
    ]
    if promoted:
        return max(promoted, key=lambda d: _version_number(d, prefix))
    return latest_version_dir(models_dir, prefix=prefix)


def _version_dirs(models_dir, prefix):
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return []
    pattern = _version_dir_re(prefix)
    return [d for d in models_dir.iterdir() if d.is_dir() and pattern.match(d.name)]


def _version_number(version_dir, prefix):
    match = _version_dir_re(prefix).match(Path(version_dir).name)
    return int(match.group(1)) if match else 0


def previous_promoted_version_dir(models_dir, prefix="", exclude=None):
    """The version a candidate should be compared against: the
    highest-numbered promoted version other than `exclude`, falling back to
    the highest-numbered version below the candidate when nothing is
    promoted yet.

    Comparing against the promoted version rather than simply "N-1" is what
    makes the gate hold over time: if v3 is refused, v4's bar is still v2 —
    the model actually in production — not the v3 that failed. Otherwise a
    slow slide passes one step at a time."""
    candidate_n = _version_number(exclude, prefix) if exclude is not None else None
    dirs = _version_dirs(models_dir, prefix)
    if exclude is not None:
        dirs = [d for d in dirs if Path(d) != Path(exclude)]

    promoted = [d for d in dirs if is_promoted(d)]
    if promoted:
        return max(promoted, key=lambda d: _version_number(d, prefix))

    below = [
        d for d in dirs
        if candidate_n is None or _version_number(d, prefix) < candidate_n
    ]
    if not below:
        return None
    return max(below, key=lambda d: _version_number(d, prefix))


def highest_version_number(models_dir, prefix=""):
    """Thin re-export of dataset.py's private helper, so callers don't have
    to reach into it."""
    return _highest_existing_version(Path(models_dir), prefix)
