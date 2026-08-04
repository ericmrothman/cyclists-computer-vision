"""Bike-type training dataset builder — Phase 6 (docs/SPEC.md §2.5.4).

**There is no `labels.csv` to read from.** An earlier draft of §2.5
(§2.5.2's schema, §2.5.4's original wording) planned a separate labeling
tool writing a separate `labels.csv`. That was superseded by the
2026-07-25 review redesign (§2.5.3/§2.7): every tripline-claimed crossing
already gets a human review pass in `tools/review_tool/app.py`, and that
review IS the bike-type label — it lives in `events.csv`'s own
`bike_type` column, stamped `review_status="reviewed"` once a human has
confirmed or corrected it. This module reads exactly that: reviewed rows
of the pipeline's own `events.csv`, nothing else.

Three pure, independently-testable steps, run in order by
`build_dataset_plan` below (the one thing callers actually need):

1. `read_reviewed_bike_type_rows` — filter `events.csv` down to rows that
   are actually usable as a labeled example: `review_status=="reviewed"`,
   `bike_type` is one of the 5 real trainable classes (not blank, and not
   `"unsure"` — a legitimate reviewer answer meaning "no reliable ground
   truth here," not a sixth class to predict), and the crop file it
   points at still exists on disk.
2. Group those rows by class and apply the minimum-images-per-class
   guardrail (`config.BIKE_TYPE_MIN_IMAGES_PER_CLASS`, §7's open
   question) — a class below the floor is reported, not silently
   dropped, so it's obvious from the CLI output which categories still
   need more reviewed examples.
3. Stratified train/val split *within* each usable class
   (`config.BIKE_TYPE_VAL_RATIO`), so a common class like
   `regular_citibike` can't dominate the split ratios in a way that
   starves a rare class like `scooter` in validation.

`materialize_dataset` is the one function that actually touches the
filesystem (copies crop files into
`data/training/bike_type/v{N}/{train,val}/{class}/*.jpg`, §2.5.4's target
layout) — kept separate from the pure planning logic above so the whole
decision process (what would get built, and why something was excluded)
is testable without ever needing real image files on disk.
"""

import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from . import config


def read_reviewed_bike_type_rows(events_csv_path):
    """Read `events_csv_path` and return `(rows, skipped)`:

    - `rows`: a list of `{"event_id", "video_source", "crop_path",
      "label"}` dicts, one per row that's actually usable as a labeled
      bike-type training example.
    - `skipped`: a dict of counts explaining every row that was NOT
      included — `{"unreviewed", "blank_or_unsure", "missing_crop"}` —
      purely so the CLI can report a full, honest accounting of where
      every row in the file went, not just a silent filter.

    Returns `([], {...all zero...})` if `events_csv_path` doesn't exist
    yet (e.g. no run has ever produced one) rather than raising — this is
    a normal, expected state before the very first batch run.
    """
    events_csv_path = Path(events_csv_path)
    skipped = {"unreviewed": 0, "blank_or_unsure": 0, "missing_crop": 0}
    rows = []

    if not events_csv_path.exists():
        return rows, skipped

    with open(events_csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("review_status") != "reviewed":
                skipped["unreviewed"] += 1
                continue

            label = (row.get("bike_type") or "").strip()
            if label not in config.BIKE_TYPE_TRAINABLE_CLASSES:
                # Covers both a genuinely blank bike_type (reviewer never
                # got to it — shouldn't happen once review_status is
                # "reviewed", but defend against it anyway) and the
                # legitimate "unsure" answer.
                skipped["blank_or_unsure"] += 1
                continue

            crop_path = row.get("crop_path") or ""
            if not crop_path or not Path(crop_path).exists():
                skipped["missing_crop"] += 1
                continue

            rows.append({
                "event_id": row.get("event_id", ""),
                "video_source": row.get("video_source", ""),
                "crop_path": crop_path,
                "label": label,
            })

    return rows, skipped


def build_dataset_plan(events_csv_path, min_per_class=None, val_ratio=None, seed=None):
    """The one entrypoint callers actually need: reads reviewed rows
    (`read_reviewed_bike_type_rows`), applies the min-images-per-class
    guardrail, and produces a stratified per-class train/val split —
    entirely in memory, no filesystem writes (see `materialize_dataset`
    for that). Returns a dict:

    - `splits`: `{label: {"train": [row, ...], "val": [row, ...]}}` —
      only for classes that cleared `min_per_class`.
    - `insufficient_classes`: `{label: count}` — classes with SOME
      reviewed examples, but fewer than `min_per_class`.
    - `no_data_classes`: labels from `config.BIKE_TYPE_TRAINABLE_CLASSES`
      with zero reviewed examples at all yet.
    - `skipped_rows`: passed through from `read_reviewed_bike_type_rows`.
    - `min_per_class`: the floor actually used (echoed back so callers
      that didn't pass one explicitly can still report it).

    Deterministic given the same `seed` and the same `events_csv_path`
    snapshot — re-running against an unchanged events.csv always
    produces the exact same split, which matters for reproducibility
    once a training run cites "dataset version v{N}."
    """
    min_per_class = config.BIKE_TYPE_MIN_IMAGES_PER_CLASS if min_per_class is None else min_per_class
    val_ratio = config.BIKE_TYPE_VAL_RATIO if val_ratio is None else val_ratio
    seed = config.BIKE_TYPE_SPLIT_SEED if seed is None else seed

    rows, skipped_rows = read_reviewed_bike_type_rows(events_csv_path)

    by_class = defaultdict(list)
    for row in rows:
        by_class[row["label"]].append(row)

    usable = {}
    insufficient_classes = {}
    no_data_classes = []
    # Iterate in the taxonomy's own declared order (config.py), not
    # dict-insertion order, so output/reporting is always in a stable,
    # predictable order regardless of which classes happen to appear
    # first in events.csv.
    for label in config.BIKE_TYPE_TRAINABLE_CLASSES:
        count = len(by_class.get(label, []))
        if count == 0:
            no_data_classes.append(label)
        elif count < min_per_class:
            insufficient_classes[label] = count
        else:
            usable[label] = by_class[label]

    # One shared Random instance, advanced once per class in taxonomy
    # order — deterministic for a given seed regardless of how many
    # classes end up usable.
    rng = random.Random(seed)
    splits = {}
    for label, class_rows in usable.items():
        shuffled = list(class_rows)
        rng.shuffle(shuffled)
        n_val = max(1, round(len(shuffled) * val_ratio))
        splits[label] = {
            "val": shuffled[:n_val],
            "train": shuffled[n_val:],
        }

    return {
        "splits": splits,
        "insufficient_classes": insufficient_classes,
        "no_data_classes": no_data_classes,
        "skipped_rows": skipped_rows,
        "min_per_class": min_per_class,
    }


def materialize_dataset(plan, out_dir):
    """Actually write `plan["splits"]` to disk as
    `out_dir/{train,val}/{label}/*.jpg` (copies, never moves — the
    original crop under `data/output/crops/` is left untouched, since
    it's also the review tool's evidence image). Each copied file is
    named after its `event_id` (globally unique, §3) rather than the
    original crop filename, so two different videos' `bike_22_f31.jpg`
    crops can never collide once copied into the same class folder.

    Returns `{split_name: {label: count}}` for the caller to report.
    """
    out_dir = Path(out_dir)
    counts = defaultdict(dict)

    for label, split in plan["splits"].items():
        for split_name, class_rows in split.items():
            dest_dir = out_dir / split_name / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            for row in class_rows:
                src = Path(row["crop_path"])
                dest = dest_dir / f"{row['event_id']}{src.suffix}"
                shutil.copy2(src, dest)
            counts[split_name][label] = len(class_rows)

    return dict(counts)


def _version_dir_re(prefix):
    # fullmatch, so e.g. prefix="bike_type_classifier_" only matches
    # "bike_type_classifier_v3" exactly — never a substring hit against
    # some unrelated "bike_type_classifier_v3_backup" directory a human
    # dropped in there by hand.
    return re.compile(rf"{re.escape(prefix)}v(\d+)")


def _highest_existing_version(base_dir, prefix):
    base_dir = Path(base_dir)
    if not base_dir.exists():
        return 0
    pattern = _version_dir_re(prefix)
    highest = 0
    for p in base_dir.iterdir():
        if not p.is_dir():
            continue
        m = pattern.fullmatch(p.name)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest


def next_version_dir(base_dir, prefix=""):
    """Pick the next unused `{prefix}v{N}` subdirectory under `base_dir`
    (§2.5.4/§2.5.7's versioning convention) — `{prefix}v1` if `base_dir`
    is empty or doesn't exist yet, otherwise one past whatever the
    highest existing `{prefix}v{N}` is. Never reuses or overwrites an
    existing version; creates `base_dir` itself (but NOT the returned
    `{prefix}v{N}` subdirectory — that's left for the actual write step,
    e.g. `materialize_dataset`, to create) if it doesn't exist yet.

    `prefix` defaults to `""` (the dataset builder's own bare `v{N}`
    convention, e.g. `data/training/bike_type/v3/`). The training script
    (§2.5.5) reuses this same function with
    `prefix="bike_type_classifier_"` to get `data/models/
    bike_type_classifier_v{N}/`, per §2.5.5/§2.5.7's shared "never
    overwrite a version" rule — one versioning convention, not two
    independently-maintained ones.
    """
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    highest = _highest_existing_version(base_dir, prefix)
    return base_dir / f"{prefix}v{highest + 1}"


def latest_version_dir(base_dir, prefix=""):
    """The counterpart read-side lookup to `next_version_dir`: the
    highest-numbered existing `{prefix}v{N}` directory under `base_dir`,
    or `None` if `base_dir` doesn't exist yet or contains no matching
    directory at all. Used by the training script (§2.5.5) to find "the
    dataset builder's most recent split" without the caller needing to
    hand-track which `v{N}` was produced most recently."""
    highest = _highest_existing_version(base_dir, prefix)
    if highest == 0:
        return None
    return Path(base_dir) / f"{prefix}v{highest}"

