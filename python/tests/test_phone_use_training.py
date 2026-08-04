"""Tests for vision/phone_use_training.py — Phase 7 phone-use classifier
training (docs/SPEC.md §2.4.1).

Covers the two things this module adds over the shared scaffolding it
re-exports: the oversampling plan/staging that rebalances a rare positive
class, and the thresholded binary evaluation. No ultralytics import, no
real model, no GPU, and no real images — the staged files here are
zero-byte stand-ins, since nothing under test looks at pixels.

The generic re-exported half (`build_train_kwargs`, `iter_val_images`,
`collect_predictions`, metrics) is already covered by
`tests/test_bike_type_training.py`; only the re-export wiring itself is
checked here, so a future move of those functions can't silently break
this module's public surface.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision import config
from vision.phone_use_training import (
    build_metrics,
    build_train_kwargs,
    count_class_images,
    label_from_probability,
    plan_oversampling,
    positive_probability,
    stage_training_dir,
    threshold_sweep,
)

POS = config.PHONE_CLASS_POSITIVE
NEG = config.PHONE_CLASS_NEGATIVE


def _dataset(tmp_path, train=None, val=None):
    """Build a `{train,val}/{label}/*.jpg` tree of empty files and return
    its root. Counts, not content — nothing under test reads pixels."""
    root = tmp_path / "v1"
    for split_name, counts in (("train", train or {}), ("val", val or {})):
        for label, n in counts.items():
            class_dir = root / split_name / label
            class_dir.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                (class_dir / f"event{i}_f0.jpg").touch()
    return root


# --- count_class_images -------------------------------------------------

def test_count_class_images_counts_per_label(tmp_path):
    root = _dataset(tmp_path, train={POS: 3, NEG: 7})
    assert count_class_images(root / "train") == {NEG: 7, POS: 3}


def test_count_class_images_reports_zero_for_missing_class_dir(tmp_path):
    root = _dataset(tmp_path, train={NEG: 4})
    # Absent, not missing from the dict — callers compare labels directly.
    assert count_class_images(root / "train") == {NEG: 4, POS: 0}


# --- plan_oversampling --------------------------------------------------

def test_plan_oversampling_balances_minority_class():
    plan = plan_oversampling({NEG: 300, POS: 100}, target_ratio=1.0, max_factor=8)
    assert plan["repeats"] == {NEG: 1, POS: 3}
    assert plan["staged_counts"] == {NEG: 300, POS: 300}
    assert plan["achieved_ratio"] == 1.0
    assert plan["capped"] == []


def test_plan_oversampling_respects_a_looser_target_ratio():
    # 2:1 allowed, so 300 negatives only need 150 positives -> 2x, not 3x.
    plan = plan_oversampling({NEG: 300, POS: 100}, target_ratio=2.0, max_factor=8)
    assert plan["repeats"][POS] == 2
    assert plan["achieved_ratio"] == 1.5


def test_plan_oversampling_caps_the_repeat_factor_and_says_so():
    # 300 vs 6 would need 50x to balance; the cap stops it at 8x and the
    # plan reports falling short rather than pretending it balanced.
    plan = plan_oversampling({NEG: 300, POS: 6}, target_ratio=1.0, max_factor=8)
    assert plan["repeats"][POS] == 8
    assert plan["capped"] == [POS]
    assert plan["staged_counts"] == {NEG: 300, POS: 48}
    assert plan["achieved_ratio"] == 300 / 48


def test_plan_oversampling_no_ops_on_an_already_balanced_split():
    plan = plan_oversampling({NEG: 100, POS: 100}, target_ratio=1.0, max_factor=8)
    assert plan["repeats"] == {NEG: 1, POS: 1}
    assert plan["capped"] == []


def test_plan_oversampling_no_ops_when_a_class_is_absent():
    plan = plan_oversampling({NEG: 100, POS: 0}, target_ratio=1.0, max_factor=8)
    assert plan["repeats"] == {NEG: 1, POS: 1}
    assert plan["achieved_ratio"] is None


def test_plan_oversampling_zero_ratio_disables_it():
    plan = plan_oversampling({NEG: 300, POS: 100}, target_ratio=0, max_factor=8)
    assert plan["repeats"] == {NEG: 1, POS: 1}


def test_plan_oversampling_defaults_come_from_config():
    plan = plan_oversampling({NEG: 300, POS: 100})
    assert plan["target_ratio"] == config.PHONE_TRAIN_TARGET_CLASS_RATIO


# --- stage_training_dir -------------------------------------------------

def test_stage_training_dir_repeats_train_frames(tmp_path):
    root = _dataset(tmp_path, train={POS: 2, NEG: 6}, val={POS: 1, NEG: 2})
    stage = tmp_path / "stage"
    result = stage_training_dir(root, stage, {POS: 3, NEG: 1})

    assert result["counts"]["train"] == {POS: 6, NEG: 6}
    assert len(list((stage / "train" / POS).iterdir())) == 6


def test_stage_training_dir_never_oversamples_val(tmp_path):
    """Duplicating val frames would inflate the rare class's apparent
    support and flatter its precision — corrupting the numbers §6.2's
    promotion gate reads. The repeats dict must not reach val."""
    root = _dataset(tmp_path, train={POS: 2, NEG: 6}, val={POS: 1, NEG: 2})
    stage = tmp_path / "stage"
    result = stage_training_dir(root, stage, {POS: 3, NEG: 1})

    assert result["counts"]["val"] == {POS: 1, NEG: 2}


def test_stage_training_dir_links_rather_than_copies(tmp_path):
    root = _dataset(tmp_path, train={POS: 1, NEG: 1}, val={POS: 1, NEG: 1})
    stage = tmp_path / "stage"
    stage_training_dir(root, stage, {POS: 2, NEG: 1})

    staged = sorted((stage / "train" / POS).iterdir())
    assert len(staged) == 2
    # The dataset version stays untouched: staging must never modify v{N}.
    assert len(list((root / "train" / POS).iterdir())) == 1
    assert all(p.is_symlink() for p in staged)
    assert all(p.resolve().parent == (root / "train" / POS).resolve() for p in staged)


def test_stage_training_dir_is_idempotent(tmp_path):
    root = _dataset(tmp_path, train={POS: 2, NEG: 2}, val={POS: 1, NEG: 1})
    stage = tmp_path / "stage"
    first = stage_training_dir(root, stage, {POS: 2, NEG: 1})
    # A re-run after an interrupted training must not raise FileExistsError
    # or double the tree.
    stage_training_dir(root, stage, {POS: 2, NEG: 1})
    assert len(list((stage / "train" / POS).iterdir())) == first["counts"]["train"][POS]


def test_stage_training_dir_reports_a_missing_split(tmp_path):
    root = _dataset(tmp_path, train={POS: 1, NEG: 1})
    result = stage_training_dir(root, tmp_path / "stage", {})
    assert result["missing"] == ["val"]


# --- positive_probability / label_from_probability -----------------------

def test_positive_probability_reads_the_positive_class():
    assert positive_probability({NEG: 0.2, POS: 0.8}) == 0.8


def test_positive_probability_is_zero_when_the_class_is_absent():
    """A model trained on a version that somehow held only negatives has
    no positive class at all — that's "no evidence", not a KeyError
    aborting the whole evaluation."""
    assert positive_probability({NEG: 1.0}) == 0.0


def test_label_from_probability_thresholds_inclusively():
    assert label_from_probability(0.7, threshold=0.7) == POS
    assert label_from_probability(0.699, threshold=0.7) == NEG
    # >= means a threshold of 1.0 can still flag a certain prediction.
    assert label_from_probability(1.0, threshold=1.0) == POS


def test_label_from_probability_default_threshold_is_precision_oriented():
    # Not argmax: 0.5 < config threshold, so a coin-flip probability is NOT
    # a flag (§2.4 favors precision over recall).
    assert config.PHONE_DECISION_THRESHOLD > 0.5
    assert label_from_probability(0.55) == NEG


# --- threshold_sweep / build_metrics ------------------------------------

def test_threshold_sweep_trades_recall_for_precision():
    y_true = [POS, POS, POS, NEG, NEG]
    probs = [0.95, 0.75, 0.45, 0.55, 0.05]

    rows = {r["threshold"]: r for r in threshold_sweep(y_true, probs, thresholds=[0.4, 0.9])}

    # At 0.4: catches all 3 positives but also the 0.55 negative.
    assert rows[0.4]["recall"] == 1.0
    assert rows[0.4]["n_predicted_positive"] == 4
    assert rows[0.4]["precision"] == 0.75
    # At 0.9: only the most confident one — perfect precision, poor recall.
    assert rows[0.9]["precision"] == 1.0
    assert rows[0.9]["recall"] == 1 / 3
    assert rows[0.9]["n_predicted_positive"] == 1


def test_threshold_sweep_defaults_to_the_config_sweep():
    rows = threshold_sweep([POS, NEG], [0.9, 0.1])
    assert [r["threshold"] for r in rows] == list(config.PHONE_THRESHOLD_SWEEP)


def test_build_metrics_records_the_threshold_it_used():
    """§6.2's gate compares two versions' precision/recall, which only
    mean the same thing at the same operating point — so the threshold has
    to be on disk next to the numbers."""
    metrics = build_metrics([POS, NEG], [0.9, 0.1], threshold=0.8)
    assert metrics["threshold"] == 0.8


def test_build_metrics_sweep_row_matches_the_headline_report():
    y_true = [POS, POS, NEG, NEG]
    probs = [0.9, 0.4, 0.6, 0.1]
    metrics = build_metrics(y_true, probs, threshold=0.5, thresholds=[0.5])

    headline = metrics["per_class"][POS]
    sweep_row = metrics["threshold_sweep"][0]
    assert sweep_row["precision"] == headline["precision"]
    assert sweep_row["recall"] == headline["recall"]


def test_build_metrics_merges_extra_provenance():
    metrics = build_metrics(
        [POS, NEG], [0.9, 0.1], threshold=0.5,
        extra={"dataset_dir": "data/training/phone_use/v3", "oversample_repeats": {POS: 3}},
    )
    assert metrics["dataset_dir"] == "data/training/phone_use/v3"
    assert metrics["oversample_repeats"] == {POS: 3}
    # Doesn't clobber the real report.
    assert "per_class" in metrics and "confusion_matrix" in metrics


def test_build_metrics_labels_negative_first():
    """Confusion-matrix row/col order is config-driven so the matrix reads
    in the conventional binary layout (top-left = true negative)."""
    metrics = build_metrics([NEG, POS], [0.1, 0.9], threshold=0.5)
    assert metrics["labels"] == [NEG, POS]
    assert metrics["confusion_matrix"] == [[1, 0], [0, 1]]


# --- re-export surface --------------------------------------------------

def test_generic_scaffolding_is_reachable_from_this_module():
    """This module is what `training/train_phone_use.py` imports from, so
    the shared functions must be reachable through it — a later move of
    them shouldn't quietly break that."""
    kwargs = build_train_kwargs(
        dataset_dir="data/models/phone_classifier_v1/dataset",
        epochs=40, imgsz=224, seed=42,
        project_dir="data/models", run_name="phone_classifier_v1",
    )
    assert kwargs["data"] == "data/models/phone_classifier_v1/dataset"
    assert kwargs["exist_ok"] is True
