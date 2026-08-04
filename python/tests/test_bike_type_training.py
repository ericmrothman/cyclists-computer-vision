"""Tests for vision/bike_type_training.py — Phase 6 bike-type classifier
training, second slice (docs/SPEC.md §2.5.5).

Covers every pure/injectable piece (train kwargs, val-set walking,
prediction collection, metrics computation, metrics.json writing)
against tmp_path fixtures and fake predictors — no ultralytics import,
no real model, no GPU needed anywhere in this file.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision.bike_type_training import (
    build_train_kwargs,
    class_from_val_path,
    collect_predictions,
    compute_classification_metrics,
    iter_val_images,
    write_metrics_json,
)


# --- build_train_kwargs -------------------------------------------------

def test_build_train_kwargs_passes_through_settings():
    kwargs = build_train_kwargs(
        dataset_dir="data/training/bike_type/v2",
        epochs=30,
        imgsz=224,
        seed=42,
        project_dir="data/models",
        run_name="bike_type_classifier_v3",
    )

    assert kwargs["data"] == "data/training/bike_type/v2"
    assert kwargs["epochs"] == 30
    assert kwargs["imgsz"] == 224
    assert kwargs["seed"] == 42
    assert kwargs["project"] == "data/models"
    assert kwargs["name"] == "bike_type_classifier_v3"
    assert kwargs["exist_ok"] is True


# --- class_from_val_path / iter_val_images -------------------------------

def test_class_from_val_path_uses_parent_dir_name():
    assert class_from_val_path("/a/b/val/electric_citibike/e123.jpg") == "electric_citibike"


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-jpg-bytes")


def test_iter_val_images_walks_class_subdirs_in_given_order(tmp_path):
    val_dir = tmp_path / "val"
    _touch(val_dir / "scooter" / "s1.jpg")
    _touch(val_dir / "scooter" / "s2.jpg")
    _touch(val_dir / "electric_citibike" / "e1.jpg")

    samples = iter_val_images(val_dir, ["electric_citibike", "scooter"])

    labels = [label for _, label in samples]
    assert labels == ["electric_citibike", "scooter", "scooter"]


def test_iter_val_images_skips_missing_class_dir(tmp_path):
    val_dir = tmp_path / "val"
    _touch(val_dir / "electric_citibike" / "e1.jpg")
    # "scooter" subdirectory deliberately never created.

    samples = iter_val_images(val_dir, ["electric_citibike", "scooter"])

    assert len(samples) == 1
    assert samples[0][1] == "electric_citibike"


# --- collect_predictions -------------------------------------------------

def test_collect_predictions_calls_predict_fn_per_sample():
    samples = [("img1.jpg", "scooter"), ("img2.jpg", "electric_citibike")]
    fake_predictions = {"img1.jpg": "scooter", "img2.jpg": "scooter"}  # one wrong

    y_true, y_pred = collect_predictions(samples, lambda p: fake_predictions[p])

    assert y_true == ["scooter", "electric_citibike"]
    assert y_pred == ["scooter", "scooter"]


# --- compute_classification_metrics --------------------------------------

def test_compute_classification_metrics_perfect_predictions():
    labels = ["electric_citibike", "scooter"]
    y_true = ["electric_citibike", "electric_citibike", "scooter"]
    y_pred = ["electric_citibike", "electric_citibike", "scooter"]

    metrics = compute_classification_metrics(y_true, y_pred, labels)

    assert metrics["accuracy"] == 1.0
    assert metrics["per_class"]["electric_citibike"]["precision"] == 1.0
    assert metrics["per_class"]["electric_citibike"]["recall"] == 1.0
    assert metrics["per_class"]["electric_citibike"]["support"] == 2
    assert metrics["per_class"]["scooter"]["support"] == 1
    assert metrics["n_samples"] == 3
    assert metrics["labels"] == labels


def test_compute_classification_metrics_confusion_matrix_shape_and_values():
    labels = ["electric_citibike", "scooter"]
    # One scooter misclassified as electric_citibike.
    y_true = ["electric_citibike", "scooter"]
    y_pred = ["electric_citibike", "electric_citibike"]

    metrics = compute_classification_metrics(y_true, y_pred, labels)

    # Rows = true label, cols = predicted label, in `labels` order.
    assert metrics["confusion_matrix"] == [[1, 0], [1, 0]]
    assert metrics["per_class"]["scooter"]["recall"] == 0.0
    assert metrics["per_class"]["electric_citibike"]["precision"] == 0.5


def test_compute_classification_metrics_zero_support_class_is_well_defined():
    labels = ["electric_citibike", "scooter"]
    y_true = ["electric_citibike"]
    y_pred = ["electric_citibike"]

    metrics = compute_classification_metrics(y_true, y_pred, labels)

    assert metrics["per_class"]["scooter"]["support"] == 0
    assert metrics["per_class"]["scooter"]["precision"] == 0.0
    assert metrics["per_class"]["scooter"]["recall"] == 0.0


def test_compute_classification_metrics_empty_input_does_not_crash():
    metrics = compute_classification_metrics([], [], ["electric_citibike", "scooter"])

    assert metrics["accuracy"] == 0.0
    assert metrics["n_samples"] == 0


# --- write_metrics_json ---------------------------------------------------

def test_write_metrics_json_round_trips(tmp_path):
    metrics = compute_classification_metrics(
        ["scooter"], ["scooter"], ["scooter", "electric_citibike"],
    )
    out_path = tmp_path / "models" / "bike_type_classifier_v1" / "metrics.json"

    write_metrics_json(metrics, out_path)

    assert out_path.exists()
    loaded = json.loads(out_path.read_text())
    assert loaded == metrics
