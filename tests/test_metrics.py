from __future__ import annotations

import numpy as np
import pytest

from wildfire_scar_mapping.metrics import (
    binary_metrics,
    confusion_counts,
    mean_scene_metric,
    metrics_from_counts,
    per_scene_metrics,
)


def test_confusion_counts_ignore_invalid_pixels() -> None:
    truth = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    prediction = np.array([1, 0, 1, 0, 0, 1], dtype=bool)
    valid = np.array([True, True, True, True, False, False])
    counts = confusion_counts(truth, prediction, valid)
    assert counts == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}


def test_binary_metrics_exact_values() -> None:
    truth = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    prediction = np.array([1, 1, 0, 1, 0, 0], dtype=bool)
    metrics = binary_metrics(truth, prediction)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tn"] == 2
    assert metrics["micro_iou"] == pytest.approx(2 / 4)
    assert metrics["micro_dice"] == pytest.approx(4 / 6)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["pixel_accuracy"] == pytest.approx(4 / 6)


def test_metrics_from_counts_handles_zero_denominators() -> None:
    metrics = metrics_from_counts({"tp": 0, "fp": 0, "fn": 0, "tn": 10})
    assert metrics["micro_iou"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["pixel_accuracy"] == 1.0


def test_per_scene_metrics_are_independent() -> None:
    truth = np.zeros((2, 4, 4), dtype=bool)
    prediction = np.zeros((2, 4, 4), dtype=bool)
    truth[0, :2, :2] = True
    prediction[0, :2, :2] = True
    truth[1, 0, :2] = True
    prediction[1, 0, :1] = True
    rows = per_scene_metrics(truth, prediction)
    assert rows[0]["micro_iou"] == pytest.approx(1.0)
    assert rows[1]["micro_iou"] == pytest.approx(0.5)
    assert mean_scene_metric(rows, "micro_iou") == pytest.approx(0.75)


def test_shape_validation_raises() -> None:
    with pytest.raises(ValueError, match="shapes differ"):
        confusion_counts(np.zeros((2, 2)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="matching"):
        per_scene_metrics(np.zeros((2, 2)), np.zeros((2, 2)))
