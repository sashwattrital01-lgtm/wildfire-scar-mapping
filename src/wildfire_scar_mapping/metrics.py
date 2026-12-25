"""Pixel-level segmentation metrics with explicit missing-data handling."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def _as_bool(values: np.ndarray) -> np.ndarray:
    return np.asarray(values).astype(bool)


def confusion_counts(
    truth: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray | None = None,
) -> dict[str, int]:
    """Count TP, FP, FN and TN on valid pixels."""

    y = _as_bool(truth)
    p = _as_bool(prediction)
    if y.shape != p.shape:
        raise ValueError(f"truth and prediction shapes differ: {y.shape} vs {p.shape}")
    if valid is None:
        mask = np.ones(y.shape, dtype=bool)
    else:
        mask = _as_bool(valid)
        if mask.shape != y.shape:
            raise ValueError(f"valid mask shape differs: {mask.shape} vs {y.shape}")
    yy = y & mask
    pp = p & mask
    tp = int(np.sum(yy & pp))
    fp = int(np.sum(~yy & pp & mask))
    fn = int(np.sum(yy & ~pp))
    tn = int(np.sum(~yy & ~pp & mask))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def metrics_from_counts(counts: dict[str, int]) -> dict[str, float | int]:
    """Derive segmentation metrics from a confusion-count dictionary."""

    tp = int(counts["tp"])
    fp = int(counts["fp"])
    fn = int(counts["fn"])
    tn = int(counts["tn"])
    total = tp + fp + fn + tn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "valid_pixels": total,
        "micro_iou": _safe_divide(tp, tp + fp + fn),
        "micro_dice": _safe_divide(2 * tp, 2 * tp + fp + fn),
        "precision": _safe_divide(tp, tp + fp),
        "recall": _safe_divide(tp, tp + fn),
        "pixel_accuracy": _safe_divide(tp + tn, total),
        "predicted_positive_rate": _safe_divide(tp + fp, total),
        "observed_positive_rate": _safe_divide(tp + fn, total),
    }


def binary_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Micro-averaged binary segmentation metrics over all valid pixels."""

    return metrics_from_counts(confusion_counts(truth, prediction, valid))


def per_scene_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray | None = None,
) -> list[dict[str, float | int]]:
    """Compute metrics independently for each scene in a stacked array.

    ``truth`` and ``prediction`` have shape ``(N, H, W)``. If ``valid`` is
    omitted every pixel is scored; pass ``mask != -1`` to ignore missing data.
    """

    y = _as_bool(truth)
    p = _as_bool(prediction)
    if y.ndim != 3 or p.ndim != 3 or y.shape != p.shape:
        raise ValueError(f"expected matching (N, H, W) arrays, got {y.shape} and {p.shape}")
    masks = None if valid is None else _as_bool(valid)
    rows: list[dict[str, float | int]] = []
    for index in range(y.shape[0]):
        scene_valid = None if masks is None else masks[index]
        rows.append(metrics_from_counts(confusion_counts(y[index], p[index], scene_valid)))
    return rows


def mean_scene_metric(rows: Iterable[dict[str, float | int]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return float(np.mean(values)) if values else 0.0
