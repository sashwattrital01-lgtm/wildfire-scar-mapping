"""Paired scene audit, with consistent validity rules on screen and in downloads."""

from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image

from .metrics import binary_metrics
from .visuals import MISSING_GREY, error_overlay


def compare(masks, prediction, reference, names):
    """Score two models on exactly the same pixels in each named scene."""
    if masks.ndim != 3 or masks.shape != prediction.shape or masks.shape != reference.shape:
        raise ValueError("Expected aligned scene stacks")
    rows = []
    for name, mask, model, base in zip(names, masks, prediction, reference, strict=True):
        valid = mask != -1
        if not valid.any():
            continue
        truth = mask == 1
        a = binary_metrics(truth, model, valid)
        b = binary_metrics(truth, base, valid)
        rows.append(
            {
                "scene": str(name),
                "iou": a["micro_iou"],
                "reference_iou": b["micro_iou"],
                "delta": a["micro_iou"] - b["micro_iou"],
                "burn_fraction": a["observed_positive_rate"],
                "disagree": int(((model != base) & valid).sum()),
                "valid": a["valid_pixels"],
                "missed": a["fn"],
                "extra": a["fp"],
                "matched": a["tp"],
            }
        )
    if not rows:
        raise ValueError("No valid scenes")
    return pd.DataFrame(rows)


def paired_interval(differences, draws=3000, seed=42):
    """Percentile interval for mean scene IoU difference, resampling whole paired scenes."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Supply finite per-scene differences")
    sample = np.random.default_rng(seed).choice(values, (draws, len(values)), replace=True)
    return tuple(np.quantile(sample.mean(axis=1), [0.025, 0.975]))


def diagnostic(rgb, mask, prediction):
    result = error_overlay(rgb, mask == 1, prediction, 0.72)
    result[mask == -1] = MISSING_GREY
    return result


def mask_png(prediction, mask):
    """Lossless label image. Values are 0 clear, 1 burned and 255 unknown."""
    if prediction.shape != mask.shape or mask.ndim != 2:
        raise ValueError("Mask must match one scene")
    raster = np.where(mask == -1, 255, np.asarray(prediction, dtype=bool)).astype(np.uint8)
    output = BytesIO()
    Image.fromarray(raster).save(output, format="PNG")
    return output.getvalue()
