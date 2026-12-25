"""Presentation helpers used by the Streamlit app and reporting."""

from __future__ import annotations

import numpy as np

from .constants import BAND_INDEX, MISSING

EMBER = (255, 122, 69)
CYAN = (0, 198, 255)
YELLOW = (255, 221, 102)
MISSING_GREY = (86, 95, 122)


def _stretch_channel(channel: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    values = np.asarray(channel, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    lo, hi = np.percentile(finite, [low, high])
    if hi - lo < 1e-6:
        return np.clip(values, 0.0, 1.0)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def composite_rgb(
    image: np.ndarray,
    mode: str = "true",
    gamma: float = 0.85,
) -> np.ndarray:
    """Turn a six-band HLS chip into an enhanced RGB preview (uint8).

    ``mode='true'`` maps Red/Green/Blue; ``mode='false'`` maps NIR/Red/Green,
    a standard burn-scar composite where unburned vegetation appears red.
    """

    arr = np.asarray(image, dtype=np.float32)
    if arr.shape[-1] != 6:
        raise ValueError(f"expected six bands in last dimension, got {arr.shape}")
    if np.issubdtype(np.asarray(image).dtype, np.integer) and arr.max() > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    choices = {
        "true": ("Red", "Green", "Blue"),
        "false": ("NIR", "Red", "Green"),
    }
    if mode not in choices:
        raise ValueError(f"unknown composite mode {mode!r}; use 'true' or 'false'")
    channels = [_stretch_channel(arr[..., BAND_INDEX[name]]) for name in choices[mode]]
    rgb = np.stack(channels, axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0) ** float(gamma)
    return np.round(rgb * 255.0).astype(np.uint8)


def _parse_color(color: tuple[int, int, int] | str) -> tuple[int, int, int]:
    """Accept an RGB triple or a ``#rrggbb`` hex string."""

    if isinstance(color, str):
        value = color.strip().lstrip("#")
        if len(value) != 6:
            raise ValueError(f"hex color must look like #rrggbb, got {color!r}")
        try:
            return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
        except ValueError as exc:
            raise ValueError(f"invalid hex color {color!r}") from exc
    triplet = tuple(int(channel) for channel in color)
    if len(triplet) != 3:
        raise ValueError(f"color must have three channels, got {color!r}")
    return triplet  # type: ignore[return-value]


def _blend(
    base: np.ndarray,
    color: tuple[int, int, int] | str,
    alpha: float,
    mask: np.ndarray,
) -> np.ndarray:
    out = base.astype(np.float32).copy()
    target = np.asarray(_parse_color(color), dtype=np.float32).reshape(1, 1, 3)
    blend = out * (1.0 - alpha) + target * alpha
    out[mask] = blend[mask]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def overlay_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] | str = EMBER,
    alpha: float = 0.5,
) -> np.ndarray:
    """Tint pixels where ``mask`` is truthy onto an RGB image.

    ``color`` accepts an ``(r, g, b)`` tuple or a ``#rrggbb`` hex string.
    """

    base = np.asarray(rgb)
    if base.ndim != 3 or base.shape[-1] != 3:
        raise ValueError(f"rgb must have shape (H, W, 3), got {base.shape}")
    burn = np.asarray(mask).astype(bool)
    return _blend(base, color, float(alpha), burn)


def truth_overlay(
    rgb: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay ground truth: ember = burn, grey = missing data."""

    out = overlay_mask(rgb, np.asarray(mask) == 1, EMBER, alpha)
    missing = np.asarray(mask) == MISSING
    if missing.any():
        out = _blend(out, MISSING_GREY, 0.72, missing)
    return out


def error_overlay(
    rgb: np.ndarray,
    truth_mask: np.ndarray,
    prediction_mask: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """Visual diagnostic: orange TP, cyan false positive, yellow false negative."""

    truth = np.asarray(truth_mask).astype(bool)
    pred = np.asarray(prediction_mask).astype(bool)
    out = np.asarray(rgb).copy()
    out = _blend(out, EMBER, alpha, truth & pred)
    out = _blend(out, CYAN, alpha, ~truth & pred)
    out = _blend(out, YELLOW, alpha, truth & ~pred)
    return out


def nbr_scale_range(values: np.ndarray) -> tuple[float, float]:
    """Symmetric display limits for NBR heatmaps, clipped to [-1, 1]."""

    finite = np.asarray(values, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return (-1.0, 1.0)
    limit = max(0.2, float(np.percentile(np.abs(finite), 98)))
    limit = min(1.0, limit)
    return (-limit, limit)
