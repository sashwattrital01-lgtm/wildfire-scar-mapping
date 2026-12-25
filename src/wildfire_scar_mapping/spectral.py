"""Spectral helpers: reflectance conversion, indices and threshold masks."""

from __future__ import annotations

import numpy as np

from .constants import BAND_INDEX


def to_reflectance(images: np.ndarray) -> np.ndarray:
    """Return float32 surface reflectance in [0, 1].

    Processed chips are stored as uint8 (reflectance * 255). Float arrays are
    assumed to already hold reflectance in [0, 1] and are only clipped.
    """

    arr = np.asarray(images)
    if np.issubdtype(arr.dtype, np.integer):
        out = arr.astype(np.float32) / 255.0
    else:
        out = arr.astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    out = np.zeros_like(numerator, dtype=np.float32)
    mask = np.abs(denominator) > eps
    np.divide(numerator, denominator, out=out, where=mask)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def normalized_burn_ratio(images: np.ndarray) -> np.ndarray:
    """Normalized Burn Ratio, ``(NIR - SWIR2) / (NIR + SWIR2)``.

    Works for arrays shaped ``(..., 6)`` or a single chip ``(H, W, 6)``.
    Returns float32 values in [-1, 1].
    """

    refl = to_reflectance(images)
    nir = refl[..., BAND_INDEX["NIR"]]
    swir2 = refl[..., BAND_INDEX["SWIR2"]]
    nbr = _safe_ratio(nir - swir2, nir + swir2)
    return np.clip(nbr, -1.0, 1.0).astype(np.float32)


def spectral_features(images: np.ndarray) -> np.ndarray:
    """Build the 11 tabular features used by the pixel classifier.

    Input is ``(H, W, 6)`` or ``(N, H, W, 6)``; output is ``(H, W, 11)`` or
    ``(N, H, W, 11)``. Order matches ``constants.FEATURE_NAMES``: the six
    reflectance bands followed by NBR, NDVI, NDMI, BSI and NBR2.
    """

    refl = to_reflectance(images)
    if refl.ndim < 2 or refl.shape[-1] != 6:
        raise ValueError(f"expected trailing band dimension of 6, got {refl.shape}")
    blue, green, red, nir, swir1, swir2 = (refl[..., i] for i in range(6))

    nbr = np.clip(_safe_ratio(nir - swir2, nir + swir2), -1.0, 1.0)
    ndvi = np.clip(_safe_ratio(nir - red, nir + red), -1.0, 1.0)
    ndmi = np.clip(_safe_ratio(nir - swir1, nir + swir1), -1.0, 1.0)
    bsi = np.clip(
        _safe_ratio((swir1 + red) - (nir + blue), (swir1 + red) + (nir + blue)),
        -1.0,
        1.0,
    )
    nbr2 = np.clip(_safe_ratio(swir1 - swir2, swir1 + swir2), -1.0, 1.0)
    features = np.stack([blue, green, red, nir, swir1, swir2, nbr, ndvi, ndmi, bsi, nbr2], axis=-1)
    return np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def nbr_is_burned(nbr: np.ndarray, threshold: float) -> np.ndarray:
    """Boolean burn decision for NBR values below ``threshold``."""

    return np.asarray(nbr, dtype=np.float32) < float(threshold)
