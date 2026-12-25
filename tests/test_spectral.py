from __future__ import annotations

import numpy as np
import pytest

from wildfire_scar_mapping.constants import BAND_INDEX, FEATURE_NAMES
from wildfire_scar_mapping.spectral import (
    nbr_is_burned,
    normalized_burn_ratio,
    spectral_features,
    to_reflectance,
)


def test_to_reflectance_converts_uint8_and_clips() -> None:
    raw = np.array([0, 127, 255], dtype=np.uint8)
    converted = to_reflectance(raw)
    assert converted.dtype == np.float32
    assert converted[0] == 0.0
    assert np.isclose(converted[1], 127 / 255)
    assert converted[2] == 1.0
    floats = to_reflectance(np.array([-0.2, 0.4, 1.7], dtype=np.float32))
    assert np.allclose(floats, [0.0, 0.4, 1.0])
    assert not np.shares_memory(floats, raw)


def test_nbr_formula_on_known_chip() -> None:
    chip = np.zeros((2, 2, 6), dtype=np.float32)
    nir = BAND_INDEX["NIR"]
    swir2 = BAND_INDEX["SWIR2"]
    chip[..., nir] = 0.6
    chip[..., swir2] = 0.2
    nbr = normalized_burn_ratio(chip)
    assert nbr.shape == (2, 2)
    assert np.allclose(nbr, (0.6 - 0.2) / (0.6 + 0.2))
    # A black pixel has zero denominator and must return a finite zero.
    assert np.isfinite(normalized_burn_ratio(np.zeros((1, 1, 6), dtype=np.float32))).all()
    assert normalized_burn_ratio(np.zeros((1, 1, 6), dtype=np.float32))[0, 0] == 0.0


def test_nbr_is_lower_after_swir2_increase() -> None:
    healthy = np.zeros((1, 1, 6), dtype=np.float32)
    healthy[..., BAND_INDEX["NIR"]] = 0.5
    healthy[..., BAND_INDEX["SWIR2"]] = 0.15
    burned = healthy.copy()
    burned[..., BAND_INDEX["SWIR2"]] = 0.45
    nbr_healthy = normalized_burn_ratio(healthy)[0, 0]
    nbr_burned = normalized_burn_ratio(burned)[0, 0]
    assert nbr_burned < nbr_healthy
    assert nbr_is_burned(np.array([nbr_burned]), 0.1)[0]
    assert not nbr_is_burned(np.array([nbr_healthy]), 0.1)[0]


def test_spectral_features_order_and_finiteness() -> None:
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(3, 8, 8, 6), dtype=np.uint8)
    features = spectral_features(images)
    assert features.shape == (3, 8, 8, len(FEATURE_NAMES)) == (3, 8, 8, 11)
    assert np.isfinite(features).all()
    reflectance = images.astype(np.float32) / 255.0
    assert np.allclose(features[..., :6], reflectance)
    nbr = features[..., 6]
    assert np.allclose(nbr, normalized_burn_ratio(images), atol=1e-6)
    ndvi = (reflectance[..., 3] - reflectance[..., 2]) / (
        reflectance[..., 3] + reflectance[..., 2] + 1e-12
    )
    assert np.allclose(features[..., 7], ndvi, atol=1e-5)


def test_spectral_features_rejects_wrong_band_count() -> None:
    with pytest.raises(ValueError, match="band dimension"):
        spectral_features(np.zeros((4, 4, 5), dtype=np.float32))
