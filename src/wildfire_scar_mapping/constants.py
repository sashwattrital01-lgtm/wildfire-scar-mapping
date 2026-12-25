"""Project constants shared by data, training and UI helpers."""

from __future__ import annotations

BANDS: tuple[str, ...] = ("Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2")
BAND_INDEX: dict[str, int] = {name: index for index, name in enumerate(BANDS)}
CHIP_SIZE = 128
RAW_CHIP_SIZE = 512
BURN = 1
UNBURNED = 0
MISSING = -1
SPECIAL_FEATURE_NAMES: tuple[str, ...] = ("NBR", "NDVI", "NDMI", "BSI", "NBR2")
FEATURE_NAMES: tuple[str, ...] = BANDS + SPECIAL_FEATURE_NAMES
