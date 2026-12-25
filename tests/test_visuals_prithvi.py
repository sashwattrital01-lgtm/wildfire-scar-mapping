from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wildfire_scar_mapping.prithvi import (
    PRITHVI_CHECKPOINT_BYTES,
    PRITHVI_CONFIG,
    PRITHVI_EXECUTION_STATUS,
    preprocess_for_prithvi,
    prithvi_status,
)
from wildfire_scar_mapping.visuals import (
    CYAN,
    EMBER,
    YELLOW,
    composite_rgb,
    error_overlay,
    nbr_scale_range,
    overlay_mask,
    truth_overlay,
)


def test_composite_rgb_modes_and_validation() -> None:
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, size=(12, 14, 6), dtype=np.uint8)
    true_rgb = composite_rgb(image, mode="true")
    false_rgb = composite_rgb(image, mode="false")
    assert true_rgb.shape == (12, 14, 3) and true_rgb.dtype == np.uint8
    assert false_rgb.shape == (12, 14, 3) and false_rgb.dtype == np.uint8
    assert not np.array_equal(true_rgb, false_rgb)
    with pytest.raises(ValueError, match="unknown composite mode"):
        composite_rgb(image, mode="infrared")


def test_overlay_mask_only_tints_selected_pixels() -> None:
    base = np.zeros((4, 4, 3), dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 2] = True
    out = overlay_mask(base, mask, EMBER, alpha=0.5)
    assert np.all(out[~mask] == 0)
    assert np.allclose(out[1, 2], np.round(np.asarray(EMBER) * 0.5), atol=1)
    hex_out = overlay_mask(base, mask, "#ff7a45", alpha=0.5)
    assert np.array_equal(out, hex_out)
    with pytest.raises(ValueError, match="hex color"):
        overlay_mask(base, mask, "#fff")
    with pytest.raises(ValueError, match="rgb must have shape"):
        overlay_mask(np.zeros((4, 4)), mask)


def test_truth_and_error_overlays() -> None:
    base = np.zeros((2, 2, 3), dtype=np.uint8)
    truth_mask = np.array([[1, 1], [-1, 0]], dtype=np.int8)
    truth_image = truth_overlay(base, truth_mask, alpha=0.5)
    assert np.allclose(truth_image[0, 0], np.round(np.asarray(EMBER) * 0.5), atol=1)
    assert np.allclose(truth_image[1, 0], np.round(np.asarray((86, 95, 122)) * 0.72), atol=1)
    assert np.all(truth_image[1, 1] == 0)

    truth = np.array([[1, 1], [0, 0]], dtype=bool)
    prediction = np.array([[1, 0], [1, 0]], dtype=bool)
    errors = error_overlay(base, truth, prediction, alpha=0.55)
    assert np.allclose(errors[0, 0], np.round(np.asarray(EMBER) * 0.55), atol=1)  # TP
    assert np.allclose(errors[0, 1], np.round(np.asarray(YELLOW) * 0.55), atol=1)  # FN
    assert np.allclose(errors[1, 0], np.round(np.asarray(CYAN) * 0.55), atol=1)  # FP
    assert np.all(errors[1, 1] == 0)  # TN


def test_nbr_scale_range_is_symmetric_and_bounded() -> None:
    low, high = nbr_scale_range(np.array([-0.8, 0.1, 0.4, np.nan]))
    assert low == pytest.approx(-high)
    assert 0.2 <= high <= 1.0
    zero_low, zero_high = nbr_scale_range(np.zeros((3, 3)))
    assert (zero_low, zero_high) == (-0.2, 0.2)


def test_prithvi_config_and_preprocessing_bridge() -> None:
    assert PRITHVI_CONFIG["tile_size"] == 224
    assert PRITHVI_CONFIG["num_layers"] == 12
    assert PRITHVI_CONFIG["embed_dim"] == 768
    assert len(PRITHVI_CONFIG["norm_means"]) == 6
    assert PRITHVI_CHECKPOINT_BYTES == 1_198_537_753
    assert PRITHVI_EXECUTION_STATUS == "not_executed_in_cpu_build"

    constant = np.asarray(PRITHVI_CONFIG["norm_means"], dtype=np.float32).reshape(1, 1, 6)
    chip = np.broadcast_to(constant, (8, 8, 6)).astype(np.float32)
    processed = preprocess_for_prithvi(chip, size=16)
    assert processed.shape == (6, 16, 16)
    assert processed.dtype == np.float32
    assert np.allclose(processed, 0.0, atol=1e-5)

    batch = np.zeros((2, 8, 8, 6), dtype=np.uint8)
    batch[..., 0] = 255
    output = preprocess_for_prithvi(batch, size=16)
    assert output.shape == (2, 6, 16, 16)
    assert np.isfinite(output).all()
    with pytest.raises(ValueError, match="expected"):
        preprocess_for_prithvi(np.zeros((8, 8, 5), dtype=np.float32))


def test_prithvi_status_is_honest_and_checks_local_file(tmp_path: Path) -> None:
    missing = prithvi_status(tmp_path / "absent.pth")
    assert missing["metrics_claimed"] is False
    assert missing["bundled"] is False
    assert missing["local_file_present"] is False
    assert missing["execution_status"] == "not_executed_in_cpu_build"

    fake = tmp_path / "small.pth"
    fake.write_bytes(b"not-a-checkpoint")
    status = prithvi_status(fake)
    assert status["local_file_present"] is True
    assert status["local_size_matches"] is False
    assert status["metrics_claimed"] is False
