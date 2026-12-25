from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from wildfire_scar_mapping.artifacts import (
    hgb_model_path,
    load_manifest,
    load_pixel_model,
    load_results,
    load_subset,
    load_unet,
    predict_pixel_probabilities,
    predict_unet_probabilities,
    unet_checkpoint_path,
)
from wildfire_scar_mapping.constants import FEATURE_NAMES
from wildfire_scar_mapping.model import SmallUNet


def test_committed_subset_shapes_and_split_integrity() -> None:
    data = load_subset()
    assert data["fit_images"].shape == (120, 128, 128, 6)
    assert data["tune_images"].shape == (24, 128, 128, 6)
    assert data["val_images"].shape == (48, 128, 128, 6)
    for split in ("fit", "tune", "val"):
        images = data[f"{split}_images"]
        masks = data[f"{split}_masks"]
        assert images.dtype == np.uint8
        assert masks.dtype == np.int8
        assert set(np.unique(masks).tolist()).issubset({-1, 0, 1})
        assert masks.shape == images.shape[:3]
    fit_names = {str(name) for name in data["fit_names"]}
    tune_names = {str(name) for name in data["tune_names"]}
    val_names = {str(name) for name in data["val_names"]}
    assert len(fit_names) == 120 and len(tune_names) == 24 and len(val_names) == 48
    assert fit_names.isdisjoint(tune_names)
    assert fit_names.isdisjoint(val_names)
    assert tune_names.isdisjoint(val_names)
    assert all(name.endswith("_merged.tif") for name in fit_names | tune_names | val_names)


def test_manifest_checksums_match_committed_snapshot(project_root: Path) -> None:
    manifest = load_manifest()
    subset_file = project_root / "data" / "processed" / "hls_subset.npz"
    digest = hashlib.sha256(subset_file.read_bytes()).hexdigest()
    assert manifest["processed"]["sha256"] == digest
    assert manifest["processed"]["bytes"] == subset_file.stat().st_size
    assert manifest["license"] == "CC-BY-4.0"
    assert manifest["doi"] == "10.57967/hf/0956"
    assert manifest["raw_archive"]["sha256"] == (
        "4e6f99a75cb2c500547b20662a15cbd531dc421376f815e91846ea542798e8e6"
    )
    assert manifest["selection"]["fit_scenes"] == 120
    assert manifest["selection"]["val_scenes"] == 48


def test_results_schema_and_internal_metric_consistency() -> None:
    results = load_results()
    assert results["dataset"]["val_scenes"] == 48
    assert results["dataset"]["chip_size"] == 128
    assert results["models"]["unet"]["parameter_count"] > 100_000
    for key in ("nbr_threshold", "pixel_hgb", "unet"):
        val = results["models"][key]["val"]
        tp, fp, fn = val["tp"], val["fp"], val["fn"]
        assert val["micro_iou"] == pytest.approx(tp / (tp + fp + fn))
        assert val["micro_dice"] == pytest.approx(2 * tp / (2 * tp + fp + fn))
        assert val["precision"] == pytest.approx(tp / (tp + fp))
        assert val["recall"] == pytest.approx(tp / (tp + fn))
        assert len(results["models"][key]["scenes"]) == 48
        assert 0.0 <= val["micro_iou"] <= 1.0
        threshold = results["models"][key]["threshold"]
        if key == "nbr_threshold":
            assert -1.0 <= threshold <= 1.0
        else:
            assert 0.0 <= threshold <= 1.0
    assert results["prithvi"]["metrics_claimed"] is False
    assert results["prithvi"]["bundled"] is False
    assert results["prithvi"]["execution_status"] == "not_executed_in_cpu_build"


def test_unet_checkpoint_and_forward_pass() -> None:
    model, metadata = load_unet()
    assert isinstance(model, SmallUNet)
    assert metadata["in_channels"] == 6
    assert metadata["base_channels"] == 24
    assert len(metadata["norm_mean"]) == 6
    assert metadata["threshold"] == pytest.approx(load_results()["models"]["unet"]["threshold"])
    dummy = torch.zeros((2, 6, 32, 32))
    with torch.inference_mode():
        output = model(dummy)
    assert output.shape == (2, 1, 32, 32)
    assert unet_checkpoint_path().stat().st_size < 25_000_000


def test_pixel_model_predicts_valid_probabilities() -> None:
    payload = load_pixel_model()
    assert payload["feature_names"] == list(FEATURE_NAMES)
    assert 0.0 < payload["threshold"] < 1.0
    images = load_subset()["val_images"][:2]
    probabilities = predict_pixel_probabilities(payload, images)
    assert probabilities.shape == (2, 128, 128)
    assert probabilities.dtype == np.float32
    assert np.isfinite(probabilities).all()
    assert probabilities.min() >= 0.0 and probabilities.max() <= 1.0
    assert hgb_model_path().stat().st_size < 25_000_000


def test_unet_probabilities_on_two_validation_chips() -> None:
    data = load_subset()
    model, metadata = load_unet()
    images = data["val_images"][:2]
    probabilities = predict_unet_probabilities(
        model, images, np.asarray(metadata["norm_mean"]), np.asarray(metadata["norm_std"])
    )
    assert probabilities.shape == (2, 128, 128)
    assert np.isfinite(probabilities).all()
    assert 0.0 <= probabilities.min() <= probabilities.max() <= 1.0
    results = load_results()
    val_prob = predict_unet_probabilities(
        model,
        data["val_images"],
        np.asarray(metadata["norm_mean"]),
        np.asarray(metadata["norm_std"]),
        batch_size=16,
    )
    prediction = val_prob >= float(metadata["threshold"])
    valid = data["val_masks"] != -1
    truth = data["val_masks"] == 1
    tp = int(np.sum(truth & prediction & valid))
    fp = int(np.sum(~truth & prediction & valid))
    fn = int(np.sum(truth & ~prediction))
    assert tp == results["models"]["unet"]["val"]["tp"]
    assert fp == results["models"]["unet"]["val"]["fp"]
    assert fn == results["models"]["unet"]["val"]["fn"]
