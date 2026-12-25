"""Committed-artifact loading and offline inference helpers."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .constants import FEATURE_NAMES, MISSING
from .metrics import binary_metrics, per_scene_metrics
from .model import SmallUNet
from .spectral import nbr_is_burned, normalized_burn_ratio, spectral_features


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def processed_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "data" / "processed"


def models_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "models"


def subset_path(root: Path | None = None) -> Path:
    return processed_dir(root) / "hls_subset.npz"


def results_path(root: Path | None = None) -> Path:
    return processed_dir(root) / "results.json"


def manifest_path(root: Path | None = None) -> Path:
    return processed_dir(root) / "manifest.json"


def unet_checkpoint_path(root: Path | None = None) -> Path:
    return models_dir(root) / "unet_burn_scar.pt"


def hgb_model_path(root: Path | None = None) -> Path:
    return models_dir(root) / "pixel_hgb.pkl"


REQUIRED_SUBSET_KEYS = (
    "fit_images",
    "fit_masks",
    "tune_images",
    "tune_masks",
    "val_images",
    "val_masks",
    "fit_names",
    "tune_names",
    "val_names",
)


def load_subset(path: Path | None = None) -> dict[str, np.ndarray]:
    """Load the committed processed HLS subset.

    Returns dict with uint8 image arrays ``(N, 128, 128, 6)`` and int8 mask
    arrays ``(N, 128, 128)`` whose values are -1 missing, 0 unburned and 1 burn.
    """

    target = path or subset_path()
    with np.load(target, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    missing = [key for key in REQUIRED_SUBSET_KEYS if key not in data]
    if missing:
        raise KeyError(f"subset is missing keys: {missing}")
    for split in ("fit", "tune", "val"):
        images = data[f"{split}_images"]
        masks = data[f"{split}_masks"]
        if images.ndim != 4 or images.shape[-1] != 6:
            raise ValueError(f"{split}_images has unexpected shape {images.shape}")
        if masks.shape != images.shape[:3]:
            raise ValueError(f"{split}_masks shape {masks.shape} does not match images")
        if not set(np.unique(masks)).issubset({-1, 0, 1}):
            raise ValueError(f"{split}_masks contains values outside -1/0/1")
        if len(set(map(str, data[f"{split}_names"]))) != images.shape[0]:
            raise ValueError(f"{split}_names has duplicate or missing names")
    return data


def load_results(path: Path | None = None) -> dict[str, Any]:
    with open(path or results_path(), encoding="utf-8") as handle:
        return json.load(handle)


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    with open(path or manifest_path(), encoding="utf-8") as handle:
        return json.load(handle)


def load_unet(path: Path | None = None) -> tuple[SmallUNet, dict[str, Any]]:
    checkpoint = torch.load(path or unet_checkpoint_path(), map_location="cpu", weights_only=True)
    model = SmallUNet(
        in_channels=int(checkpoint["in_channels"]),
        base_channels=int(checkpoint["base_channels"]),
        out_channels=1,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    metadata = {key: value for key, value in checkpoint.items() if key != "state_dict"}
    return model, metadata


def load_pixel_model(path: Path | None = None) -> dict[str, Any]:
    with open(path or hgb_model_path(), "rb") as handle:
        payload = pickle.load(handle)
    if payload.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("pixel model feature order does not match package constants")
    return payload


def normalize_chips(images: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    """Convert ``(N, H, W, 6)`` uint8 chips to normalized NCHW float tensors."""

    array = np.asarray(images, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 1, 6)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 1, 6)
    normalized = (array - mean_arr) / np.maximum(std_arr, 1e-5)
    return torch.from_numpy(normalized.transpose(0, 3, 1, 2)).float()


def predict_unet_probabilities(
    model: SmallUNet,
    images: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int = 8,
) -> np.ndarray:
    """Return burn probabilities ``(N, H, W)`` float32 from the U-Net."""

    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = normalize_chips(images[start : start + batch_size], mean, std)
            logits = model(batch)
            probabilities = torch.sigmoid(logits).squeeze(1).cpu().numpy().astype(np.float32)
            outputs.append(probabilities)
    if not outputs:
        height, width = images.shape[1:3]
        return np.zeros((0, height, width), dtype=np.float32)
    return np.concatenate(outputs, axis=0)


def predict_pixel_probabilities(payload: dict[str, Any], images: np.ndarray) -> np.ndarray:
    """Apply the HistGradientBoosting pixel model to every pixel of each chip."""

    model = payload["model"]
    features = spectral_features(images)  # (N, H, W, 11)
    flat = features.reshape(-1, features.shape[-1])
    proba = model.predict_proba(flat)
    classes = list(getattr(model, "classes_", [0, 1]))
    burn_column = classes.index(1) if 1 in classes else proba.shape[1] - 1
    return proba[:, burn_column].reshape(images.shape[:3]).astype(np.float32)


def valid_pixels(masks: np.ndarray) -> np.ndarray:
    return np.asarray(masks) != MISSING


def truth_masks(masks: np.ndarray) -> np.ndarray:
    return np.asarray(masks) == 1


def evaluate_probabilities(
    masks: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> tuple[dict[str, Any], list[dict[str, float | int]]]:
    """Evaluate probability maps at a fixed threshold against masks."""

    truth = truth_masks(masks)
    valid = valid_pixels(masks)
    prediction = np.asarray(probabilities) >= float(threshold)
    summary = binary_metrics(truth, prediction, valid)
    scenes = per_scene_metrics(truth, prediction, valid)
    return summary, scenes


def evaluate_nbr(
    images: np.ndarray,
    masks: np.ndarray,
    threshold: float,
) -> tuple[dict[str, Any], list[dict[str, float | int]]]:
    nbr = normalized_burn_ratio(images)
    prediction = nbr_is_burned(nbr, threshold)
    truth = truth_masks(masks)
    valid = valid_pixels(masks)
    return binary_metrics(truth, prediction, valid), per_scene_metrics(truth, prediction, valid)
