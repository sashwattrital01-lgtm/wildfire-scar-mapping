"""Train NBR, pixel-HGB and U-Net burn-scar models on the committed HLS subset.

Split discipline:
- 120 official *training* scenes fit the models.
- 24 held-out official *training* scenes tune decision thresholds and select
  the U-Net checkpoint (no validation-scene labels touch training decisions).
- 48 official *validation* scenes are scored once for the final report.

Outputs: ``models/pixel_hgb.pkl``, ``models/unet_burn_scar.pt`` and
``data/processed/results.json``. Runtime is a few minutes on CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

from wildfire_scar_mapping.artifacts import (
    hgb_model_path,
    load_subset,
    predict_pixel_probabilities,
    predict_unet_probabilities,
    results_path,
    unet_checkpoint_path,
    valid_pixels,
)
from wildfire_scar_mapping.constants import FEATURE_NAMES, MISSING
from wildfire_scar_mapping.metrics import (
    binary_metrics,
    mean_scene_metric,
    per_scene_metrics,
)
from wildfire_scar_mapping.model import SmallUNet
from wildfire_scar_mapping.prithvi import PRITHVI_EXECUTION_STATUS, prithvi_status
from wildfire_scar_mapping.spectral import (
    nbr_is_burned,
    normalized_burn_ratio,
    spectral_features,
)

SEED = 42
BASE_CHANNELS = 24
EPOCHS = 24
BATCH_SIZE = 8
LEARNING_RATE = 1.5e-3
WEIGHT_DECAY = 1e-4
MAX_HGB_SAMPLES_PER_CLASS = 55_000
NBR_GRID = np.round(np.linspace(-0.75, 0.45, 241), 4)
HGB_GRID = np.round(np.linspace(0.05, 0.95, 91), 4)
UNET_GRID = np.round(np.linspace(0.10, 0.90, 81), 4)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    warnings.filterwarnings("ignore", category=UserWarning, module="torch")


def _burn_fraction(mask: np.ndarray) -> float:
    valid = mask != MISSING
    return float(np.sum((mask == 1) & valid) / max(1, int(valid.sum())))


def _valid_fraction(mask: np.ndarray) -> float:
    return float(np.mean(mask != MISSING))


def _tune_threshold(
    masks: np.ndarray,
    probabilities: np.ndarray,
    grid: np.ndarray,
) -> tuple[float, list[dict[str, float]]]:
    truth = masks == 1
    valid = masks != MISSING
    best_threshold = float(grid[0])
    best_iou = -1.0
    curve: list[dict[str, float]] = []
    for threshold in grid:
        metrics = binary_metrics(truth, probabilities >= threshold, valid)
        curve.append(
            {
                "threshold": float(threshold),
                "micro_iou": float(metrics["micro_iou"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
            }
        )
        if float(metrics["micro_iou"]) > best_iou + 1e-12:
            best_iou = float(metrics["micro_iou"])
            best_threshold = float(threshold)
    return best_threshold, curve


def _tune_nbr_threshold(
    masks: np.ndarray,
    nbr: np.ndarray,
    grid: np.ndarray,
) -> tuple[float, list[dict[str, float]]]:
    truth = masks == 1
    valid = masks != MISSING
    best_threshold = float(grid[0])
    best_iou = -1.0
    curve: list[dict[str, float]] = []
    for threshold in grid:
        metrics = binary_metrics(truth, nbr_is_burned(nbr, float(threshold)), valid)
        curve.append(
            {
                "threshold": float(threshold),
                "micro_iou": float(metrics["micro_iou"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
            }
        )
        if float(metrics["micro_iou"]) > best_iou + 1e-12:
            best_iou = float(metrics["micro_iou"])
            best_threshold = float(threshold)
    return best_threshold, curve


def _summarize_scenes(
    masks: np.ndarray,
    prediction: np.ndarray,
    names: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    truth = masks == 1
    valid = masks != MISSING
    summary: dict[str, Any] = dict(binary_metrics(truth, prediction, valid))
    rows = per_scene_metrics(truth, prediction, valid)
    summary["mean_scene_iou"] = mean_scene_metric(rows, "micro_iou")
    summary["mean_scene_dice"] = mean_scene_metric(rows, "micro_dice")
    summary["median_scene_iou"] = float(np.median([row["micro_iou"] for row in rows]))
    summary["min_scene_iou"] = float(np.min([row["micro_iou"] for row in rows]))
    summary["max_scene_iou"] = float(np.max([row["micro_iou"] for row in rows]))
    scenes: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        scene = {
            "name": str(names[index]),
            "burn_fraction": _burn_fraction(masks[index]),
            "valid_fraction": _valid_fraction(masks[index]),
            **{
                key: float(value) if key not in {"tp", "fp", "fn", "tn"} else int(value)
                for key, value in row.items()
            },
        }
        scenes.append(scene)
    return summary, scenes


def _sample_pixel_training_set(
    images: np.ndarray,
    masks: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    features = spectral_features(images).reshape(-1, len(FEATURE_NAMES))
    flat_masks = masks.reshape(-1)
    burn_index = np.flatnonzero(flat_masks == 1)
    unburned_index = np.flatnonzero(flat_masks == 0)
    if burn_index.size == 0 or unburned_index.size == 0:
        raise ValueError("training split must contain both burned and unburned pixels")
    n_burn = min(MAX_HGB_SAMPLES_PER_CLASS, burn_index.size)
    n_unburned = min(MAX_HGB_SAMPLES_PER_CLASS, unburned_index.size)
    picked_burn = rng.choice(burn_index, size=n_burn, replace=False)
    picked_unburned = rng.choice(unburned_index, size=n_unburned, replace=False)
    chosen = np.concatenate([picked_burn, picked_unburned])
    rng.shuffle(chosen)
    return features[chosen], (flat_masks[chosen] == 1).astype(np.uint8)


def _augment_batch(
    images: np.ndarray,
    masks: np.ndarray,
    indices: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    batch_images = images[indices].astype(np.float32) / 255.0
    batch_masks = masks[indices].copy()
    for position in range(batch_images.shape[0]):
        rotations = int(rng.integers(0, 4))
        if rotations:
            batch_images[position] = np.rot90(batch_images[position], k=rotations, axes=(0, 1))
            batch_masks[position] = np.rot90(batch_masks[position], k=rotations, axes=(0, 1))
        if rng.random() < 0.5:
            batch_images[position] = np.flip(batch_images[position], axis=1)
            batch_masks[position] = np.flip(batch_masks[position], axis=1)
        if rng.random() < 0.5:
            batch_images[position] = np.flip(batch_images[position], axis=0)
            batch_masks[position] = np.flip(batch_masks[position], axis=0)
    return np.ascontiguousarray(batch_images), batch_masks


def _soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    probabilities = torch.sigmoid(logits) * valid
    intersection = (probabilities * targets * valid).sum()
    denominator = probabilities.sum() + (targets * valid).sum()
    return 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)


def train_unet(
    fit_images: np.ndarray,
    fit_masks: np.ndarray,
    tune_images: np.ndarray,
    tune_masks: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    epochs: int,
    seed: int,
) -> tuple[SmallUNet, list[dict[str, float]], int, np.ndarray]:
    set_seed(seed)
    model = SmallUNet(in_channels=6, base_channels=BASE_CHANNELS, out_channels=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    mean_t = torch.from_numpy(mean.astype(np.float32)).reshape(1, 6, 1, 1)
    std_t = torch.from_numpy(std.astype(np.float32)).reshape(1, 6, 1, 1)
    rng = np.random.default_rng(seed)
    n_fit = len(fit_images)
    steps_per_epoch = math.ceil(n_fit / BATCH_SIZE)
    best_dice = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    history: list[dict[str, float]] = []
    epoch_seconds: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        order = rng.permutation(n_fit)
        total_loss = 0.0
        for step in range(steps_per_epoch):
            indices = order[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]
            batch_images, batch_masks = _augment_batch(fit_images, fit_masks, indices, rng)
            x = torch.from_numpy(batch_images.transpose(0, 3, 1, 2)).float()
            x = (x - mean_t) / std_t
            valid = torch.from_numpy(batch_masks != MISSING).float()
            targets = torch.from_numpy(batch_masks == 1).float()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x).squeeze(1)
            bce_loss = (bce(logits, targets) * valid).sum() / valid.sum().clamp_min(1.0)
            dice_loss = _soft_dice_loss(logits, targets, valid)
            loss = 0.5 * bce_loss + 0.5 * dice_loss
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        scheduler.step()
        epoch_seconds.append(time.time() - epoch_start)

        tune_probabilities = predict_unet_probabilities(
            model, tune_images, mean, std, batch_size=16
        )
        tune_metrics = binary_metrics(
            tune_masks == 1, tune_probabilities >= 0.5, tune_masks != MISSING
        )
        tune_iou = float(tune_metrics["micro_iou"])
        tune_dice = float(tune_metrics["micro_dice"])
        record = {
            "epoch": float(epoch),
            "train_loss": float(total_loss / n_fit),
            "tune_micro_iou_at_0_5": tune_iou,
            "tune_micro_dice_at_0_5": tune_dice,
            "seconds": float(epoch_seconds[-1]),
        }
        history.append(record)
        marker = ""
        if tune_dice > best_dice + 1e-6:
            best_dice = tune_dice
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            marker = " *"
        print(
            f"  epoch {epoch:02d}/{epochs} loss={record['train_loss']:.4f} "
            f"tune IoU@0.5={tune_iou:.4f} Dice={tune_dice:.4f} "
            f"({record['seconds']:.1f}s){marker}",
            flush=True,
        )

    if best_state is None:
        raise RuntimeError("U-Net training did not produce a checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, np.asarray(epoch_seconds, dtype=np.float32)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    set_seed(SEED)
    torch.set_num_threads(args.threads)
    data = load_subset(args.subset)
    fit_images = data["fit_images"]
    fit_masks = data["fit_masks"]
    tune_images = data["tune_images"]
    tune_masks = data["tune_masks"]
    val_images = data["val_images"]
    val_masks = data["val_masks"]
    fit_names = data["fit_names"]
    tune_names = data["tune_names"]
    val_names = data["val_names"]

    fit_valid = valid_pixels(fit_masks)
    fit_reflectance = fit_images.astype(np.float32) / 255.0
    mean = np.asarray(
        [fit_reflectance[..., band][fit_valid].mean() for band in range(6)], dtype=np.float32
    )
    std = np.asarray(
        [fit_reflectance[..., band][fit_valid].std() for band in range(6)], dtype=np.float32
    )
    std = np.maximum(std, 1e-4)
    print("Fit band mean:", np.round(mean, 4).tolist())
    print("Fit band std:", np.round(std, 4).tolist())

    # 1. Spectral baseline: NBR below a threshold tuned on the tuning scenes.
    tune_nbr = normalized_burn_ratio(tune_images)
    nbr_threshold, nbr_curve = _tune_nbr_threshold(tune_masks, tune_nbr, NBR_GRID)
    tune_nbr_metrics = binary_metrics(
        tune_masks == 1, nbr_is_burned(tune_nbr, nbr_threshold), tune_masks != MISSING
    )
    val_nbr = normalized_burn_ratio(val_images)
    nbr_precision = nbr_is_burned(val_nbr, nbr_threshold)
    nbr_summary, nbr_scenes = _summarize_scenes(val_masks, nbr_precision, val_names)
    print(f"NBR threshold {nbr_threshold:.3f}: val IoU {nbr_summary['micro_iou']:.4f}")

    # 2. Pixel HistGradientBoosting baseline on spectral features.
    pixel_rng = np.random.default_rng(SEED)
    pixel_x, pixel_y = _sample_pixel_training_set(fit_images, fit_masks, pixel_rng)
    hgb = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.07,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=SEED,
    )
    hgb_started = time.time()
    hgb.fit(pixel_x, pixel_y)
    hgb_seconds = time.time() - hgb_started
    hgb_payload = {
        "model": hgb,
        "feature_names": list(FEATURE_NAMES),
        "trained_on": "120 fit scenes, balanced pixel sample",
        "fit_pixel_samples": int(len(pixel_y)),
    }
    tune_hgb_prob = predict_pixel_probabilities(hgb_payload, tune_images)
    hgb_threshold, hgb_curve = _tune_threshold(tune_masks, tune_hgb_prob, HGB_GRID)
    hgb_payload["threshold"] = hgb_threshold
    tune_hgb_metrics = binary_metrics(
        tune_masks == 1, tune_hgb_prob >= hgb_threshold, tune_masks != MISSING
    )
    val_hgb_prob = predict_pixel_probabilities(hgb_payload, val_images)
    hgb_summary, hgb_scenes = _summarize_scenes(val_masks, val_hgb_prob >= hgb_threshold, val_names)
    print(f"Pixel HGB threshold {hgb_threshold:.2f}: val IoU {hgb_summary['micro_iou']:.4f}")

    # 3. Champion candidate: compact U-Net trained on chips.
    print("Training U-Net...", flush=True)
    unet_started = time.time()
    unet, history, best_epoch, epoch_seconds = train_unet(
        fit_images=fit_images,
        fit_masks=fit_masks,
        tune_images=tune_images,
        tune_masks=tune_masks,
        mean=mean,
        std=std,
        epochs=args.epochs,
        seed=SEED,
    )
    tune_unet_prob = predict_unet_probabilities(unet, tune_images, mean, std, batch_size=16)
    unet_threshold, unet_curve = _tune_threshold(tune_masks, tune_unet_prob, UNET_GRID)
    tune_unet_metrics = binary_metrics(
        tune_masks == 1, tune_unet_prob >= unet_threshold, tune_masks != MISSING
    )
    val_unet_prob = predict_unet_probabilities(unet, val_images, mean, std, batch_size=16)
    unet_summary, unet_scenes = _summarize_scenes(
        val_masks, val_unet_prob >= unet_threshold, val_names
    )
    at_half = _summarize_scenes(val_masks, val_unet_prob >= 0.5, val_names)[0]
    unet_seconds = time.time() - unet_started
    print(
        f"U-Net threshold {unet_threshold:.2f}: val IoU {unet_summary['micro_iou']:.4f} "
        f"Dice {unet_summary['micro_dice']:.4f}"
    )

    # Persist artifacts (all JSON-serializable values are plain Python types).
    hgb_model_path(args.root).parent.mkdir(parents=True, exist_ok=True)
    with open(hgb_model_path(args.root), "wb") as handle:
        pickle.dump(hgb_payload, handle, protocol=4)
    checkpoint = {
        "state_dict": {key: value.detach().cpu() for key, value in unet.state_dict().items()},
        "in_channels": 6,
        "base_channels": BASE_CHANNELS,
        "norm_mean": [float(value) for value in mean],
        "norm_std": [float(value) for value in std],
        "threshold": float(unet_threshold),
        "best_epoch": int(best_epoch),
        "epochs_trained": int(args.epochs),
        "seed": SEED,
    }
    torch.save(checkpoint, unet_checkpoint_path(args.root))

    manifest_path = args.subset.parent / "manifest.json"
    manifest = {}
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)

    dataset = {
        "name": manifest.get("dataset", "HLS Burn Scars (IBM/NASA Geospatial)"),
        "source_url": manifest.get(
            "homepage", "https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars"
        ),
        "doi": manifest.get("doi", "10.57967/hf/0956"),
        "license": manifest.get("license", "CC-BY-4.0"),
        "fit_scenes": int(len(fit_images)),
        "tune_scenes": int(len(tune_images)),
        "val_scenes": int(len(val_images)),
        "chip_size": int(fit_images.shape[1]),
        "bands": ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"],
        "fit_burn_pixel_fraction": float(np.mean(fit_masks == 1)),
        "tune_burn_pixel_fraction": float(np.mean(tune_masks == 1)),
        "val_burn_pixel_fraction": float(np.mean(val_masks == 1)),
        "fit_valid_pixel_fraction": float(np.mean(fit_masks != MISSING)),
        "tune_valid_pixel_fraction": float(np.mean(tune_masks != MISSING)),
        "val_valid_pixel_fraction": float(np.mean(val_masks != MISSING)),
        "raw_archive_sha256": manifest.get("raw_archive", {}).get("sha256"),
    }

    results: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": SEED,
        "dataset": dataset,
        "splits": {
            "fit": "120 scenes from official training split; model fitting only",
            "tune": "24 scenes from official training split; thresholds + checkpoint selection",
            "val": "48 scenes from official validation split; held out from all fitting decisions",
            "fit_names": [str(value) for value in fit_names],
            "tune_names": [str(value) for value in tune_names],
            "val_names": [str(value) for value in val_names],
        },
        "models": {
            "nbr_threshold": {
                "display_name": "NBR < threshold",
                "threshold": float(nbr_threshold),
                "threshold_selected_on": "tune split (24 official training scenes)",
                "tune": {
                    key: float(value)
                    if key not in {"tp", "fp", "fn", "tn", "valid_pixels"}
                    else int(value)
                    for key, value in tune_nbr_metrics.items()
                },
                "val": nbr_summary,
                "scenes": nbr_scenes,
            },
            "pixel_hgb": {
                "display_name": "Pixel HistGradientBoosting",
                "threshold": float(hgb_threshold),
                "threshold_selected_on": "tune split (24 official training scenes)",
                "tune": {
                    key: float(value)
                    if key not in {"tp", "fp", "fn", "tn", "valid_pixels"}
                    else int(value)
                    for key, value in tune_hgb_metrics.items()
                },
                "val": hgb_summary,
                "scenes": hgb_scenes,
                "fit_pixel_samples": int(len(pixel_y)),
                "fit_seconds": float(hgb_seconds),
                "feature_names": list(FEATURE_NAMES),
                "hyperparameters": {
                    "max_iter": 220,
                    "learning_rate": 0.07,
                    "max_leaf_nodes": 31,
                    "min_samples_leaf": 40,
                    "l2_regularization": 1.0,
                },
            },
            "unet": {
                "display_name": "Compact U-Net (6-band)",
                "threshold": float(unet_threshold),
                "threshold_selected_on": "tune split (24 official training scenes)",
                "tune": {
                    key: float(value)
                    if key not in {"tp", "fp", "fn", "tn", "valid_pixels"}
                    else int(value)
                    for key, value in tune_unet_metrics.items()
                },
                "val": unet_summary,
                "val_at_0_5": at_half,
                "scenes": unet_scenes,
                "parameter_count": int(unet.parameter_count()),
                "base_channels": BASE_CHANNELS,
                "epochs": int(args.epochs),
                "best_epoch": int(best_epoch),
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "training_seconds": float(unet_seconds),
                "epoch_seconds_mean": float(epoch_seconds.mean()),
                "norm_mean": [float(value) for value in mean],
                "norm_std": [float(value) for value in std],
                "history": history,
                "threshold_curve": unet_curve,
            },
        },
        "threshold_curves": {
            "nbr_threshold": nbr_curve,
            "pixel_hgb": hgb_curve,
        },
        "prithvi": {
            **prithvi_status(),
            "execution_status": PRITHVI_EXECUTION_STATUS,
        },
        "runtime_seconds": float(time.time() - started),
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    with open(args.results, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Saved artifacts to {args.root} and {args.results} ({results['runtime_seconds']:.1f}s)")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--subset", type=Path, default=Path("data/processed/hls_subset.npz"))
    parser.add_argument("--results", type=Path, default=results_path())
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not args.subset.exists():
        args.subset = args.root / "data/processed/hls_subset.npz"
    if not args.results.is_absolute():
        args.results = args.root / "data/processed/results.json"
    run(args)


if __name__ == "__main__":
    main()
