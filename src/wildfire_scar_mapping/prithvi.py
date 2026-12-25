"""Explicit, honest scaffold for the upstream Prithvi burn-scar checkpoint.

The public checkpoint ``burn_scars_Prithvi_100M.pth`` is a 1,198,537,753-byte
MMSegmentation/geospatial-fm checkpoint. It is too large to bundle, and its
upstream config expects the legacy ``geospatial_fm`` training stack rather than
the lightweight dependencies installed for this CPU build. These constants
mirror the published config so a future fine-tune can align preprocessing; no
Prithvi metrics are claimed by this project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PRITHVI_REPO_ID = "ibm-nasa-geospatial/Prithvi-EO-1.0-100M-burn-scar"
PRITHVI_CHECKPOINT_FILENAME = "burn_scars_Prithvi_100M.pth"
PRITHVI_CHECKPOINT_BYTES = 1_198_537_753
PRITHVI_CHECKPOINT_URL = (
    "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M-burn-scar/"
    "resolve/main/burn_scars_Prithvi_100M.pth"
)
PRITHVI_CONFIG_URL = (
    "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M-burn-scar/"
    "raw/main/burn_scars_Prithvi_100M.py"
)
PRITHVI_EXECUTION_STATUS = "not_executed_in_cpu_build"

# Values transcribed from burn_scars_Prithvi_100M.py in the public repo.
PRITHVI_CONFIG: dict[str, Any] = {
    "tile_size": 224,
    "orig_nsize": 512,
    "bands": [0, 1, 2, 3, 4, 5],
    "num_frames": 1,
    "num_layers": 12,
    "patch_size": 16,
    "embed_dim": 768,
    "num_heads": 12,
    "tubelet_size": 1,
    "ignore_index": -1,
    "image_nodata_replace": 0,
    "norm_means": [
        0.033349706741586264,
        0.05701185520536176,
        0.05889748132001316,
        0.2323245113436119,
        0.1972854853760658,
        0.11944914225186566,
    ],
    "norm_stds": [
        0.02269135568823774,
        0.026807560223070237,
        0.04004109844362779,
        0.07791732423672691,
        0.08708738838140137,
        0.07241979477437814,
    ],
    "upstream_stack": "mmsegmentation + geospatial_fm (legacy config imported from upstream)",
}


def preprocess_for_prithvi(images: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize uint8 chips to 224x224 and apply the official per-band normalization.

    Parameters
    ----------
    images:
        ``(N, H, W, 6)`` or ``(H, W, 6)`` HLS reflectance chips in [0, 1]
        (uint8 0-255 is accepted and divided by 255).
    size:
        Output tile size; the public burn-scar config uses 224.

    Returns
    -------
    np.ndarray
        Float32 array ``(N, 6, size, size)`` normalized with the published means
        and standard deviations. Shape matches the tensor expected upstream
        after adding a frame dimension.
    """

    arr = np.asarray(images)
    single = arr.ndim == 3
    if single:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[-1] != 6:
        raise ValueError(f"expected (N, H, W, 6) or (H, W, 6), got {arr.shape}")
    if np.issubdtype(arr.dtype, np.integer) or float(np.max(arr, initial=0.0)) > 1.5:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
    means = np.asarray(PRITHVI_CONFIG["norm_means"], dtype=np.float32)
    stds = np.asarray(PRITHVI_CONFIG["norm_stds"], dtype=np.float32)
    normalized: list[np.ndarray] = []
    for chip in arr:
        channels = []
        for band in range(6):
            resized = np.asarray(
                Image.fromarray(chip[..., band], mode="F").resize(
                    (size, size), resample=Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            channels.append((resized - means[band]) / stds[band])
        normalized.append(np.stack(channels, axis=0))
    stacked = np.stack(normalized, axis=0).astype(np.float32)
    return stacked[0] if single else stacked


def prithvi_status(local_weights: Path | None = None) -> dict[str, Any]:
    """Return an honest readiness record without touching the network."""

    path = Path(local_weights) if local_weights is not None else None
    present = bool(path and path.exists())
    size_bytes = int(path.stat().st_size) if present else 0
    size_matches = present and size_bytes == PRITHVI_CHECKPOINT_BYTES
    return {
        "repo_id": PRITHVI_REPO_ID,
        "checkpoint_filename": PRITHVI_CHECKPOINT_FILENAME,
        "expected_bytes": PRITHVI_CHECKPOINT_BYTES,
        "local_path": str(path) if path is not None else None,
        "local_file_present": present,
        "local_size_bytes": size_bytes,
        "local_size_matches": size_matches,
        "execution_status": PRITHVI_EXECUTION_STATUS,
        "bundled": False,
        "metrics_claimed": False,
        "reason": (
            "1.2 GB upstream checkpoint and legacy geospatial_fm/mmsegmentation stack; "
            "not fine-tuned or evaluated in this CPU build."
        ),
    }
