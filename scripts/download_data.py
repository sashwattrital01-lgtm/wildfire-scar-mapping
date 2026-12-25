"""Download and process a reproducible HLS burn-scar subset from the real dataset.

Source: ibm-nasa-geospatial/hls_burn_scars (CC-BY-4.0, DOI 10.57967/hf/0956).
The 2.65 GB archive is gitignored. This script selects a deterministic subset
of real training/validation scenes, resizes 512x512 six-band chips to 128x128
uint8 reflectance, preserves masks (-1 missing, 0 unburned, 1 burn), writes a
compact NPZ snapshot and records checksums in a manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from wildfire_scar_mapping.constants import BANDS, CHIP_SIZE, MISSING, RAW_CHIP_SIZE

DATASET_URL = (
    "https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars/resolve/main/"
    "hls_burn_scars.tar.gz"
)
DATASET_DOI = "10.57967/hf/0956"
DATASET_LICENSE = "CC-BY-4.0"
EXPECTED_TAR_BYTES = 2_645_552_531
EXPECTED_SHA256 = "4e6f99a75cb2c500547b20662a15cbd531dc421376f815e91846ea542798e8e6"
BAND_ORDER_NOTE = "Blue, Green, Red, NIR, SWIR1, SWIR2 (HLS B02,B03,B04,B8A,B11,B12)"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_archive(raw_dir: Path, url: str = DATASET_URL) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / "hls_burn_scars.tar.gz"
    if not target.exists() or target.stat().st_size != EXPECTED_TAR_BYTES:
        partial = target.with_suffix(".part")
        print(f"Downloading {url} -> {target}")
        request = urllib.request.Request(url, headers={"User-Agent": "wildfire-scar-mapping/0.1"})
        with urllib.request.urlopen(request, timeout=180) as response, open(partial, "wb") as out:
            total = 0
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                total += len(chunk)
                if total % (256 * 1024 * 1024) < 8 * 1024 * 1024:
                    print(f"  {total / 1e6:.0f} MB downloaded")
        partial.replace(target)
    return target


def discover_pairs(archive: Path) -> tuple[dict[str, list[tuple[str, str]]], dict[str, int]]:
    """Scan the tar headers and pair *_merged.tif with *.mask.tif."""

    split_pairs: dict[str, list[tuple[str, str]]] = {"training": [], "validation": []}
    with tarfile.open(archive, "r:gz") as tar:
        names = {member.name for member in tar if member.isfile()}
    for merged in sorted(names):
        if not merged.endswith("_merged.tif"):
            continue
        mask = merged[: -len("_merged.tif")] + ".mask.tif"
        if mask not in names:
            continue
        lowered = merged.lower().replace("\\", "/")
        if "/training/" in lowered or lowered.startswith("training/"):
            split = "training"
        elif "/validation/" in lowered or lowered.startswith("validation/"):
            split = "validation"
        else:
            continue
        split_pairs[split].append((merged, mask))
    stats = {split: len(pairs) for split, pairs in split_pairs.items()}
    return split_pairs, stats


def evenly_spaced(items: list[str], count: int) -> list[str]:
    if count <= 0:
        return []
    if count >= len(items):
        return list(items)
    indices = np.linspace(0, len(items) - 1, count)
    selected = [items[int(round(index))] for index in indices]
    return list(dict.fromkeys(selected))


def selection_plan(
    pairs: dict[str, list[tuple[str, str]]],
    n_fit: int,
    n_tune: int,
    n_val: int,
    seed: int = 42,
) -> dict[str, list[tuple[str, str]]]:
    train_pairs = pairs["training"]
    val_pairs = pairs["validation"]
    train_merged = sorted(merged for merged, _ in train_pairs)
    train_mask = dict(train_pairs)
    val_merged = sorted(merged for merged, _ in val_pairs)
    val_mask = dict(val_pairs)

    train_pick = evenly_spaced(train_merged, n_fit + n_tune)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_pick))
    shuffled = [train_pick[int(i)] for i in order]
    fit = [(name, train_mask[name]) for name in shuffled[:n_fit]]
    tune = [(name, train_mask[name]) for name in shuffled[n_fit:]]
    val = [(name, val_mask[name]) for name in evenly_spaced(val_merged, n_val)]
    return {"fit": fit, "tune": tune, "val": val}


def read_chip(image_bytes: bytes, mask_bytes: bytes, size: int) -> tuple[np.ndarray, np.ndarray]:
    raw_image = tifffile.imread(io.BytesIO(image_bytes))
    if raw_image.ndim != 3:
        raise ValueError(f"unexpected image shape {raw_image.shape}")
    if raw_image.shape[-1] != 6 and raw_image.shape[0] == 6:
        raw_image = np.transpose(raw_image, (1, 2, 0))
    if raw_image.shape[-1] != 6:
        raise ValueError(f"unexpected image band layout {raw_image.shape}")
    if raw_image.shape[0] != RAW_CHIP_SIZE or raw_image.shape[1] != RAW_CHIP_SIZE:
        raise ValueError(f"unexpected raw chip spatial shape {raw_image.shape}")

    raw_mask = tifffile.imread(io.BytesIO(mask_bytes))
    raw_mask = np.squeeze(raw_mask)
    if raw_mask.shape != (RAW_CHIP_SIZE, RAW_CHIP_SIZE):
        raise ValueError(f"unexpected mask shape {raw_mask.shape}")
    # Masks are {-1, 0, 1}. Some mirror copies encode missing as 255.
    mask_values = raw_mask.astype(np.int16, copy=True)
    mask_values[mask_values == 255] = MISSING
    unexpected = set(np.unique(mask_values).tolist()) - {-1, 0, 1}
    if unexpected:
        raise ValueError(f"unexpected mask values {sorted(unexpected)}")
    if raw_mask.dtype.kind == "f":
        if not np.allclose(raw_mask, np.rint(raw_mask)):
            raise ValueError("mask contains non-integer values")
        mask_values = np.rint(raw_mask).astype(np.int16)

    image = raw_image.astype(np.float32)
    image[~np.isfinite(image)] = 0.0
    positive = image[image > 0]
    if positive.size:
        high = float(np.percentile(positive, 99.5))
        if image.min() < 0.0:
            image = np.maximum(image, 0.0)
        if high > 1.5:
            image = image / 10000.0
    image = np.clip(image, 0.0, 1.0)

    resized_bands = []
    for band in range(6):
        channel = Image.fromarray(np.ascontiguousarray(image[..., band], dtype=np.float32))
        channel = channel.resize((size, size), resample=Image.Resampling.BILINEAR)
        resized_bands.append(np.asarray(channel, dtype=np.float32))
    resized = np.clip(np.stack(resized_bands, axis=-1), 0.0, 1.0)
    image_uint8 = np.round(resized * 255.0).astype(np.uint8)

    encoded_mask = np.zeros(raw_mask.shape, dtype=np.uint8)
    encoded_mask[mask_values == 0] = 1
    encoded_mask[mask_values == 1] = 2
    mask_image = Image.fromarray(encoded_mask).resize(
        (size, size), resample=Image.Resampling.NEAREST
    )
    resized_mask = np.asarray(mask_image)
    mask_int8 = np.where(resized_mask == 2, 1, np.where(resized_mask == 1, 0, -1)).astype(np.int8)
    return image_uint8, mask_int8


def process_archive(
    archive: Path,
    out_path: Path,
    manifest_path: Path,
    n_fit: int,
    n_tune: int,
    n_val: int,
    size: int,
    seed: int,
) -> dict:
    pairs, split_stats = discover_pairs(archive)
    plan = selection_plan(pairs, n_fit, n_tune, n_val, seed=seed)
    requested: dict[str, tuple[str, int]] = {}
    for split, entries in plan.items():
        for index, (merged, _mask) in enumerate(entries):
            requested[merged] = (split, index)
    mask_lookup = {mask: merged for entries in plan.values() for merged, mask in entries}

    total_selected = len(requested)
    images: dict[str, np.ndarray] = {
        split: np.zeros((len(entries), size, size, 6), dtype=np.uint8)
        for split, entries in plan.items()
    }
    masks: dict[str, np.ndarray] = {
        split: np.full((len(entries), size, size), -1, dtype=np.int8)
        for split, entries in plan.items()
    }
    names: dict[str, list[str]] = {split: [""] * len(entries) for split, entries in plan.items()}
    pending_images: dict[str, bytes] = {}
    pending_masks: dict[str, bytes] = {}
    found = 0

    def store_pair(merged_name: str) -> None:
        nonlocal found
        split, index = requested[merged_name]
        image, mask = read_chip(
            pending_images.pop(merged_name), pending_masks.pop(merged_name), size
        )
        images[split][index] = image
        masks[split][index] = mask
        names[split][index] = Path(merged_name).name
        found += 1
        if found % 24 == 0 or found == total_selected:
            print(f"  processed {found}/{total_selected} chips")

    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.name in requested:
                handle = tar.extractfile(member)
                if handle is None:
                    raise RuntimeError(f"could not read tar member {member.name}")
                pending_images[member.name] = handle.read()
            elif member.name in mask_lookup:
                handle = tar.extractfile(member)
                if handle is None:
                    raise RuntimeError(f"could not read tar member {member.name}")
                pending_masks[mask_lookup[member.name]] = handle.read()
            else:
                continue
            for ready in list(pending_images.keys()):
                if ready in pending_masks:
                    store_pair(ready)
    missing = [
        (split, index)
        for split, entries in plan.items()
        for index in range(len(entries))
        if not names[split][index]
    ]
    if missing:
        raise RuntimeError(f"archive did not yield {len(missing)} selected chips")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for split in ("fit", "tune", "val"):
        arrays[f"{split}_images"] = images[split]
        arrays[f"{split}_masks"] = masks[split]
        arrays[f"{split}_names"] = np.asarray(names[split], dtype=str)
    np.savez_compressed(out_path, **arrays)

    def burn_fraction(mask_array: np.ndarray) -> float:
        valid = mask_array != MISSING
        return float(np.sum((mask_array == 1) & valid) / max(1, int(valid.sum())))

    def valid_fraction(mask_array: np.ndarray) -> float:
        return float(np.mean(mask_array != MISSING))

    manifest = {
        "dataset": "HLS Burn Scars (IBM/NASA Geospatial)",
        "source_url": DATASET_URL,
        "homepage": "https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars",
        "doi": DATASET_DOI,
        "license": DATASET_LICENSE,
        "attribution": "Phillips, Roy, Ankur & Ramachandran (2023), HLS Foundation Burnscars Dataset; NASA HLS; MTBS.",
        "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "raw_archive": {
            "filename": archive.name,
            "bytes": archive.stat().st_size,
            "sha256": sha256_file(archive),
            "expected_bytes": EXPECTED_TAR_BYTES,
            "expected_sha256": EXPECTED_SHA256,
        },
        "archive_split_counts": split_stats,
        "selection": {
            "protocol": "deterministic evenly spaced sorted filenames + seeded permutation of training picks",
            "seed": seed,
            "fit_scenes": n_fit,
            "tune_scenes": n_tune,
            "val_scenes": n_val,
            "chip_size": size,
            "raw_chip_size": RAW_CHIP_SIZE,
            "fit_names": names["fit"],
            "tune_names": names["tune"],
            "val_names": names["val"],
        },
        "processing": {
            "bands": list(BANDS),
            "band_order_note": BAND_ORDER_NOTE,
            "reflectance_storage": "uint8, raw reflectance clipped [0,1] then *255, bilinear resize",
            "mask_storage": "int8, -1 missing, 0 unburned, 1 burn, nearest-neighbor resize",
            "source_mask_values": "-1 missing, 0 unburned, 1 burn",
        },
        "processed": {
            "path": "data/processed/hls_subset.npz",
            "bytes": out_path.stat().st_size,
            "sha256": sha256_file(out_path),
            "fit_scenes": n_fit,
            "tune_scenes": n_tune,
            "val_scenes": n_val,
            "burn_pixel_fraction": {
                split: burn_fraction(masks[split]) for split in ("fit", "tune", "val")
            },
            "valid_pixel_fraction": {
                split: valid_fraction(masks[split]) for split in ("fit", "tune", "val")
            },
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/hls_subset.npz"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.json"))
    parser.add_argument("--fit-scenes", type=int, default=120)
    parser.add_argument("--tune-scenes", type=int, default=24)
    parser.add_argument("--val-scenes", type=int, default=48)
    parser.add_argument("--size", type=int, default=CHIP_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    archive = ensure_archive(args.raw_dir)
    digest = sha256_file(archive)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"archive SHA-256 mismatch: {digest} != {EXPECTED_SHA256}")
    started = time.time()
    manifest = process_archive(
        archive=archive,
        out_path=args.out,
        manifest_path=args.manifest,
        n_fit=args.fit_scenes,
        n_tune=args.tune_scenes,
        n_val=args.val_scenes,
        size=args.size,
        seed=args.seed,
    )
    elapsed = time.time() - started
    print(f"Wrote {args.out} in {elapsed:.1f}s")
    print(json.dumps(manifest["processed"], indent=2))


if __name__ == "__main__":
    main()
