# Data Card — HLS Burn Scars (Ember 192-scene subset)

**Version:** 0.1.0 · **Built:** 2026-12-25 · **Maintainer:** Wildfire Scar Mapping Team

## 1. Dataset identity

| Field | Value |
|---|---|
| Dataset | **HLS Burn Scars** (IBM/NASA Geospatial) |
| Homepage | <https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars> |
| DOI | [10.57967/hf/0956](https://doi.org/10.57967/hf/0956) |
| Imagery license | **CC-BY-4.0** (dataset imagery and masks; code in this repo is MIT) |
| Source imagery | NASA Harmonized Landsat–Sentinel (HLS), six bands: Blue, Green, Red, NIR, SWIR1, SWIR2 (HLS B02, B03, B04, B8A, B11, B12) |
| Labels | Burn-scar masks from MTBS perimeters as distributed in the HLS Burn Scars dataset |
| Attribution | Phillips, Roy, Ankur & Ramachandran (2023), *HLS Foundation Burnscars Dataset* |
| Public dataset size | 804 curated 512×512 scenes: 540 official training, 264 official validation |
| Task | Binary pixel segmentation: `1` burn, `0` unburned, `-1` missing/ignore |

The dataset is public satellite imagery and masks; it contains no personal data or account-level records. Attribution and CC-BY-4.0 terms apply to the imagery and masks even though this repository's code is MIT-licensed.

## 2. Committed artifacts and checksums

The 2.65 GB raw archive is deliberately **not committed**. `scripts/download_data.py` streams the archive and rebuilds the compact processed snapshot; the committed snapshot is sufficient for the Streamlit app, tests and metric verification.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Raw `hls_burn_scars.tar.gz` (gitignored, not shipped) | 2,645,552,531 | `4e6f99a75cb2c500547b20662a15cbd531dc421376f815e91846ea542798e8e6` |
| `data/processed/hls_subset.npz` (committed) | 10,385,194 | `9eeafbbe99c3fc0aaab18e7e9c7a69706463d350341b72a84ec0ab593cfc41d0` |
| `data/processed/manifest.json` (committed) | — | records both checksums, retrieval metadata and selection lists |

Raw archive retrieved 2026-12-25 from the Hugging Face dataset URL recorded in `manifest.json`. `scripts/download_data.py` verifies the expected archive byte count and SHA-256 before processing and aborts on mismatch.

## 3. Deterministic subset construction

The 804-scene archive contains filename-paired `*_merged.tif` image chips, `*_mask.tif` masks and `*_B02.tif`-style single-band files. `scripts/download_data.py` selects only merged/mask pairs:

1. Sort the 540 official training filenames and take **144 evenly spaced** names (`np.linspace` over sorted indices).
2. Apply a seeded permutation (`numpy.random.default_rng(42)`): the first **120** become `fit`, the remaining **24** become `tune`. Both come from the official training split, so tune labels are legally available for model selection without touching official validation.
3. Sort the 264 official validation filenames and take **48 evenly spaced** names as `val`.
4. Resize every selected 512×512 chip to **128×128**: six bands clipped to [0, 1], bilinear resized, stored as `uint8` (`round(reflectance × 255)`); masks are nearest-neighbor resized and stored as `int8` with `-1`, `0`, `1`. Source `255` mask values (seen in some mirrors) are normalized to `-1` missing.

Selection is deterministic and filename-based, not a random sample of the full 804 scenes. The exact filename lists are stored under `selection` in `manifest.json`.

## 4. Subset composition (all figures measured from committed arrays)

| Split | Scenes | Total stored pixels | Valid pixels | Missing pixels | Burn pixels | Burn share of stored pixels | Burn share of valid pixels | Valid share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fit (official training) | 120 | 1,966,080 | 1,962,665 | 3,415 | 251,727 | 12.80% | 12.83% | 99.83% |
| Tune (official training) | 24 | 393,216 | 391,389 | 1,827 | 37,061 | 9.43% | 9.47% | 99.54% |
| Validation (official validation) | 48 | 786,432 | 784,363 | 2,069 | 133,833 | 17.02% | 17.06% | 99.74% |

`data/processed/results.json` records split burn/valid shares as fractions of **all stored chip pixels**; `manifest.json` records burn share among valid pixels. The two denominators differ slightly because valid share is below 100%. Per-scene burn fraction in `results.json` uses valid pixels within each scene.

## 5. Known limitations and bias

- **Curated positives.** Chips were curated around known burn scars; random unburned-only landscapes are not represented, so false-alarm rates on arbitrary non-burn scenes are unknown.
- **Downsampling.** 512→128 px rescaling blurs small, fragmented and low-contrast scars. This is a deliberate CPU-training trade-off, not native resolution performance.
- **Partial coverage.** Only 192 of 804 scenes are processed, and 120/24 split of selected training scenes plus 48 validation scenes is far smaller than the source. One split and one training seed are used.
- **Temporal and geographic coverage.** A single post-fire HLS chip is used per scene; no pre-fire image, weather, terrain or thermal layer is included. Scene-level metadata from the upstream dataset is not redistributed in the NPZ beyond filenames.
- **Split shift.** The 24 tune scenes have less burn (9.43% of stored pixels) than the 48 validation scenes (17.02%), and tune-split metric values differ accordingly. Do not treat tune and validation scores as directly interchangeable.
- **Not for operational decisions.** The subset supports a reproducible research prototype, not emergency, insurance, regulatory or safety use.

## 6. Reproducing and changing the snapshot

```powershell
# Streams the 2.65 GB raw archive, verifies checksums and rebuilds NPZ + manifest
uv run python scripts/download_data.py
uv run python scripts/train_models.py
```

Changing selection counts, seed, chip size or preprocessing changes `hls_subset.npz`, `manifest.json`, model artifacts and results. After any such change, regenerate all outputs, update this card and the evaluation docs, and rerun `uv run pytest -q` (artifact tests check hashes/schema) plus `uv run python scripts/build_report.py` and `uv run python scripts/capture_app.py`.

## 7. Related files

- [`manifest.json`](../data/processed/manifest.json) — machine-readable provenance.
- [`results.json`](../data/processed/results.json) — measured metrics and per-scene rows.
- [`docs/model_card.md`](model_card.md) · [`docs/evaluation_protocol.md`](evaluation_protocol.md)
- [HLS Burn Scars dataset](https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars) · DOI [10.57967/hf/0956](https://doi.org/10.57967/hf/0956)
