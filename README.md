# Ember: HLS Burn Scar Mapping

[![CI](https://github.com/sashwattrital01-lgtm/wildfire-scar-mapping/actions/workflows/ci.yml/badge.svg)](https://github.com/sashwattrital01-lgtm/wildfire-scar-mapping/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC-BY-4.0](https://img.shields.io/badge/data-CC--BY--4.0-green.svg)](docs/data_card.md)

**Ember is a reproducible burn-scar segmentation lab on real NASA/IBM Harmonized Landsat–Sentinel (HLS) imagery.** It benchmarks three increasingly expressive models on the same held-out validation scenes: a tuned Normalized Burn Ratio (NBR) spectral threshold, a pixel HistGradientBoosting classifier, and a compact six-band U-Net. On **48 held-out official validation scenes**, the compact U-Net reaches **0.769 pixel IoU** and **0.870 Dice**, ahead of the pixel HGB baseline (**0.740** IoU) and the tuned NBR threshold (**0.558** IoU). The result is deliberately reported with its limits: the gap over HGB is modest, and small scars remain the hard failure mode.

> **Research prototype — not an operational fire or emergency decision system.** All numbers below are measured from the committed artifacts in [`data/processed/results.json`](data/processed/results.json) and reproducible with `scripts/train_models.py`.

![Ember Streamlit cockpit overview](docs/assets/dashboard.png)

## Compare individual scars

The overview ranks the 48 validation scenes by model disagreement. Change the reference model, inspect near-infrared or true color imagery, or isolate scars covering less than 8% of valid pixels. Each scene shows the original chip, reference mask and both error maps. Missing pixels stay outside the counts. Download the U-Net mask as an unreferenced 128 × 128 PNG (0 clear, 1 burned, 255 missing) and the full comparison as CSV.

At each cutoff, Ember computes the **mean paired difference in scene IoU** and a percentile interval from 3,000 bootstrap draws of whole scenes with replacement. This gives each scene equal weight. The interval assumes independent scenes, which geographic clustering may violate. Comparisons made after adjusting a threshold on validation are exploratory.

## Measured results (held-out validation)

Dataset: **HLS Burn Scars** (IBM/NASA Geospatial; Phillips et al., 2023; DOI [10.57967/hf/0956](https://doi.org/10.57967/hf/0956); imagery license **CC-BY-4.0**). The public dataset contains 804 curated 512×512 scenes (official split: 540 training, 264 validation). This project commits a deterministic **192-scene** subset: **120** fit scenes and **24** tune scenes from the official training split, plus **48** official validation scenes. The validation labels never enter fitting, checkpoint selection or threshold tuning.

| Model | Threshold | Pixel IoU | Dice | Precision | Recall | Pixel accuracy | Mean scene IoU | Median scene IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NBR threshold (tuned) | -0.16 | 0.558 | 0.716 | 0.939 | 0.579 | 0.922 | 0.322 | 0.194 |
| Pixel HistGradientBoosting | 0.86 | 0.740 | 0.851 | 0.937 | 0.779 | 0.953 | 0.464 | 0.439 |
| **Compact U-Net (6-band)** | **0.47** | **0.769** | **0.870** | **0.912** | **0.831** | **0.957** | **0.536** | **0.687** |

All three models are scored on the same **48 validation scenes** (784,363 valid pixels; 17.06% burn among valid pixels). Missing-mask pixels (`-1`) are excluded from every metric. Pixel IoU pools valid pixels; scene IoU gives each scene one vote. All thresholds and the U-Net checkpoint were chosen on the 24-scene tune split; validation was used only for the final report.

### Where the models struggle

- **The U-Net's edge over pixel HGB is 0.029 pooled-pixel IoU.** It is justified by better per-scene reliability (mean scene IoU 0.536 vs 0.464; median 0.687 vs 0.439), not by a dramatic pixel-level leap.
- **Small scars are the failure mode.** The U-Net misses **8 of 48** validation scenes completely (IoU 0.0), and **15 of 48** fall below 0.30 IoU. All 8 zero-IoU scenes have burn fraction below 8%. Among the 31 scenes below 8% burn, 8 score zero; the 17 scenes at or above 8% burn average 0.789 scene IoU.
- **NBR remains a serious cheap baseline** at 0.558 pixel IoU, but its mean scene IoU is only 0.322 and it misses 12 scenes entirely.
- **Tune-split scores are lower** (NBR 0.522, HGB 0.503, U-Net 0.653 at their selected thresholds) because the 24-scene tune split has less burn (9.4% vs 17.0% of stored pixels). Split difficulty differs, so absolute scores should be read alongside the failure analysis, not as a universal benchmark.
- At a plain 0.50 U-Net cutoff, validation pixel IoU is 0.768; the tuned 0.47 threshold adds only 0.0009 IoU.

## What is inside

| Area | Details |
|---|---|
| **Models** | Tuned NBR threshold; HistGradientBoosting on 11 spectral features (6 bands + NBR, NDVI, NDMI, BSI, NBR2); compact 1,085,329-parameter U-Net (base 24 channels, 3 pooling levels, random init). |
| **Training** | Pixel HGB fit on 110,000 balanced fit-split pixels (55,000 burn / 55,000 unburned), 1.7 s on CPU. U-Net trained for 24 epochs on 128 px chips with flips and 90° rotations, BCE + soft Dice loss, 215 s on CPU (best checkpoint at epoch 21 by tune-split Dice at 0.50). One seed (`42`). |
| **App** | Four-view Streamlit cockpit: **Overview**, **Scene explorer**, **Benchmark**, **Method & limits**. The scene explorer changes the U-Net probability threshold live and shows RGB/false-color composites, NBR, probability, truth, prediction and an error map. |
| **Deliverables** | Executive PDF brief, four docs cards, tests, Ruff config, GitHub Actions CI, Dockerfile, `uv.lock`, changelog, `CITATION.cff`. |

Additional cockpit screenshots (captured from the running app, not mockups): [Scene explorer](docs/assets/scene_explorer.png) · [Benchmark](docs/assets/benchmark.png) · [Method & limits](docs/assets/method_limits.png).

## Quickstart

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --python 3.11
uv run streamlit run app.py
```

Open the printed local URL. The app reads committed artifacts only; no network access, API keys or model download are needed.

```powershell
# Verify the repository
uv run ruff check .
uv run ruff format --check .
uv run pytest -q

# Regenerate the PDF brief and app screenshots from committed metrics
uv run python scripts/build_report.py
uv run python scripts/capture_app.py

# Inspect the deliberately unexecuted Prithvi readiness bridge
uv run python scripts/prithvi_notes.py
```

Docker:

```powershell
docker build -t wildfire-scar-mapping:local .
docker run --rm -p 8501:8501 wildfire-scar-mapping:local
```

## Reproduce from raw data

The 2.65 GB raw archive is **not committed**. The compact processed snapshot (`data/processed/hls_subset.npz`, 10,385,194 bytes, SHA-256 `9eeafbbe99c3fc0aaab18e7e9c7a69706463d350341b72a84ec0ab593cfc41d0`) is committed so the app and metrics can be inspected offline.

```powershell
# Optional full rebuild: downloads hls_burn_scars.tar.gz, verifies SHA-256 and rebuilds the 192-scene subset
uv run python scripts/download_data.py

# Refits NBR/HGB/U-Net and rewrites models/* plus data/processed/results.json
uv run python scripts/train_models.py

# Rebuilds reports/wildfire_scar_executive_brief.pdf from results.json
uv run python scripts/build_report.py
```

Provenance: raw archive `hls_burn_scars.tar.gz`, 2,645,552,531 bytes, SHA-256 `4e6f99a75cb2c500547b20662a15cbd531dc421376f815e91846ea542798e8e6`. Full details are in [`data/processed/manifest.json`](data/processed/manifest.json) and [`docs/data_card.md`](docs/data_card.md).

## Prithvi-100M path: not executed

The public `ibm-nasa-geospatial/Prithvi-EO-1.0-100M-burn-scar` checkpoint is 1.2 GB (`1,198,537,753` bytes) and depends on a legacy `geospatial_fm`/MMSegmentation stack. **Prithvi is not executed in this CPU build and no Prithvi metrics are claimed.** The repository includes only an explicit, tested preprocessing/config bridge (`src/wildfire_scar_mapping/prithvi.py`) and a readiness check (`scripts/prithvi_notes.py`) for a future GPU fine-tune. The checkpoint is not bundled.

## Documentation

- [Data card](docs/data_card.md) — source, checksums, deterministic subset, preprocessing and split composition.
- [Model card](docs/model_card.md) — architectures, training recipes, intended use and failure modes.
- [Evaluation protocol](docs/evaluation_protocol.md) — leakage controls, threshold/checkpoint selection and metric definitions.
- [Business case](docs/business_case.md) — decision context, recommended use, evidence gaps and risks.
- [Executive brief (PDF)](reports/wildfire_scar_executive_brief.pdf) — four-page summary generated from `results.json`.
- [Changelog](CHANGELOG.md) · [Citation metadata](CITATION.cff) · [License](LICENSE)

## Limitations

- **Curated positives only.** Chips were selected around known burn scars; false alarms on random unburned landscapes are not measured.
- **Single post-fire chip.** No pre-fire imagery, weather, terrain or thermal data; low-NBR surfaces other than burns cannot always be separated.
- **Resolution and subset size.** Chips were resized from 512 to 128 px and only 192 of the 804 public scenes were used, with one seed and one split. No confidence intervals or folder-level cross-validation are computed. Treat the ranking as a pilot.
- **Not operational.** Do not use for evacuation, insurance, regulatory or safety decisions; expert field review remains in the loop.
- **Prithvi not evaluated.** See the explicit status above; the Prithvi adapter is imported and unit-tested, not benchmarked on validation scenes.

## Attribution and license

Dataset: **HLS Burn Scars** — Phillips, Roy, Ankur & Ramachandran (2023), *HLS Foundation Burnscars Dataset*, DOI [10.57967/hf/0956](https://doi.org/10.57967/hf/0956), licensed **CC-BY-4.0**. Source imagery: NASA Harmonized Landsat–Sentinel (HLS); burn perimeters: MTBS. Dataset imagery and masks remain under CC-BY-4.0; this repository's code is MIT (see [`LICENSE`](LICENSE)). If you use the software, cite it using [`CITATION.cff`](CITATION.cff).
