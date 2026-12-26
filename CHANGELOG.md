# Changelog

## v0.2.0 — 2026-12-26

Compare U-Net masks with HGB or NBR on paired scenes. Inspect differences, isolate small scars, resample whole scenes for uncertainty and export per-scene scores and masks with missing labels.

## v0.1.0 - 2026-12-25

- First public release of **Ember**, a burn-scar segmentation lab on real NASA/IBM HLS imagery.
- Curated 192 real 512x512 HLS scenes from the official HLS Burn Scars dataset (120 fit,
  24 tune, 48 held-out validation), resized to 128 px and committed as a 10.4 MB NPZ snapshot.
- Implemented and evaluated three models on identical held-out pixels:
  - tuned NBR threshold baseline,
  - HistGradientBoosting pixel classifier on 11 spectral features,
  - compact 1,085,329-parameter U-Net (BCE + soft Dice, rotation/flip augmentation).
- Built a four-view Streamlit cockpit (Overview, Scene explorer, Benchmark, Method & limits)
  and captured a real running-app screenshot.
- Added four docs cards, an executive PDF brief, tests, Ruff configuration, GitHub Actions CI
  (lint, format, tests, Docker build) and a Dockerfile.
- Added an explicit, tested Prithvi-100M burn-scar preprocessing/config bridge. The 1.2 GB
  upstream checkpoint was not bundled or fine-tuned; no Prithvi metrics are claimed.
