# Evaluation Protocol — Ember Burn-Scar Lab

**Version:** 0.1.0 · **Built:** 2026-12-25

## 1. Research question

Can a model segment a burn scar from a single post-fire six-band HLS chip better than a transparent spectral index, and how do the gains distribute across scenes rather than only across pooled pixels? The benchmark compares a tuned NBR threshold, a pixel HistGradientBoosting classifier and a compact U-Net on identical held-out validation pixels.

## 2. Split and leakage controls

The public HLS Burn Scars dataset defines 540 official training and 264 official validation scenes. From the deterministic 192-scene subset ([data card](data_card.md)):

- **Fit (120 scenes):** official training scenes used only to fit pixel HGB and the U-Net (including normalization statistics and augmentation).
- **Tune (24 scenes):** disjoint official training scenes used only to select thresholds and the U-Net checkpoint. Tune labels are available to the pipeline by design; they are not validation scenes.
- **Validation (48 scenes):** official validation scenes held out from all fitting, early stopping, threshold search, checkpoint selection and feature selection. Scored once after all choices were frozen.

No validation scene ever enters a gradient update, model selection or threshold search. The Streamlit Scene explorer computes live metrics on one validation scene when the user moves the U-Net threshold slider; those live numbers are interactive diagnostics, not the frozen benchmark table. The saved benchmark always uses the threshold chosen on tune.

Why a separate tune split? Using validation labels to pick the threshold or best epoch would leak the test ruler. Splitting the official training portion into fit/tune preserves an untouched official validation set without downloading extra data.

## 3. Models and selection rules

| Model | Fitting | Tunable decisions | Search grid | Selected on tune |
|---|---|---|---|---|
| NBR threshold | None | threshold | −0.75 to 0.45, 241 points (step 0.005) | **-0.16** |
| Pixel HGB | 110,000 balanced fit pixels (55,000 burn + 55,000 unburned) | probability threshold | 0.05 to 0.95, 91 points (step 0.01) | **0.86** |
| Compact U-Net | 24 epochs on 120 fit scenes, flips + rotations, 0.5 BCE + 0.5 soft Dice | best epoch; decision threshold | epoch checkpoint at 0.50 cutoff; threshold 0.10 to 0.90, 81 points (step 0.01) | epoch **21**; threshold **0.47** |

- **NBR/HGB thresholds** maximize tune-split pooled pixel IoU. Ties keep the first threshold encountered (deterministic grid).
- **U-Net checkpoint** is the epoch maximizing tune-split pooled micro Dice at a fixed 0.50 cutoff. After reloading that epoch, the decision threshold is chosen by tune-split pooled pixel IoU. The U-Net's best-epoch rerun and threshold search never inspect validation.
- **Seed** is 42 for subset selection, pixel sampling, torch initialization, batch order and augmentation. No seed sweep was run.
- **Runtime:** CPU only. HGB fit 1.7 s; U-Net training 215.0 s over 24 epochs (8.2 s/epoch mean). App inference timing was not benchmarked.

## 4. Metric definitions and denominator conventions

For burn as the positive class, with `valid = (mask != -1)`:

- `IoU = TP / (TP + FP + FN)`
- `Dice = 2TP / (2TP + FP + FN)`
- `Precision = TP / (TP + FP)`; `Recall = TP / (TP + FN)`
- `Pixel accuracy = (TP + TN) / valid pixels`

**Pooled/micro pixel metrics** sum TP, FP, FN and TN over all valid pixels in all 48 validation scenes; large burn scars therefore carry more weight. **Per-scene metrics** compute IoU inside each scene, then report the unweighted mean and median across 48 scenes so one huge scene cannot dominate. Missing-mask pixels are excluded from every count and metric. For a scene with no predicted or true positives, IoU is defined as 0; counts still appear in `scenes` rows of `results.json`.

All split burn shares in the report tables use all stored chip pixels as denominator; per-scene burn fraction and pixel metrics use valid pixels only. The two differ slightly because about 0.2% of validation pixels are missing. See [data card](data_card.md) for both denominators.

## 5. Measured results and verification

### Validation (48 held-out scenes, 784,363 valid pixels)

| Model | Thr. | TP | FP | FN | Pixel IoU | Dice | Precision | Recall | Pixel acc. | Mean scene IoU | Median scene IoU | Zero-IoU scenes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NBR threshold | -0.16 | 77,506 | 5,024 | 56,327 | 0.558 | 0.716 | 0.939 | 0.579 | 0.922 | 0.322 | 0.194 | 12 / 48 |
| Pixel HGB | 0.86 | 104,231 | 6,961 | 29,602 | 0.740 | 0.851 | 0.937 | 0.779 | 0.953 | 0.464 | 0.439 | 3 / 48 |
| Compact U-Net | 0.47 | 111,213 | 10,719 | 22,620 | **0.769** | **0.870** | 0.912 | **0.831** | **0.957** | **0.536** | **0.687** | 8 / 48 |

The U-Net at a plain 0.50 cutoff scores pixel IoU 0.768 (Dice 0.869, mean scene IoU 0.532); the tuned 0.47 threshold adds 0.0009 IoU, so calibration/threshold sensitivity is modest. HGB trails the U-Net by 0.029 pooled pixel IoU and 0.072 mean scene IoU.

### Tune-split context

The 24 tune scenes have 391,389 valid pixels and a smaller burn share (9.43% of stored pixels; 9.47% of valid) than validation (17.06% of valid). At selected thresholds tune IoU / Dice are: NBR 0.522 / 0.686; HGB 0.503 / 0.669; U-Net 0.653 / 0.790. Tune scores are not interchangeable with validation scores and are not used to claim generalization.

### Failure slices

- 15 / 48 validation scenes have U-Net IoU below 0.30; 8 / 48 are complete misses (IoU 0.0).
- All 8 zero-IoU scenes have per-scene burn fraction below 8%. Among the 31 scenes below 8% burn, 8 score zero (mean IoU 0.397 for that slice); the 17 scenes at or above 8% burn average 0.789 scene IoU.
- NBR misses 12 / 48 scenes completely and falls below 0.30 in 27 / 48; HGB misses 3 / 48 and falls below 0.30 in 21 / 48.

## 6. What was not evaluated

- **No statistical uncertainty.** One seed, one deterministic split, no bootstrap confidence intervals, no repeated seeds and no leave-one-region-out or scene-cluster cross-validation. Differences such as U-Net vs HGB (+0.029 pooled IoU) should be treated as descriptive, not statistically significant claims.
- **No random-negative evaluation.** All chips are curated around known burn scars; false-positive rates on unburned landscapes were not measured.
- **No external dataset or geographic transfer.** Generalization to other sensors, regions, seasons or pre/post-fire pairs is untested.
- **No Prithvi evaluation.** The 1.2 GB upstream checkpoint was neither bundled nor run; `PRITHVI_EXECUTION_STATUS = "not_executed_in_cpu_build"` and `metrics_claimed: false` in `results.json`. Only preprocessing/config parity is unit-tested.
- **No field or analyst study.** No downstream productivity, field-perimeter accuracy or cost impact was measured.

## 7. Reproducibility and commands

```powershell
uv run python scripts/train_models.py   # refits all three models + rewrites results.json (CPU, ~3.6 min)
uv run python scripts/build_report.py   # regenerates the PDF brief from results.json
uv run python scripts/capture_app.py    # captures the four live app views
uv run pytest -q                         # includes metric identities, artifact hashes, app and PDF checks
```

Tests verify that every `val` metric in `results.json` equals `TP/(TP+FP+FN)`, `2TP/(2TP+FP+FN)`, `TP/(TP+FP)` and `TP/(TP+FN)`, that per-scene row counts equal 48, that threshold ranges are valid, that SAVED artifacts reproduce shapes/probabilities, that the PDF contains the measured 0.769 U-Net IoU, and that screenshots are real non-blank captures. Raw data rebuild is optional and documented in the [data card](data_card.md).

## 8. Recommended next evaluation steps

1. Evaluate on unburned-only and stratified negative chips to quantify false alarms.
2. Add scene-cluster or region-level cross-validation and multiple seeds; report confidence intervals for model differences.
3. Test at native 512 px or 256 px and on more than 192 scenes.
4. Add pre-fire imagery and per-scene geographic metadata to separate true burn scars from other low-NBR surfaces.
5. Only after those steps, compare a fine-tuned Prithvi-100M checkpoint on GPU using the bridge in `src/wildfire_scar_mapping/prithvi.py` — with no claims until measured.
