# Model Card — Ember Burn-Scar Models

**Version:** 0.1.0 · **Built:** 2026-12-25 · **Maintainer:** Wildfire Scar Mapping Team

## 1. Models

Ember benchmarks three deliberately different model classes on identical 128×128, six-band HLS chips. All artifacts are stored in `models/` and all reported numbers come from `data/processed/results.json`.

| Model | How it works | Fit data | Decision rule | Saved artifact |
|---|---|---|---|---|
| **NBR threshold** | Normalized Burn Ratio `(NIR − SWIR2) / (NIR + SWIR2)`; burn if NBR < threshold | No fitting; threshold tuned on 24 tune scenes | Threshold **-0.16** (max tune pixel IoU) | None (deterministic function) |
| **Pixel HistGradientBoosting** | Tabular `HistGradientBoostingClassifier` on 11 features: six reflectance bands + NBR, NDVI, NDMI, BSI, NBR2 | 110,000 balanced fit-split pixels (55,000 burn / 55,000 unburned), seed 42 | Burn if probability ≥ **0.86** (tuned on 24 tune scenes) | `models/pixel_hgb.pkl` (802,875 bytes) |
| **Compact U-Net (6-band)** | Three-level encoder–decoder U-Net, base 24 channels (24→48→96→192 bottleneck), double 3×3 conv + BatchNorm + ReLU blocks, max-pool downsampling, transposed-conv upsampling, skip concatenation, 1×1 logit head | 120 fit scenes, 24 epochs, augmentation, seed 42 | Burn if sigmoid(logit) ≥ **0.47** (tuned on 24 tune scenes) | `models/unet_burn_scar.pt` (4,378,045 bytes) |

The U-Net has **1,085,329 parameters** and is trained from random initialization (no pretrained backbone). Input normalization uses fit-split per-band means/std stored in the checkpoint: means `[0.0544, 0.0797, 0.0976, 0.2128, 0.2409, 0.1781]`, stds `[0.0309, 0.0373, 0.0542, 0.0659, 0.0877, 0.0820]`.

## 2. Training recipe

- **Pixel HGB:** `max_iter=220`, `learning_rate=0.07`, `max_leaf_nodes=31`, `min_samples_leaf=40`, `l2_regularization=1.0`. Fit time measured on CPU: **1.7 s**. It consumes 11 pixel-level tabular features and ignores spatial context beyond those per-pixel features, NBR, NDVI, NDMI, BSI and NBR2 (`BSI = ((SWIR1 + Red) − (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue))`, `NBR2 = (SWIR1 − SWIR2)/(SWIR1 + SWIR2)`). Probabilities are used directly as decision scores; they have not been separately calibrated.
- **Compact U-Net:** AdamW (`lr=1.5e-3`, `weight_decay=1e-4`), cosine annealing over 24 epochs, batch size 8, seed 42. Each batch is augmented with random 90° rotations and horizontal/vertical flips, applied to image and mask together. Loss = 0.5 × masked BCE-with-logits + 0.5 × soft Dice on valid pixels (`mask != -1`). Training used CPU only and took **215.0 s** (mean 8.2 s/epoch). The best checkpoint was epoch **21**, selected by tune-split Dice at a fixed 0.50 cutoff; the 0.47 decision threshold was then chosen by tune-split pixel IoU.
- **NBR baseline:** no fitting. Threshold grid −0.75 to 0.45 in 0.005 steps, selected on tune-split pixel IoU.

Validation scenes (official validation split) were never used for fitting, checkpoint selection or threshold selection. See [evaluation_protocol.md](evaluation_protocol.md) for the full discipline.

## 3. Measured performance

### Held-out validation (48 official validation scenes; 784,363 valid pixels)

| Model | Threshold | Pixel IoU | Dice | Precision | Recall | Pixel accuracy | Mean scene IoU | Median scene IoU | Zero-IoU scenes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NBR threshold | -0.16 | 0.558 | 0.716 | 0.939 | 0.579 | 0.922 | 0.322 | 0.194 | 12 / 48 |
| Pixel HGB | 0.86 | 0.740 | 0.851 | 0.937 | 0.779 | 0.953 | 0.464 | 0.439 | 3 / 48 |
| Compact U-Net | 0.47 | **0.769** | **0.870** | 0.912 | 0.831 | **0.957** | **0.536** | **0.687** | 8 / 48 |

Pixel metrics pool valid validation pixels (micro average). Scene metrics give every scene one vote. At a fixed U-Net threshold of 0.50, validation pixel IoU is 0.768 (Dice 0.869); the tuned 0.47 cutoff adds 0.0009 IoU.

### Tuning split (24 official training scenes; used for model selection)

| Model | Selected threshold | Tune pixel IoU | Tune Dice |
|---|---:|---:|---:|
| NBR threshold | -0.16 | 0.522 | 0.686 |
| Pixel HGB | 0.86 | 0.503 | 0.669 |
| Compact U-Net | 0.47 | 0.653 | 0.790 |

Tune scores are lower in part because those 24 scenes have a smaller burn share (9.43% of stored pixels) than the 48 validation scenes (17.02%). Absolute values therefore reflect both model quality and split difficulty.

## 4. Intended use and out-of-scope use

**Intended use.** A reproducible research prototype and teaching/demo asset for comparing spectral, pixel-classifier and semantic-segmentation baselines on real HLS burn-scar chips. The Streamlit cockpit supports inspection of individual held-out scenes and live threshold sensitivity for the U-Net. `docs/business_case.md` describes a cautious human-in-the-loop triage framing.

**Out-of-scope.** Operational wildfire detection or mapping, evacuation, insurance, regulatory, safety or emergency-response decisions; use on sensors, resolutions, geographies or pre-fire conditions outside the curated dataset; claims about Prithvi performance; any claim that pooled pixel IoU implies reliable small-scar performance.

## 5. Failure modes and evaluation gaps

- **Small/fragmented scars.** The U-Net scores IoU 0.0 on 8 of 48 validation scenes; all 8 have burn fraction below 8%. Of 31 scenes with burn fraction below 8%, 8 are complete misses; the 17 scenes at or above 8% average 0.789 scene IoU. Mean scene IoU (0.536) is much lower than pooled pixel IoU (0.769) because large scars dominate pooled pixels.
- **Weak separation from a cheap baseline.** Pixel HGB trails the U-Net by only 0.029 pixel IoU and fits in 1.7 s versus 215 s for the U-Net. The U-Net's stronger case is per-scene reliability (mean scene IoU 0.536 vs 0.464).
- **Curated positives.** Every scene was selected around a known burn scar; random negative-only chips and broad false-positive testing are absent.
- **Resolution.** 128 px downsample from 512 px blurs boundaries and small scars.
- **Single split/seed.** No confidence intervals, bootstrap or cross-validation are computed; the ranking is a pilot result.
- **No pre-fire or auxiliary context.** One post-fire chip only; low-NBR surfaces other than burns can be confused with scars.
- **Split shift.** Tune and validation burn prevalence differ; absolute validation numbers are not a universal benchmark.
- **Prithvi not evaluated.** No Prithvi metrics exist in this repo. The 1.2 GB `burn_scars_Prithvi_100M.pth` checkpoint (1,198,537,753 bytes) is not bundled or fine-tuned; `wildfire_scar_mapping.prithvi` contains only a tested preprocessing/config bridge and `scripts/prithvi_notes.py` reports readiness. The upstream checkpoint expects a legacy `geospatial_fm`/MMSegmentation stack.

## 6. Ethical, legal and operational notes

- No personal data is used. Dataset imagery and masks are CC-BY-4.0; attribution must accompany redistribution. Code is MIT.
- Do not present outputs as official fire boundaries or use them for safety decisions. Human expert review and field validation are required before any consequential use.
- Avoid deploying on new geographies, sensors or seasons without revalidation, especially for small scars and unburned control scenes.
- Report metrics with their denominator conventions: pooled pixel IoU and per-scene IoU tell different stories here.

## 7. Related files

[Data card](data_card.md) · [Evaluation protocol](evaluation_protocol.md) · [Business case](business_case.md) · [Results JSON](../data/processed/results.json) · [Training script](../scripts/train_models.py) · [Model source](../src/wildfire_scar_mapping/model.py) · [Prithvi bridge](../src/wildfire_scar_mapping/prithvi.py)
