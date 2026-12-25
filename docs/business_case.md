# Business Case — Ember Burn-Scar Triage Prototype

**Version:** 0.1.0 · **Built:** 2026-12-25 · **Status:** research prototype, not an operating service

## 1. Decision context

After a wildfire, recovery teams need rapid first-pass maps of where the fire burned to prioritize field assessments, erosion controls and revegetation. A segmentation model that works from a single post-fire multispectral HLS chip could turn public satellite imagery into a preliminary burn mask before an analyst reviews the perimeter. **Ember tests that narrow question** on real NASA/IBM HLS data; it is not a wildfire detection service and should not drive emergency or safety decisions.

## 2. What the evidence actually supports

Measured on 48 held-out official validation scenes (details in [model card](model_card.md) and [evaluation protocol](evaluation_protocol.md)):

| Model | Validation pixel IoU | Mean scene IoU | Median scene IoU | Fit time on CPU | Practical read |
|---|---:|---:|---:|---:|---|
| NBR threshold (tuned) | 0.558 | 0.322 | 0.194 | none | Cheap interpretable comparator; weak per-scene reliability |
| Pixel HistGradientBoosting | 0.740 | 0.464 | 0.439 | 1.7 s | Strong CPU triage baseline; only 0.029 pixel IoU behind U-Net |
| Compact U-Net | **0.769** | **0.536** | **0.687** | 215.0 s (24 epochs, CPU) | Better per-scene reliability, but misses small scars completely |

**What we can say:** For moderate-to-large burn footprints (at or above 8% of a validation chip; 17 scenes), the U-Net averages 0.789 scene IoU, and mean scene IoU improves from 0.464 (HGB) to 0.536 (U-Net). Pooled pixel IoU reaches 0.769 with 0.870 Dice and 0.957 pixel accuracy.

**What we cannot say:** We did not measure field perimeter accuracy, analyst time savings, deployment cost, latency on production imagery, transfer to other regions/sensors, or false alarms on unburned landscapes. The gain over HGB is small on pooled pixels, and all 8 complete misses occur on the 31 small-scar scenes (burn fraction below 8%). No monetary ROI or labor-hour savings should be inferred from this build.

## 3. Recommended workflow (human-in-the-loop)

1. **Triage with a cheap baseline first.** NBR or pixel HGB screens candidate chips; both require no neural training loop, and HGB fits in 1.7 s on CPU.
2. **Escalate moderate-to-large footprints to the U-Net for a first-pass mask.** Use the tuned 0.47 probability threshold and show the probability heatmap, not only the binary mask.
3. **Flag small or fragmented scars as low confidence.** Do not silently accept outputs for chips with small predicted area, scattered low-confidence positives or large missing-mask regions; route them to an analyst or higher-resolution imagery.
4. **Require analyst review before any field or public action.** Overlays in the Streamlit Scene explorer (truth, prediction, TP/FP/FN error map) make disagreements inspectable.
5. **Do not use for evacuation, insurance, regulatory or safety decisions.** The model is an evaluation pilot.

## 4. Options by setting

| Setting | Recommended option | Why | Guardrail |
|---|---|---|---|
| CPU-only / rapid screening | Pixel HGB (0.740 pixel IoU, 0.464 mean scene IoU) or NBR for a transparent baseline | HGB fits in 1.7 s; 0.029 pixel IoU behind U-Net | Curate a negative-only test set before trusting false-alarm behavior |
| Moderate/large scar in a clear HLS chip | Compact U-Net + analyst review | Best per-scene reliability (mean 0.536, median 0.687) | Confirm perimeter and missing-data coverage |
| Small or fragmented scar (<8% of chip) | Low-confidence flag, escalate | U-Net missed 8 of 31 such scenes completely | Do not auto-accept blank masks |
| Higher-resolution or production goal | Run a funded validation and GPU pilot, including an optional Prithvi fine-tune | Current resolution is 128 px, subset is 192 scenes, Prithvi was not executed | No performance or cost claims until measured |

## 5. Evidence gaps before any pilot investment

- **Negative-scene test:** measure false-positive rate on unburned landscapes and low-NBR surfaces such as water, shadow or bare rock.
- **Region/time hold-out:** test on held-out scenes grouped by geography/season and at native 512 px or 256 px.
- **Multiple seeds and uncertainty:** report confidence intervals and a pre-registered decision threshold.
- **Operational latency:** benchmark inference time and memory for the chosen deployment stack; not measured here.
- **Analyst workflow study:** time review with and without masks, correction rates and small-scar error rates under independent reviewers.
- **Prithvi comparison:** optional GPU fine-tune of the 1.2 GB upstream checkpoint (not bundled; no claims yet). The repo ships only a preprocessing/config bridge and readiness check.

## 6. Risks and mitigations

| Risk | Why it matters | Mitigation in this prototype | Additional evidence needed |
|---|---|---|---|
| Missed small scars | Could understate burned area in small or fragmented fires | Explicit 8/48 zero-IoU disclosure; error overlays; small-scar callout in app/PDF | High-resolution evaluation and dedicated small-scar sampling |
| False confidence from pooled IoU | Large scars hide weak per-scene performance | Reports mean/median scene IoU and full per-scene table alongside 0.769 pooled IoU | Negative-scene false-positive audit |
| Misinterpretation as operational tool | Safety, legal and community impact | Research-prototype labels in README, app, PDF, model card and business case | Governance and expert sign-off before field use |
| Compute/claims inflation | Prithvi and neural models sound authoritative but are heavier | U-Net is 1.08M parameters and CPU-trained in 215 s; Prithvi not executed; no cloud claims | Measured latency/cost study |
| Licensing/attribution | HLS Burn Scars is CC-BY-4.0 | Attribution in README, docs, PDF and `CITATION.cff`; code MIT | Legal review for derivative products |

## 7. Decision recommendation

**Proceed only as a research/evaluation pilot, not as an operational deployment.** The measured results justify including Ember in a portfolio as an honest segmentation study with a working cockpit and reproducible evidence. They do not justify a production fire-monitoring claim, a cost-saving claim or going live without a negative-scene audit, multi-seed uncertainty analysis and analyst review. If a single deployment option must be chosen for a CPU-only pilot, start with pixel HGB plus human review; use the compact U-Net where per-scene reliability on moderate-to-large scars matters. Revisit Prithvi only with GPU resources and a measured head-to-head protocol.

## 8. Related documents

[Data card](data_card.md) · [Model card](model_card.md) · [Evaluation protocol](evaluation_protocol.md) · [Executive brief (PDF)](../reports/wildfire_scar_executive_brief.pdf) · [Results JSON](../data/processed/results.json) · [Cockpit screenshot](assets/dashboard.png)
