"""Streamlit cockpit for HLS burn-scar segmentation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from wildfire_scar_mapping.artifacts import (
    load_pixel_model,
    load_results,
    load_subset,
    load_unet,
    predict_pixel_probabilities,
    predict_unet_probabilities,
)
from wildfire_scar_mapping.constants import MISSING
from wildfire_scar_mapping.metrics import binary_metrics
from wildfire_scar_mapping.prithvi import prithvi_status
from wildfire_scar_mapping.spectral import nbr_is_burned, normalized_burn_ratio
from wildfire_scar_mapping.visuals import (
    composite_rgb,
    error_overlay,
    nbr_scale_range,
    overlay_mask,
    truth_overlay,
)

EMBER = "#ff7a45"
CYAN = "#38c7e8"
GOLD = "#f5c56b"
GREEN = "#79d99a"
TEXT = "#e9eef7"
MUTED = "#9bacc9"
PANEL = "#111a2e"
GRID = "#243250"
MODEL_COLORS = {"nbr_threshold": GOLD, "pixel_hgb": CYAN, "unet": EMBER}
MODEL_LABELS = {
    "nbr_threshold": "NBR threshold",
    "pixel_hgb": "Pixel HGB",
    "unet": "Compact U-Net",
}
MODEL_ORDER = ["nbr_threshold", "pixel_hgb", "unet"]

NBR_COLORSCALE = [
    [0.0, "#2b1410"],
    [0.25, "#8f341f"],
    [0.45, "#ff7a45"],
    [0.60, "#f5d77a"],
    [0.80, "#65c79a"],
    [1.0, "#155e46"],
]
PROB_COLORSCALE = [
    [0.0, "#0a0f1c"],
    [0.25, "#3a1820"],
    [0.50, "#a13d2b"],
    [0.75, "#ff9b62"],
    [1.0, "#ffe2a8"],
]


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root { --ember:#ff7a45; --cyan:#38c7e8; --ink:#0a0f1c; --panel:#111a2e; }
        .stApp {
            background:
                radial-gradient(1100px 520px at 12% -10%, rgba(255,122,69,.13), transparent 60%),
                radial-gradient(900px 500px at 95% 0%, rgba(56,199,232,.09), transparent 55%),
                #0a0f1c;
        }
        .block-container { padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1280px; }
        h1, h2, h3 { letter-spacing: -.02em; }
        .hero-kicker {
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: .74rem; letter-spacing: .18em; text-transform: uppercase;
            color: var(--ember); margin-bottom: .45rem;
        }
        .hero-title { font-size: 2.55rem; line-height: 1.02; font-weight: 700; margin: 0; color: #f3f6fc; }
        .hero-sub { color: #b8c5dd; font-size: 1.02rem; line-height: 1.55; margin-top: .7rem; max-width: 880px; }
        .hero-rule { height: 1px; margin: 1.25rem 0 1.35rem 0;
            background: linear-gradient(90deg, rgba(255,122,69,.75), rgba(56,199,232,.28), transparent); }
        .metric-card {
            background: linear-gradient(160deg, rgba(21,32,55,.95), rgba(13,21,38,.95));
            border: 1px solid rgba(132,155,194,.22); border-radius: 14px;
            padding: 1rem 1.05rem .95rem 1.05rem; min-height: 116px;
            box-shadow: 0 12px 28px rgba(0,0,0,.18);
        }
        .metric-label { color: #9bacc9; font-size: .70rem; letter-spacing: .12em; text-transform: uppercase;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
        .metric-value { color: #f4f7fd; font-size: 1.9rem; font-weight: 700; line-height: 1.2; margin-top: .28rem; }
        .metric-note { color: #8fa3c4; font-size: .78rem; margin-top: .18rem; }
        .metric-card.ember { border-left: 3px solid var(--ember); }
        .metric-card.cyan { border-left: 3px solid var(--cyan); }
        .metric-card.gold { border-left: 3px solid #f5c56b; }
        .metric-card.green { border-left: 3px solid #79d99a; }
        .panel {
            background: rgba(17,26,46,.72); border: 1px solid rgba(132,155,194,.18);
            border-radius: 14px; padding: 1rem 1.1rem; margin-top: .45rem;
        }
        .panel h4 { margin: 0 0 .4rem 0; color: #f0f4fc; font-size: .95rem; letter-spacing: .01em; }
        .panel p, .panel li { color: #b6c4dc; font-size: .9rem; line-height: 1.55; }
        .callout {
            border: 1px solid rgba(255,122,69,.35); background: rgba(255,122,69,.08);
            border-radius: 12px; padding: .9rem 1rem; color: #f2d9cd; font-size: .92rem; line-height: 1.55;
        }
        .callout.cyan { border-color: rgba(56,199,232,.34); background: rgba(56,199,232,.07); color: #cfe7f2; }
        .callout.gold { border-color: rgba(245,197,107,.34); background: rgba(245,197,107,.07); color: #f3e6c4; }
        .small-muted { color: #8296b8; font-size: .78rem; line-height: 1.5; }
        .sidebar-brand { font-size: 1.22rem; font-weight: 700; letter-spacing: -.01em; color: #f5f7fc; }
        .sidebar-kicker { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .66rem;
            letter-spacing: .15em; color: var(--ember); text-transform: uppercase; margin-top: .2rem; }
        .stTabs [data-baseweb="tab-list"] { gap: .35rem; }
        .stTabs [data-baseweb="tab"] { background: rgba(17,26,46,.7); border-radius: 9px; padding: .35rem .75rem; }
        div[data-testid="stMetricValue"] { color: #f4f7fd; }
        .stDataFrame { border: 1px solid rgba(132,155,194,.16); border-radius: 10px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-kicker">{kicker}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-sub">{subtitle}</div>
        <div class="hero-rule"></div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str = "", tone: str = "ember") -> None:
    st.markdown(
        f"""
        <div class="metric-card {tone}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 330, legend: bool = True) -> go.Figure:
    layout: dict = {
        "height": height,
        "margin": dict(l=16, r=16, t=36, b=16),
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": dict(color=TEXT, family="system-ui, -apple-system, Segoe UI, sans-serif", size=12),
        "hoverlabel": dict(bgcolor="#17223a", font_color=TEXT, bordercolor=GRID),
    }
    if legend:
        layout["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=MUTED, size=11),
        )
    else:
        layout["showlegend"] = False
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig


@st.cache_resource(show_spinner="Loading committed HLS artifacts...")
def get_bundle() -> dict:
    subset = load_subset()
    results = load_results()
    unet_model, unet_meta = load_unet()
    pixel_payload = load_pixel_model()
    val_images = subset["val_images"]
    val_masks = subset["val_masks"]
    val_names = [str(name) for name in subset["val_names"]]
    unet_prob = predict_unet_probabilities(
        unet_model,
        val_images,
        np.asarray(unet_meta["norm_mean"], dtype=np.float32),
        np.asarray(unet_meta["norm_std"], dtype=np.float32),
        batch_size=16,
    )
    hgb_prob = predict_pixel_probabilities(pixel_payload, val_images)
    nbr = normalized_burn_ratio(val_images)
    return {
        "subset": subset,
        "results": results,
        "unet_meta": unet_meta,
        "pixel_threshold": float(pixel_payload.get("threshold", 0.5)),
        "val_images": val_images,
        "val_masks": val_masks,
        "val_names": val_names,
        "unet_prob": unet_prob,
        "hgb_prob": hgb_prob,
        "nbr": nbr,
    }


def model_table(results: dict, threshold: float | None = None) -> pd.DataFrame:
    rows = []
    for key in MODEL_ORDER:
        entry = results["models"][key]
        val = entry["val"]
        row = {
            "Model": MODEL_LABELS[key],
            "Threshold": float(threshold)
            if key == "unet" and threshold is not None
            else float(entry["threshold"]),
            "Pixel IoU": float(val["micro_iou"]),
            "Dice": float(val["micro_dice"]),
            "Precision": float(val["precision"]),
            "Recall": float(val["recall"]),
            "Mean scene IoU": float(val["mean_scene_iou"]),
            "Pixel accuracy": float(val["pixel_accuracy"]),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def split_frame(results: dict) -> pd.DataFrame:
    dataset = results["dataset"]
    rows = []
    for split, label in (
        ("fit", "Fit (official train)"),
        ("tune", "Tune (official train)"),
        ("val", "Validation (official val)"),
    ):
        rows.append(
            {
                "Split": label,
                "Scenes": int(dataset[f"{split}_scenes"]),
                "Burn pixels": round(100 * float(dataset[f"{split}_burn_pixel_fraction"]), 2),
                "Valid pixels": round(100 * float(dataset[f"{split}_valid_pixel_fraction"]), 2),
            }
        )
    return pd.DataFrame(rows)


def heatmap_figure(
    values: np.ndarray,
    colorscale: list,
    zmin: float,
    zmax: float,
    caption: str | None = None,
    height: int = 280,
) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=values,
            colorscale=colorscale,
            zmin=float(zmin),
            zmax=float(zmax),
            showscale=False,
            hovertemplate="row %{y}, col %{x}<br>value %{z:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed")
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    if caption:
        fig.update_layout(
            title=dict(text=caption, font=dict(color=MUTED, size=12), x=0, xanchor="left")
        )
    return fig


def render_overview(bundle: dict) -> None:
    results = bundle["results"]
    dataset = results["dataset"]
    models = results["models"]
    unet_val = models["unet"]["val"]
    hgb_val = models["pixel_hgb"]["val"]
    nbr_val = models["nbr_threshold"]["val"]
    gain = unet_val["micro_iou"] - nbr_val["micro_iou"]

    hero(
        "NASA / IBM HLS BURN SCAR SEGMENTATION",
        "Ember",
        "A reproducible burn-scar segmentation lab on real Harmonized Landsat–Sentinel imagery. "
        "Spectral baselines, a pixel gradient-boosting model and a compact U-Net are scored on the "
        "same held-out scenes, with every threshold tuned before validation is touched.",
    )
    cols = st.columns(4)
    with cols[0]:
        metric_card(
            "U-Net pixel IoU",
            f"{unet_val['micro_iou']:.3f}",
            f"{dataset['val_scenes']} held-out validation scenes",
            "ember",
        )
    with cols[1]:
        metric_card(
            "U-Net Dice",
            f"{unet_val['micro_dice']:.3f}",
            f"threshold {models['unet']['threshold']:.2f}, tuned on 24 scenes",
            "cyan",
        )
    with cols[2]:
        metric_card(
            "U-Net gain over NBR", f"{gain:+.3f}", f"NBR IoU {nbr_val['micro_iou']:.3f}", "green"
        )
    with cols[3]:
        metric_card(
            "Burn pixels in validation",
            f"{100 * dataset['val_burn_pixel_fraction']:.1f}%",
            f"{100 * dataset['val_valid_pixel_fraction']:.1f}% of pixels carry a valid mask",
            "gold",
        )

    st.write("")
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown("### Model ladder on identical validation pixels")
        table = model_table(results)
        fig = go.Figure()
        for metric_key, label, color in (
            ("Pixel IoU", "Pixel IoU (burn)", EMBER),
            ("Dice", "Dice (burn)", CYAN),
        ):
            fig.add_bar(
                y=table["Model"],
                x=table[metric_key],
                name=label,
                orientation="h",
                marker_color=color,
                text=[f"{value:.3f}" for value in table[metric_key]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}<br>" + label + " %{x:.3f}<extra></extra>",
            )
        fig.update_layout(
            barmode="group", xaxis_title="score (higher is better)", xaxis_range=[0, 1.08]
        )
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(
            style_fig(fig, height=300), width="stretch", config={"displayModeBar": False}
        )
        st.markdown(
            f"""
            <div class="panel">
              <h4>What the numbers say</h4>
              <p>The compact U-Net leads on burn-scar pixel IoU ({unet_val["micro_iou"]:.3f}), ahead of pixel
              HistGradientBoosting ({hgb_val["micro_iou"]:.3f}) and the tuned NBR threshold
              ({nbr_val["micro_iou"]:.3f}). The honest gap is the point: a spectral index is a strong, cheap
              baseline, and the learned segmenter earns only the improvement it can reproduce on unseen scenes.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("### What decision does this support?")
        st.markdown(
            """
            <div class="panel">
              <h4>Post-fire burn perimeter triage</h4>
              <p>After a wildfire, rapid burn-severity maps help recovery teams prioritise field assessments,
              erosion controls and revegetation. A model that works from a single post-fire multispectral chip
              can turn raw HLS scenes into a first-pass burn mask before an analyst reviews the edge cases.</p>
              <p><b>This is a research prototype.</b> The chips are curated 512 px scenes around known burn
              scars, not a deployable fire-monitoring service. Every claim here is pixel-level and measured on
              the held-out official validation subset.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="callout cyan" style="margin-top:.7rem;">
              <b>Data provenance.</b> {dataset["name"]} (Phillips et al., 2023) ·
              DOI {dataset["doi"]} · imagery license {dataset["license"]} ·
              six HLS bands Blue, Green, Red, NIR, SWIR1, SWIR2.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("### Three validation scenes: best, typical and hardest for the U-Net")
    scene_rows = pd.DataFrame(models["unet"]["scenes"])
    order = scene_rows["micro_iou"].sort_values(ascending=True).index.tolist()
    picks = [order[-1], order[len(order) // 2], order[0]]
    cols = st.columns(3, gap="medium")
    for column, index in zip(cols, picks, strict=True):
        row = models["unet"]["scenes"][index]
        image = bundle["val_images"][index]
        rgb = composite_rgb(image, mode="false", gamma=0.85)
        prediction = bundle["unet_prob"][index] >= float(models["unet"]["threshold"])
        with column:
            st.image(rgb, width="stretch")
            overlay = overlay_mask(rgb, prediction, EMBER, 0.45)
            st.image(overlay, width="stretch")
            st.markdown(
                f"<div class='small-muted'><b>{row['name']}</b><br>"
                f"U-Net IoU {row['micro_iou']:.3f} · true burn {100 * row['burn_fraction']:.1f}% · "
                f"predicted {100 * row['predicted_positive_rate']:.1f}%</div>",
                unsafe_allow_html=True,
            )

    st.markdown(
        f"<div class='small-muted' style='margin-top:1.4rem;'>Data split: "
        f"{dataset['fit_scenes']} fit + {dataset['tune_scenes']} tune official training scenes; "
        f"{dataset['val_scenes']} official validation scenes held out. Chips resized from 512 to "
        f"{dataset['chip_size']} px. Test labels never enter fitting or threshold selection.</div>",
        unsafe_allow_html=True,
    )


def scene_predictions(bundle: dict) -> dict[str, dict]:
    results = bundle["results"]
    unet_threshold = float(results["models"]["unet"]["threshold"])
    nbr_threshold = float(results["models"]["nbr_threshold"]["threshold"])
    hgb_threshold = float(bundle["pixel_threshold"])
    return {
        "nbr_threshold": {
            "prob": bundle["nbr"],
            "threshold": nbr_threshold,
            "prediction": lambda i: nbr_is_burned(bundle["nbr"][i], nbr_threshold),
        },
        "pixel_hgb": {
            "prob": bundle["hgb_prob"],
            "threshold": hgb_threshold,
            "prediction": lambda i: bundle["hgb_prob"][i] >= hgb_threshold,
        },
        "unet": {
            "prob": bundle["unet_prob"],
            "threshold": unet_threshold,
            "prediction": lambda i: bundle["unet_prob"][i] >= unet_threshold,
        },
    }


def render_scene_explorer(bundle: dict) -> None:
    results = bundle["results"]
    names = bundle["val_names"]
    hero(
        "SCENE EXPLORER",
        "Read one burn scar, pixel by pixel",
        "Pick a held-out HLS scene, inspect its spectral signature and compare ground truth with "
        "each model. The threshold slider changes only the U-Net decisions live; saved benchmark "
        "metrics use the thresholded values tuned on the tuning split.",
    )
    scene_scores = np.asarray(
        [float(scene["micro_iou"]) for scene in results["models"]["unet"]["scenes"]]
    )
    median_position = int(np.argsort(scene_scores, kind="stable")[len(scene_scores) // 2])
    default_scene = names[median_position]
    selected_name = st.selectbox(
        "Validation scene",
        names,
        index=names.index(default_scene),
        help="Defaults to the median-IoU validation scene so the first view is representative.",
    )
    index = names.index(selected_name)
    mask = bundle["val_masks"][index]
    valid = mask != MISSING
    truth = mask == 1
    rgb_true = composite_rgb(bundle["val_images"][index], mode="true", gamma=0.85)
    rgb_false = composite_rgb(bundle["val_images"][index], mode="false", gamma=0.85)
    nbr_values = bundle["nbr"][index]

    default_threshold = float(results["models"]["unet"]["threshold"])
    threshold = st.slider(
        "U-Net probability threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(round(default_threshold, 2)),
        step=0.01,
        help="Lower flags more pixels as burned (higher recall, lower precision).",
    )
    unet_prediction = bundle["unet_prob"][index] >= threshold
    live_summary = binary_metrics(truth, unet_prediction, valid)
    nbr_prediction = nbr_is_burned(
        nbr_values, float(results["models"]["nbr_threshold"]["threshold"])
    )
    hgb_prediction = bundle["hgb_prob"][index] >= float(bundle["pixel_threshold"])
    nbr_summary = binary_metrics(truth, nbr_prediction, valid)
    hgb_summary = binary_metrics(truth, hgb_prediction, valid)

    meta_cols = st.columns(4)
    with meta_cols[0]:
        metric_card(
            "True burn fraction",
            f"{100 * float(np.mean(truth[valid])):.1f}%",
            "within valid pixels",
            "gold",
        )
    with meta_cols[1]:
        metric_card(
            "Valid mask pixels",
            f"{100 * float(np.mean(valid)):.1f}%",
            "remaining pixels are missing (-1)",
            "cyan",
        )
    with meta_cols[2]:
        metric_card(
            "U-Net IoU here",
            f"{live_summary['micro_iou']:.3f}",
            f"at threshold {threshold:.2f}",
            "ember",
        )
    with meta_cols[3]:
        metric_card(
            "U-Net Dice here",
            f"{live_summary['micro_dice']:.3f}",
            f"recall {live_summary['recall']:.2f} · precision {live_summary['precision']:.2f}",
            "green",
        )

    st.write("")
    row1 = st.columns(4, gap="small")
    with row1[0]:
        st.markdown("**True-color RGB**")
        st.image(rgb_true, width="stretch")
    with row1[1]:
        st.markdown("**False-color NIR-Red-Green**")
        st.image(rgb_false, width="stretch")
    with row1[2]:
        st.markdown("**NBR (lower = more burned)**")
        lo, hi = nbr_scale_range(nbr_values)
        st.plotly_chart(
            heatmap_figure(nbr_values, NBR_COLORSCALE, lo, hi, None, 252),
            width="stretch",
            config={"displayModeBar": False},
        )
    with row1[3]:
        st.markdown("**U-Net probability**")
        st.plotly_chart(
            heatmap_figure(bundle["unet_prob"][index], PROB_COLORSCALE, 0.0, 1.0, None, 252),
            width="stretch",
            config={"displayModeBar": False},
        )

    st.write("")
    row2 = st.columns(3, gap="medium")
    with row2[0]:
        st.markdown("**Ground truth (ember = burn, grey = missing)**")
        st.image(truth_overlay(rgb_false, mask, 0.5), width="stretch")
    with row2[1]:
        st.markdown(f"**U-Net prediction at {threshold:.2f} (ember = predicted burn)**")
        st.image(overlay_mask(rgb_false, unet_prediction, EMBER, 0.5), width="stretch")
    with row2[2]:
        st.markdown("**Error map: orange = TP, cyan = FP, yellow = FN**")
        st.image(error_overlay(rgb_false, truth, unet_prediction, 0.58), width="stretch")

    st.write("")
    left, right = st.columns([1, 1.05], gap="large")
    with left:
        st.markdown("### This scene across the ladder")
        rows = []
        for key, summary in (
            ("nbr_threshold", nbr_summary),
            ("pixel_hgb", hgb_summary),
            ("unet", live_summary),
        ):
            rows.append(
                {
                    "Model": MODEL_LABELS[key],
                    "IoU": summary["micro_iou"],
                    "Dice": summary["micro_dice"],
                    "Precision": summary["precision"],
                    "Recall": summary["recall"],
                }
            )
        frame = pd.DataFrame(rows)
        st.dataframe(
            frame.style.format(
                {column: "{:.3f}" for column in ("IoU", "Dice", "Precision", "Recall")}
            ),
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            f"<div class='small-muted'>NBR threshold fixed at {results['models']['nbr_threshold']['threshold']:.3f}; "
            f"pixel HGB threshold fixed at {bundle['pixel_threshold']:.2f}; U-Net responds to the slider above. "
            f"Missing-mask pixels are excluded from every metric.</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("### Live threshold sensitivity for this scene")
        thresholds = np.round(np.linspace(0.05, 0.95, 37), 2)
        curve_rows = []
        for value in thresholds:
            summary = binary_metrics(truth, bundle["unet_prob"][index] >= value, valid)
            curve_rows.append(
                {
                    "Threshold": float(value),
                    "IoU": summary["micro_iou"],
                    "Dice": summary["micro_dice"],
                    "Precision": summary["precision"],
                    "Recall": summary["recall"],
                }
            )
        curve = pd.DataFrame(curve_rows)
        fig = go.Figure()
        for column, color in (("IoU", EMBER), ("Precision", CYAN), ("Recall", GREEN)):
            fig.add_scatter(
                x=curve["Threshold"],
                y=curve[column],
                mode="lines",
                name=column,
                line=dict(color=color, width=2.2),
            )
        fig.add_vline(x=threshold, line_dash="dot", line_color=GOLD)
        fig.update_layout(
            xaxis_title="probability threshold", yaxis_title="score", yaxis_range=[0, 1.02]
        )
        st.plotly_chart(
            style_fig(fig, height=280), width="stretch", config={"displayModeBar": False}
        )
        st.markdown(
            "<div class='small-muted'>A single scene can be kind or hostile; use the Benchmark "
            "view for the held-out distribution across all 48 validation scenes.</div>",
            unsafe_allow_html=True,
        )


def render_benchmark(bundle: dict) -> None:
    results = bundle["results"]
    dataset = results["dataset"]
    models = results["models"]
    hero(
        "BENCHMARK",
        "Three models, one held-out ruler",
        "All models are scored on the same 48 official validation scenes with missing pixels masked out. "
        "Thresholds and the U-Net checkpoint were chosen using the tuning split, never validation labels.",
    )
    table = model_table(results)
    st.dataframe(
        table.style.format(
            {
                "Threshold": "{:.2f}",
                "Pixel IoU": "{:.3f}",
                "Dice": "{:.3f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "Mean scene IoU": "{:.3f}",
                "Pixel accuracy": "{:.3f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("### Pixel IoU and Dice")
        fig = go.Figure()
        for metric_key, label, color in (("Pixel IoU", "Pixel IoU", EMBER), ("Dice", "Dice", CYAN)):
            fig.add_bar(
                x=table["Model"],
                y=table[metric_key],
                name=label,
                marker_color=color,
                text=[f"{value:.3f}" for value in table[metric_key]],
                textposition="outside",
                cliponaxis=False,
            )
        fig.update_yaxes(range=[0, 1.12], title="score")
        fig.update_xaxes(title=None)
        st.plotly_chart(
            style_fig(fig, height=330), width="stretch", config={"displayModeBar": False}
        )
    with right:
        st.markdown("### Per-scene IoU distribution")
        frames = []
        for key in MODEL_ORDER:
            scenes = pd.DataFrame(models[key]["scenes"])
            frames.append(
                pd.DataFrame(
                    {
                        "Model": MODEL_LABELS[key],
                        "Scene IoU": scenes["micro_iou"].astype(float),
                        "Scene": scenes["name"],
                    }
                )
            )
        per_scene = pd.concat(frames, ignore_index=True)
        fig = px.box(
            per_scene,
            x="Model",
            y="Scene IoU",
            color="Model",
            points="all",
            color_discrete_map={MODEL_LABELS[key]: MODEL_COLORS[key] for key in MODEL_ORDER},
            category_orders={"Model": [MODEL_LABELS[key] for key in MODEL_ORDER]},
        )
        fig.update_layout(showlegend=False, yaxis_range=[0, 1.02], xaxis_title=None)
        fig.update_traces(marker=dict(size=4, opacity=0.55), line=dict(width=1.5))
        st.plotly_chart(
            style_fig(fig, height=330), width="stretch", config={"displayModeBar": False}
        )

    st.write("")
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown("### U-Net tuning curve (24 tune scenes)")
        curve = pd.DataFrame(models["unet"]["threshold_curve"])
        fig = go.Figure()
        fig.add_scatter(
            x=curve["threshold"],
            y=curve["micro_iou"],
            mode="lines",
            name="Micro IoU",
            line=dict(color=EMBER, width=2.5),
        )
        fig.add_scatter(
            x=curve["threshold"],
            y=curve["precision"],
            mode="lines",
            name="Precision",
            line=dict(color=CYAN, width=1.8, dash="dot"),
        )
        fig.add_scatter(
            x=curve["threshold"],
            y=curve["recall"],
            mode="lines",
            name="Recall",
            line=dict(color=GREEN, width=1.8, dash="dot"),
        )
        fig.add_vline(x=float(models["unet"]["threshold"]), line_color=GOLD, line_dash="dash")
        fig.update_layout(
            xaxis_title="probability threshold", yaxis_title="score", yaxis_range=[0, 1.02]
        )
        st.plotly_chart(
            style_fig(fig, height=315), width="stretch", config={"displayModeBar": False}
        )
        st.markdown(
            f"<div class='small-muted'>Selected threshold {models['unet']['threshold']:.2f} maximises tune-split pixel IoU "
            f"({models['unet']['tune']['micro_iou']:.3f}). The held-out validation result at that threshold is "
            f"{models['unet']['val']['micro_iou']:.3f}; at a plain 0.50 cutoff it is "
            f"{models['unet']['val_at_0_5']['micro_iou']:.3f}.</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("### Burned-area bias per scene")
        unet_scenes = pd.DataFrame(models["unet"]["scenes"])
        fig = px.scatter(
            unet_scenes,
            x="burn_fraction",
            y="predicted_positive_rate",
            color="micro_iou",
            color_continuous_scale=["#2a3856", "#f5c56b", "#ff7a45"],
            hover_name="name",
            hover_data={
                "burn_fraction": ":.3f",
                "predicted_positive_rate": ":.3f",
                "micro_iou": ":.3f",
            },
            labels={
                "burn_fraction": "observed burn fraction",
                "predicted_positive_rate": "U-Net predicted positive rate",
                "micro_iou": "scene IoU",
            },
        )
        upper = float(
            max(unet_scenes["burn_fraction"].max(), unet_scenes["predicted_positive_rate"].max())
            * 1.08
        )
        fig.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=upper,
            y1=upper,
            line=dict(color=MUTED, dash="dash", width=1),
        )
        fig.update_layout(coloraxis_colorbar=dict(title="IoU", thickness=10, len=0.7))
        fig.update_xaxes(range=[0, upper])
        fig.update_yaxes(range=[0, upper])
        st.plotly_chart(
            style_fig(fig, height=315), width="stretch", config={"displayModeBar": False}
        )
        st.markdown(
            "<div class='small-muted'>Points above the diagonal over-predict burn area; below under-predict. "
            "Colour encodes scene IoU.</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.markdown("### Data splits actually used")
        st.dataframe(
            split_frame(results).style.format(
                {"Burn pixels": "{:.2f}%", "Valid pixels": "{:.2f}%"}
            ),
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            f"<div class='small-muted'>Processed snapshot: {dataset['fit_scenes'] + dataset['tune_scenes'] + dataset['val_scenes']} "
            f"scenes at {dataset['chip_size']}×{dataset['chip_size']} px. Official dataset has 804 512×512 scenes "
            "split 2/3 training and 1/3 validation.</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("### Scene leaderboard for the U-Net")
        leader = pd.DataFrame(models["unet"]["scenes"])[
            ["name", "burn_fraction", "micro_iou", "micro_dice", "precision", "recall"]
        ].copy()
        leader.columns = ["Scene", "Burn frac", "IoU", "Dice", "Precision", "Recall"]
        st.dataframe(
            leader.sort_values("IoU", ascending=True).style.format(
                {
                    "Burn frac": "{:.3f}",
                    "IoU": "{:.3f}",
                    "Dice": "{:.3f}",
                    "Precision": "{:.3f}",
                    "Recall": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
            height=310,
        )


def render_method(bundle: dict) -> None:
    results = bundle["results"]
    dataset = results["dataset"]
    unet = results["models"]["unet"]
    status = prithvi_status()
    hero(
        "METHOD & LIMITS",
        "What we measured, and what we did not",
        "A compact, reproducible segmentation study on real HLS chips. The implementation favors "
        "leakage-safe evaluation and plain failure modes over an inflated claim.",
    )
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("### Pipeline")
        st.markdown(
            f"""
            <div class="panel">
              <ol>
                <li><b>Source:</b> {dataset["name"]} archive (804 scenes, 512×512, 6 HLS bands + mask).
                A deterministic subset is processed: {dataset["fit_scenes"]} fit, {dataset["tune_scenes"]} tune
                (both from the official training split) and {dataset["val_scenes"]} from the official validation split.</li>
                <li><b>Preprocess:</b> clip HLS reflectance to [0, 1], resize each band to
                {dataset["chip_size"]}×{dataset["chip_size"]} with bilinear resampling and masks with nearest
                neighbor. Missing mask pixels (-1) are excluded from loss and every metric.</li>
                <li><b>NBR baseline:</b> burn if NBR is below a threshold selected on the tune split.</li>
                <li><b>Pixel baseline:</b> HistGradientBoosting over six bands plus NBR, NDVI, NDMI, BSI and NBR2,
                fit on a balanced sample of fit-split pixels, threshold tuned on the tune split.</li>
                <li><b>Compact U-Net:</b> {unet["parameter_count"]:,} parameters, three downsampling levels,
                {unet["base_channels"]} base channels, trained {unet["epochs"]} epochs from random initialization
                with flip/90° rotation augmentation, BCE + soft Dice loss. Best checkpoint was selected on
                tune-split Dice at 0.50; the decision threshold was then tuned on the same tune split.</li>
                <li><b>Validation:</b> 48 official validation scenes are scored once with the frozen models and
                thresholds. Metrics are pixel-level micro IoU / Dice, with per-scene IoU reported alongside.</li>
              </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Definitions")
        st.latex(
            r"\mathrm{NBR} = \frac{\mathrm{NIR} - \mathrm{SWIR2}}{\mathrm{NIR} + \mathrm{SWIR2}}"
        )
        st.latex(r"\mathrm{IoU} = \frac{TP}{TP + FP + FN}")
        st.latex(r"\mathrm{Dice} = \frac{2\,TP}{2\,TP + FP + FN}")
        st.markdown(
            """
            <div class="callout gold" style="margin-top:.6rem;">
              <b>Metric convention.</b> Pixel micro IoU pools all valid validation pixels. Mean scene IoU
              gives each scene one vote. Both are reported because very large burn masks dominate the micro view.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("### Prithvi path: honest status")
        st.markdown(
            f"""
            <div class="callout">
              <b>Not executed in this CPU build — no Prithvi metrics are claimed.</b><br>
              The upstream <code>{status["repo_id"]}</code> checkpoint
              (<code>{status["checkpoint_filename"]}</code>, {status["expected_bytes"]:,} bytes) was not bundled
              or fine-tuned here. Its published training config depends on a legacy
              <code>geospatial_fm</code>/MMSegmentation stack and a 1.2 GB checkpoint, which is outside this
              lightweight reproducible CPU scope. <code>wildfire_scar_mapping.prithvi</code> mirrors the
              published normalization constants and provides a tested 224×224 preprocessing bridge for a
              future GPU/Prithvi run; <code>scripts/prithvi_notes.py</code> prints the readiness check.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### What could change the conclusion")
        st.markdown(
            """
            <div class="panel">
              <ul>
                <li><b>Single post-fire chip only.</b> No pre-fire scene, weather, terrain, or infrared data.
                The model cannot distinguish a burn scar from another low-NBR surface with certainty.</li>
                <li><b>Curated positive scenes.</b> Every 512 px chip was selected around a known burn scar;
                negative-only landscapes and large cloud/terrain shifts are not represented.</li>
                <li><b>Resolution.</b> Chips were resized from 512 to 128 px for CPU training, which blurs small
                scars and boundaries.</li>
                <li><b>Small subset.</b> 120 fit + 24 tune + 48 validation scenes from the 804-scene dataset.
                One seed and split; run folder-level cross-validation before trusting a precise ranking.</li>
                <li><b>Not operational.</b> This lab should not be used for evacuation, insurance, or
                regulatory decisions. Field review and burn-severity expertise remain in the loop.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Provenance & license")
        st.markdown(
            f"""
            <div class="panel">
              <p><b>Data:</b> {dataset["name"]}, Phillips, Roy, Ankur &amp; Ramachandran (2023),
              DOI {dataset["doi"]}, license {dataset["license"]}.
              Source imagery: NASA Harmonized Landsat–Sentinel (HLS); burn perimeters from MTBS.
              Raw archive is not committed; <code>scripts/download_data.py</code> verifies its SHA-256 and
              rebuilds the committed NPZ snapshot.</p>
              <p><b>Code:</b> MIT. See <code>docs/data_card.md</code>, <code>docs/model_card.md</code>,
              <code>docs/evaluation_protocol.md</code> and <code>docs/business_case.md</code>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='small-muted'>Runtime context: U-Net training took "
            f"{unet['training_seconds']:.1f}s on CPU (mean {unet['epoch_seconds_mean']:.1f}s/epoch, "
            f"best epoch {unet['best_epoch']}). Seed {results['seed']}.</div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="Ember | HLS Burn Scar Lab",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    bundle = get_bundle()
    dataset = bundle["results"]["dataset"]
    with st.sidebar:
        st.markdown(
            "<div class='sidebar-brand'>Ember</div>"
            "<div class='sidebar-kicker'>HLS burn scar lab</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        page = st.radio(
            "Views",
            ["Overview", "Scene explorer", "Benchmark", "Method & limits"],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown(
            f"""
            <div class="small-muted">
              <b>Real data</b><br>
              {dataset["name"]}<br>
              {dataset["fit_scenes"] + dataset["tune_scenes"] + dataset["val_scenes"]} curated scenes ·
              {dataset["chip_size"]} px · 6 HLS bands<br><br>
              <b>Held-out ruler</b><br>
              {dataset["val_scenes"]} official validation scenes<br><br>
              <b>Source license</b><br>
              Imagery {dataset["license"]} · Code MIT
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown(
            "<div class='small-muted'>Research prototype. Not for operational fire or "
            "emergency decisions.</div>",
            unsafe_allow_html=True,
        )

    if page == "Overview":
        render_overview(bundle)
    elif page == "Scene explorer":
        render_scene_explorer(bundle)
    elif page == "Benchmark":
        render_benchmark(bundle)
    else:
        render_method(bundle)


if __name__ == "__main__":
    main()
