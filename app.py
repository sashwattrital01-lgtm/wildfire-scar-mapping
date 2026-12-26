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
from wildfire_scar_mapping.review import compare, diagnostic, mask_png, paired_interval
from wildfire_scar_mapping.spectral import nbr_is_burned, normalized_burn_ratio
from wildfire_scar_mapping.visuals import (
    composite_rgb,
    nbr_scale_range,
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


def hero(kicker: str, title: str, subtitle: str) -> None:
    st.caption(kicker)
    st.subheader(title)
    st.write(subtitle)


def metric_card(label: str, value: str, note: str = "", tone: str = "ember") -> None:
    st.metric(label, value)
    st.caption(note)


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
    st.caption("NASA / IBM HLS BURN SCAR SEGMENTATION")
    names = bundle["val_names"]
    masks = bundle["val_masks"]
    left, mid, right = st.columns([1.15, 1.2, 1.25], vertical_alignment="bottom")
    reference = left.segmented_control(
        "Compare U-Net with",
        ["Pixel HGB", "NBR"],
        default="Pixel HGB",
        required=True,
        key="reference",
        bind="query-params",
    )
    grouping = mid.selectbox(
        "Find a scene",
        [
            "Most disagreement",
            "Small scars",
            "Most missed pixels",
            "Largest U-Net gain",
            "Largest U-Net loss",
            "All scenes",
        ],
        key="sort",
        bind="query-params",
    )
    cut = right.slider(
        "U-Net cutoff",
        0.05,
        0.95,
        float(bundle["results"]["models"]["unet"]["threshold"]),
        0.01,
        key="cutoff",
        bind="query-params",
    )
    baseline_key = "pixel_hgb" if reference == "Pixel HGB" else "nbr_threshold"
    ref_cut = float(bundle["results"]["models"][baseline_key]["threshold"])
    baseline = (
        (bundle["hgb_prob"] >= ref_cut)
        if baseline_key == "pixel_hgb"
        else nbr_is_burned(bundle["nbr"], ref_cut)
    )
    pred = bundle["unet_prob"] >= cut
    audit = compare(masks, pred, baseline, names)
    if grouping == "Small scars":
        audit = audit[audit.burn_fraction < 0.08]
    order = {
        "Most disagreement": "disagree",
        "Most missed pixels": "missed",
        "Largest U-Net gain": "delta",
        "Largest U-Net loss": "delta",
        "Small scars": "missed",
        "All scenes": "scene",
    }
    audit = audit.sort_values(
        order[grouping], ascending=grouping in ("Largest U-Net loss", "All scenes"), kind="stable"
    )
    if audit.empty:
        st.info("This selection has no valid scenes.")
        return
    choices = audit.scene.tolist()
    scene_field, mode_field = st.columns([1.65, 1], vertical_alignment="bottom")
    name = scene_field.selectbox(
        "Validation scene",
        choices,
        key="scene",
        bind="query-params",
        format_func=lambda n: (
            f"{names.index(n) + 1:02d}   /   {n.removeprefix('subsetted_512x512_HLS.').removesuffix('_merged.tif')}"
        ),
    )
    mode = mode_field.segmented_control(
        "Backdrop", ["False color", "True color"], default="False color", key="mode", required=True
    )
    st.session_state["review_scene"] = name
    st.session_state["review_cut"] = cut
    index = names.index(name)
    row = audit.loc[audit.scene == name].iloc[0]
    mask = masks[index]
    rgb = composite_rgb(
        bundle["val_images"][index], mode="false" if mode == "False color" else "true", gamma=0.85
    )
    valid = mask != -1
    contrast = np.where(valid[..., None], rgb, 86).astype("uint8")
    cards = [
        (
            "Satellite",
            contrast,
            "NIR · red · green" if mode == "False color" else "Red · green · blue",
        ),
        (
            "Reference mask",
            truth_overlay(rgb, mask, 0.65),
            f"{int((mask == 1).sum()):,} burned pixels",
        ),
        (
            f"U-Net   /   {row.iou:.3f} IoU",
            diagnostic(rgb, mask, pred[index]),
            f"{int(row.missed):,} missed · {int(row.extra):,} extra",
        ),
        (
            f"{reference}   /   {row.reference_iou:.3f} IoU",
            diagnostic(rgb, mask, baseline[index]),
            f"Fixed cutoff {ref_cut:.2f}",
        ),
    ]
    grid = st.grid(columns=4, min_column_width=158, gap="small")
    for heading, image, caption in cards:
        with grid.cell():
            st.markdown(f"**{heading}**")
            st.image(image, alt=f"{heading} for {name}. {caption}.", width="stretch")
            st.caption(caption)
    st.markdown(
        ":orange[**Orange**] matched burn 　:yellow[**Yellow**] missed burn 　:blue[**Cyan**] extra detection 　:gray[**Gray**] missing label"
    )
    st.write(
        f"The models disagree on **{int(row.disagree):,} of {int(row.valid):,}** labeled pixels in this scene. U-Net’s intersection over union differs by **{row.delta:+.3f}**."
    )
    summary, actions = st.columns([1.6, 1], gap="large")
    with summary:
        lo, hi = paired_interval(audit.delta)
        st.subheader(f"Across {len(audit)} scenes")
        st.write(
            f"Mean U-Net advantage over {reference} **{audit.delta.mean():+.3f}** · 95% paired bootstrap interval **{lo:+.3f} to {hi:+.3f}**."
        )
        st.caption(
            "Each scene has equal weight. The interval resamples paired scenes 3,000 times and assumes independent scenes. Treat threshold changes as exploratory. Published scores stay fixed under Benchmark."
        )
        if grouping == "Small scars":
            st.caption("Small scars cover less than 8% of labeled pixels.")
    with actions:
        st.subheader("Export this review")
        st.download_button(
            "U-Net mask · PNG",
            mask_png(pred[index], mask),
            f"{name}-unet-{cut:.2f}.png",
            "image/png",
            icon=":material/layers:",
            on_click="ignore",
        )
        st.download_button(
            "Scene scores · CSV",
            audit.assign(model_cut=cut, reference=reference, reference_cut=ref_cut).to_csv(
                index=False
            ),
            f"ember-{baseline_key}-{cut:.2f}.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
        st.caption(
            "Mask values are 0 for clear, 1 for burn and 255 for missing. The 128 px chip has no georeferencing."
        )
    st.dataframe(
        audit.round(4),
        hide_index=True,
        height=260,
        alt="Per-scene overlap, missed pixels and excess predictions for the selected group.",
    )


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
    default_scene = st.session_state.get("review_scene", names[median_position])
    selected_name = st.selectbox(
        "Validation scene",
        names,
        index=names.index(default_scene),
        help="Starts with the last scene selected in Overview or the median overlap if opened directly.",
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
        value=st.session_state.get("review_cut", float(round(default_threshold, 2))),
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
        st.image(
            rgb_true, alt="Visible light image of the selected validation scene", width="stretch"
        )
    with row1[1]:
        st.markdown("**False-color NIR-Red-Green**")
        st.image(rgb_false, alt="Near-infrared composite of the same scene", width="stretch")
    with row1[2]:
        st.markdown("**NBR (lower = more burned)**")
        lo, hi = nbr_scale_range(nbr_values)
        st.plotly_chart(
            heatmap_figure(nbr_values, NBR_COLORSCALE, lo, hi, None, 252),
            width="stretch",
            config={"displayModeBar": False},
            alt="Normalized burn ratio. Lower values indicate likely burns.",
        )
    with row1[3]:
        st.markdown("**U-Net probability**")
        st.plotly_chart(
            heatmap_figure(bundle["unet_prob"][index], PROB_COLORSCALE, 0.0, 1.0, None, 252),
            width="stretch",
            config={"displayModeBar": False},
            alt="Burn likelihood from the six-band U-Net.",
        )

    st.write("")
    row2 = st.columns(3, gap="medium")
    with row2[0]:
        st.markdown("**Ground truth (ember = burn, grey = missing)**")
        st.image(
            truth_overlay(rgb_false, mask, 0.5),
            alt="Reference burn perimeter with missing labels in gray",
            width="stretch",
        )
    with row2[1]:
        st.markdown(f"**U-Net prediction at {threshold:.2f} (ember = predicted burn)**")
        st.image(
            truth_overlay(rgb_false, np.where(valid, unet_prediction, -1), 0.5),
            alt="Thresholded U-Net burn mask",
            width="stretch",
        )
    with row2[2]:
        st.markdown("**Error map: orange = TP, cyan = FP, yellow = FN**")
        st.image(
            diagnostic(rgb_false, mask, unet_prediction),
            alt="Missed burns in yellow, excess detections in cyan, unscored pixels in gray",
            width="stretch",
        )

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
            alt="Pixel overlap, Dice, precision and recall for the selected chip.",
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
            style_fig(fig, height=280),
            width="stretch",
            config={"displayModeBar": False},
            alt="Changing the cutoff trades off missed and excess burn detections.",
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
        "How well do the burn masks overlap?",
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
        alt="Three model scores at cutoffs chosen on the tuning split.",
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
            style_fig(fig, height=330),
            width="stretch",
            config={"displayModeBar": False},
            alt="U-Net leads pooled IoU and Dice.",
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
            style_fig(fig, height=330),
            width="stretch",
            config={"displayModeBar": False},
            alt="Per-scene overlap varies widely for all three models.",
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
            style_fig(fig, height=315),
            width="stretch",
            config={"displayModeBar": False},
            alt="IoU on 24 tuning chips by cutoff.",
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
            style_fig(fig, height=315),
            width="stretch",
            config={"displayModeBar": False},
            alt="Estimated and annotated burn fraction by chip.",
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
            alt="Counts of scenes and valid pixels in each split.",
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
            alt="All 48 scenes ranked by U-Net overlap.",
        )


def render_method(bundle: dict) -> None:
    results = bundle["results"]
    dataset = results["dataset"]
    unet = results["models"]["unet"]
    status = prithvi_status()
    hero(
        "METHOD & LIMITS",
        "From six spectral bands to one burn mask",
        "All three methods see the same HLS scenes. "
        "The evaluation excludes missing labels and keeps the validation scenes separate.",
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
        st.markdown("### Prithvi adapter")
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
                <li><b>Single post-fire chip only.</b> No pre-fire image, weather, terrain or thermal channel.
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
        page_title="Ember | Burn scar mapping", layout="wide", page_icon=":material/layers:"
    )
    st.title("Ember   /   Burn scar mapping")
    views = ["Overview", "Scene explorer", "Benchmark", "Method & limits"]
    tabs = st.tabs(views, key="view", on_change="rerun", bind="query-params")
    bundle = get_bundle()
    for tab, renderer in zip(
        tabs, [render_overview, render_scene_explorer, render_benchmark, render_method], strict=True
    ):
        if tab.open:
            with tab:
                renderer(bundle)
    st.caption(
        "IBM / NASA HLS Burn Scars · 192 scenes · CC BY 4.0  /  Historical research only. Unsuitable for emergency response."
    )


if __name__ == "__main__":
    main()
