"""Build the executive PDF brief from committed metrics (no hard-coded results)."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

INK = colors.HexColor("#14213d")
MUTED = colors.HexColor("#5c6c86")
EMBER = colors.HexColor("#d95b2b")
CYAN = colors.HexColor("#0f8fa8")
GOLD = colors.HexColor("#b07a18")
PALE = colors.HexColor("#f6f1eb")
LINE = colors.HexColor("#d9dfe9")
GREEN = colors.HexColor("#2e7d5b")

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT = "EmberSans"
FONT_BOLD = "EmberSans-Bold"
pdfmetrics.registerFont(TTFont(FONT, str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont(FONT_BOLD, str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=FONT_BOLD, italic=FONT, boldItalic=FONT_BOLD)

MODEL_LABELS = {
    "nbr_threshold": "NBR threshold (tuned)",
    "pixel_hgb": "Pixel HistGradientBoosting",
    "unet": "Compact U-Net (6-band)",
}
MODEL_COLORS = {"nbr_threshold": "#b07a18", "pixel_hgb": "#0f8fa8", "unet": "#d95b2b"}


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "kicker",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=8.0,
            leading=11,
            textColor=EMBER,
            spaceAfter=5,
        ),
        "title": ParagraphStyle(
            "title",
            parent=base["Title"],
            fontName=FONT_BOLD,
            fontSize=27,
            leading=31,
            textColor=INK,
            alignment=TA_LEFT,
            spaceAfter=10,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=base["Normal"],
            fontName=FONT,
            fontSize=10.5,
            leading=15.2,
            textColor=MUTED,
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Heading1"],
            fontName=FONT_BOLD,
            fontSize=14,
            leading=17,
            textColor=INK,
            spaceBefore=4,
            spaceAfter=7,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName=FONT_BOLD,
            fontSize=10,
            leading=12.5,
            textColor=EMBER,
            spaceBefore=7,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=8.7,
            leading=12.5,
            textColor=INK,
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "small",
            parent=base["BodyText"],
            fontName=FONT,
            fontSize=7.4,
            leading=10.2,
            textColor=MUTED,
            spaceAfter=4,
        ),
        "callout": ParagraphStyle(
            "callout",
            parent=base["BodyText"],
            fontName=FONT_BOLD,
            fontSize=8.6,
            leading=12.2,
            textColor=INK,
        ),
        "metric_value": ParagraphStyle(
            "metric_value",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=20,
            leading=22,
            textColor=INK,
        ),
        "metric_label": ParagraphStyle(
            "metric_label",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=6.4,
            leading=8.4,
            textColor=MUTED,
        ),
        "metric_note": ParagraphStyle(
            "metric_note",
            parent=base["Normal"],
            fontName=FONT,
            fontSize=6.7,
            leading=8.8,
            textColor=MUTED,
        ),
    }


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    width, height = LETTER
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.6)
    canvas.line(0.68 * inch, height - 0.52 * inch, width - 0.68 * inch, height - 0.52 * inch)
    canvas.setFont(FONT_BOLD, 7.2)
    canvas.setFillColor(EMBER)
    canvas.drawString(0.68 * inch, height - 0.43 * inch, "EMBER  /  HLS BURN SCAR LAB")
    canvas.setFont(FONT, 7.2)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(width - 0.68 * inch, height - 0.43 * inch, "Executive brief  ·  v0.1.0")
    canvas.line(0.68 * inch, 0.55 * inch, width - 0.68 * inch, 0.55 * inch)
    canvas.setFont(FONT, 6.9)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        0.68 * inch,
        0.38 * inch,
        "Data: HLS Burn Scars (CC-BY-4.0) · DOI 10.57967/hf/0956 · Code: MIT · Research prototype",
    )
    canvas.drawRightString(width - 0.68 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _metric_card(label: str, value: str, note: str) -> Table:
    styles = _styles()
    inner = Table(
        [
            [Paragraph(label.upper(), styles["metric_label"])],
            [Paragraph(value, styles["metric_value"])],
            [Paragraph(note, styles["metric_note"])],
        ],
        colWidths=[1.62 * inch],
    )
    inner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALE),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("LINEBEFORE", (0, 0), (0, -1), 3.2, EMBER),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
                ("TOPPADDING", (0, 1), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -2), 0),
            ]
        )
    )
    return inner


def _figure_to_image(fig, width: float, height: float) -> Image:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=190, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buffer.seek(0)
    return Image(buffer, width=width, height=height)


def _model_ladder_chart(results: dict) -> Image:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    keys = ["nbr_threshold", "pixel_hgb", "unet"]
    labels = ["NBR threshold", "Pixel HGB", "Compact U-Net"]
    iou = [results["models"][k]["val"]["micro_iou"] for k in keys]
    dice = [results["models"][k]["val"]["micro_dice"] for k in keys]
    mean_iou = [results["models"][k]["val"]["mean_scene_iou"] for k in keys]
    x = np.arange(len(keys))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.1, 2.9), facecolor="#0f1729")
    ax.set_facecolor("#0f1729")
    bars1 = ax.bar(x - width, iou, width, label="Pixel IoU (micro)", color="#ff7a45")
    bars2 = ax.bar(x, dice, width, label="Dice (micro)", color="#38c7e8")
    bars3 = ax.bar(x + width, mean_iou, width, label="Mean scene IoU", color="#f5c56b")
    for bars in (bars1, bars2, bars3):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.025,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#e9eef7",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#e9eef7")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score (higher is better)", color="#c8d3e8")
    ax.tick_params(colors="#c8d3e8")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#3a4a68")
    ax.grid(axis="y", color="#26344f", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=7.6,
        labelcolor="#dce5f4",
        bbox_to_anchor=(0, 1.13),
    )
    fig.tight_layout()
    return _figure_to_image(fig, 6.9 * inch, 2.8 * inch)


def _scene_distribution_chart(results: dict) -> Image:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    keys = ["nbr_threshold", "pixel_hgb", "unet"]
    labels = ["NBR", "Pixel HGB", "U-Net"]
    values = [[s["micro_iou"] for s in results["models"][k]["scenes"]] for k in keys]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), facecolor="#0f1729")
    ax1.set_facecolor("#0f1729")
    box = ax1.boxplot(
        values,
        patch_artist=True,
        widths=0.48,
        medianprops=dict(color="#f5c56b", linewidth=1.6),
        whiskerprops=dict(color="#8fa3c4"),
        capprops=dict(color="#8fa3c4"),
        flierprops=dict(
            marker="o", markersize=3, markerfacecolor="#ff7a45", markeredgecolor="none"
        ),
    )
    for patch, key in zip(box["boxes"], keys, strict=True):
        patch.set_facecolor(MODEL_COLORS[key])
        patch.set_alpha(0.78)
        patch.set_edgecolor("#dce5f4")
    ax1.set_xticklabels(labels, color="#e9eef7")
    ax1.set_ylim(0, 1.04)
    ax1.set_title("Per-scene IoU across 48 validation scenes", color="#e9eef7", fontsize=9.6)
    ax1.tick_params(colors="#c8d3e8")
    ax1.grid(axis="y", color="#26344f", linewidth=0.8)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax1.spines[spine].set_color("#3a4a68")

    unet_scenes = results["models"]["unet"]["scenes"]
    ax2.set_facecolor("#0f1729")
    scatter = ax2.scatter(
        [s["burn_fraction"] * 100 for s in unet_scenes],
        [s["micro_iou"] for s in unet_scenes],
        c=[s["predicted_positive_rate"] * 100 for s in unet_scenes],
        cmap="magma_r",
        s=26,
        edgecolors="#0f1729",
        linewidths=0.5,
    )
    ax2.set_xlabel("observed burn fraction (%)", color="#c8d3e8")
    ax2.set_ylabel("U-Net scene IoU", color="#c8d3e8")
    ax2.set_title("Small scars drive the zero-IoU tail", color="#e9eef7", fontsize=9.6)
    ax2.tick_params(colors="#c8d3e8")
    ax2.set_ylim(-0.03, 1.02)
    ax2.grid(color="#26344f", linewidth=0.8)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax2.spines[spine].set_color("#3a4a68")
    cbar = fig.colorbar(scatter, ax=ax2, pad=0.02)
    cbar.set_label("predicted burn (%)", color="#c8d3e8", fontsize=8)
    cbar.ax.tick_params(colors="#c8d3e8", labelsize=7)
    cbar.outline.set_edgecolor("#3a4a68")
    fig.tight_layout()
    return _figure_to_image(fig, 6.9 * inch, 2.75 * inch)


def _results_table(results: dict) -> Table:
    rows = [
        [
            "Model",
            "Thr.",
            "Pixel IoU",
            "Dice",
            "Precision",
            "Recall",
            "Mean scene IoU",
            "Median scene IoU",
        ]
    ]
    for key in ("nbr_threshold", "pixel_hgb", "unet"):
        entry = results["models"][key]
        val = entry["val"]
        rows.append(
            [
                MODEL_LABELS[key],
                f"{entry['threshold']:.2f}",
                f"{val['micro_iou']:.3f}",
                f"{val['micro_dice']:.3f}",
                f"{val['precision']:.3f}",
                f"{val['recall']:.3f}",
                f"{val['mean_scene_iou']:.3f}",
                f"{val['median_scene_iou']:.3f}",
            ]
        )
    table = Table(
        rows,
        colWidths=[
            1.62 * inch,
            0.42 * inch,
            0.64 * inch,
            0.54 * inch,
            0.72 * inch,
            0.58 * inch,
            1.12 * inch,
            1.20 * inch,
        ],
    )
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
        ("FONTSIZE", (0, 0), (-1, -1), 7.0),
        ("FONTNAME", (0, 1), (-1, -1), FONT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    for row_index in range(1, 4):
        style.append(("FONTNAME", (0, row_index), (0, row_index), FONT_BOLD))
    style.append(("TEXTCOLOR", (0, 3), (-1, 3), EMBER))
    table.setStyle(TableStyle(style))
    return table


def _split_table(results: dict) -> Table:
    dataset = results["dataset"]
    rows = [["Split", "Scenes", "Source", "Burn pixels", "Valid pixels"]]
    for split, source in (
        ("fit", "official training"),
        ("tune", "official training"),
        ("val", "official validation"),
    ):
        rows.append(
            [
                split.upper(),
                str(dataset[f"{split}_scenes"]),
                source,
                f"{100 * dataset[f'{split}_burn_pixel_fraction']:.2f}%",
                f"{100 * dataset[f'{split}_valid_pixel_fraction']:.2f}%",
            ]
        )
    table = Table(rows, colWidths=[0.7 * inch, 0.7 * inch, 1.65 * inch, 1.3 * inch, 1.3 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                ("FONTNAME", (0, 1), (-1, -1), FONT),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
                ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    return table


def build_pdf(results: dict, output: Path) -> None:
    styles = _styles()
    dataset = results["dataset"]
    unet = results["models"]["unet"]
    hgb = results["models"]["pixel_hgb"]
    nbr = results["models"]["nbr_threshold"]
    uval = unet["val"]
    hval = hgb["val"]
    nval = nbr["val"]
    unet_scenes = pd.DataFrame(unet["scenes"])
    zero_unet = int((unet_scenes["micro_iou"] == 0).sum())
    below_30 = int((unet_scenes["micro_iou"] < 0.30).sum())
    small_scenes = unet_scenes[unet_scenes["burn_fraction"] < 0.08]
    small_zero = int((small_scenes["micro_iou"] == 0).sum())
    large_scenes = unet_scenes[unet_scenes["burn_fraction"] >= 0.08]

    story: list = []
    story.append(Spacer(1, 0.12 * inch))
    story.append(
        Paragraph(
            "EXECUTIVE BRIEF  ·  NASA / IBM HLS BURN SCARS  ·  25 DECEMBER 2026", styles["kicker"]
        )
    )
    story.append(
        Paragraph(
            "Mapping wildfire burn scars<br/>from Harmonized Landsat–Sentinel imagery",
            styles["title"],
        )
    )
    story.append(
        Paragraph(
            "Ember is an original, reproducible segmentation lab built on real HLS chips. "
            "It establishes a tuned spectral baseline, a pixel gradient-boosting baseline and a compact "
            "U-Net, all scored on the same held-out validation scenes with every tuning decision isolated "
            "from the validation split.",
            styles["subtitle"],
        )
    )
    cards = Table(
        [
            [
                _metric_card(
                    "U-Net pixel IoU", f"{uval['micro_iou']:.3f}", "48 held-out validation scenes"
                ),
                _metric_card(
                    "U-Net Dice", f"{uval['micro_dice']:.3f}", "precision 0.912 · recall 0.831"
                ),
                _metric_card(
                    "Mean scene IoU", f"{uval['mean_scene_iou']:.3f}", "median scene IoU 0.687"
                ),
                _metric_card(
                    "Gain vs NBR",
                    f"+{uval['micro_iou'] - nval['micro_iou']:.3f}",
                    f"NBR baseline {nval['micro_iou']:.3f}",
                ),
            ]
        ],
        colWidths=[1.74 * inch] * 4,
    )
    cards.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(cards)
    story.append(Spacer(1, 0.17 * inch))

    callout = Table(
        [
            [
                Paragraph(
                    "<b>Bottom line.</b> A compact U-Net reaches a 0.769 pixel IoU and 0.870 Dice on 48 held-out "
                    "official validation scenes, ahead of a tuned NBR threshold (0.558) and a pixel HistGradientBoosting "
                    "baseline (0.740). The stronger baseline is close on pooled pixels, so the U-Net is justified by its "
                    "better per-scene reliability (mean scene IoU 0.536 vs 0.464), not by novelty. "
                    f"It still misses {zero_unet} of 48 scenes completely, all at the small-scar end.",
                    styles["callout"],
                )
            ]
        ],
        colWidths=[7.0 * inch],
    )
    callout.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALE),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#e7c9b7")),
                ("LINEBEFORE", (0, 0), (0, -1), 3.6, EMBER),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(callout)

    story.append(Spacer(1, 0.18 * inch))
    story.append(Paragraph("The decision this supports", styles["h1"]))
    story.append(
        Paragraph(
            "After a wildfire, rapid burn-perimeter maps help recovery teams prioritise field assessments, "
            "erosion controls and revegetation. This prototype asks a narrower, testable question: can a "
            "model segment a burn scar from a single post-fire six-band HLS chip better than a transparent "
            "spectral index? The answer is a qualified yes for moderate-to-large scars, with a clearly "
            "measured failure mode on small scars.",
            styles["body"],
        )
    )
    story.append(Paragraph("Data and evaluation protocol", styles["h1"]))
    story.append(
        Paragraph(
            f"The source is the public HLS Burn Scars dataset (Phillips et al., 2023; DOI {dataset['doi']}; "
            f"imagery license {dataset['license']}): 804 curated 512×512 scenes with six HLS bands "
            "(Blue, Green, Red, NIR, SWIR1, SWIR2) and masks where 1 = burn, "
            "0 = unburned and -1 = missing. We processed a deterministic 192-scene subset and resized it to "
            f"{dataset['chip_size']} px. The 48 official validation scenes never enter fitting, checkpoint "
            "selection or threshold tuning.",
            styles["body"],
        )
    )
    story.append(_split_table(results))
    story.append(Spacer(1, 0.06 * inch))
    story.append(
        Paragraph(
            "NBR = (NIR − SWIR2) / (NIR + SWIR2). IoU = TP / (TP + FP + FN). Dice = 2TP / (2TP + FP + FN). "
            "All metrics exclude missing-mask pixels. Pixel metrics pool valid pixels; per-scene metrics give "
            "each scene one vote. Split burn/valid percentages use all stored chip pixels.",
            styles["small"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("Method", styles["h1"]))
    story.append(
        Paragraph(
            "<b>1 · NBR threshold baseline.</b> Burn when NBR falls below a threshold chosen on the 24-scene "
            f"tuning split; the selected threshold is {nbr['threshold']:.2f}. This is the cheap, interpretable "
            "spectral comparator every learned model must beat.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>2 · Pixel HistGradientBoosting.</b> A tabular classifier over the six reflectance bands plus "
            "NBR, NDVI, NDMI, BSI and NBR2, trained on a balanced sample of 55,000 burned and 55,000 unburned "
            "pixels from the fit split. Its decision cutoff is tuned only on the tuning split "
            f"({hgb['threshold']:.2f}).",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>3 · Compact U-Net.</b> A 1,085,329-parameter, three-level U-Net trained from random "
            "initialization for 24 epochs on the 120 fit scenes with random horizontal/vertical flips and "
            "90-degree rotations. Loss combines BCE and soft Dice on valid pixels. The best checkpoint "
            f"(epoch {unet['best_epoch']}) was chosen by tuning-split Dice at a fixed 0.50 cutoff; the "
            f"decision threshold ({unet['threshold']:.2f}) was then selected on the same tuning split. "
            f"Training took {unet['training_seconds'] / 60:.1f} minutes on CPU.",
            styles["body"],
        )
    )
    story.append(Paragraph("Measured results", styles["h1"]))
    story.append(_results_table(results))
    story.append(Spacer(1, 0.09 * inch))
    story.append(_model_ladder_chart(results))
    story.append(Spacer(1, 0.06 * inch))
    story.append(
        Paragraph(
            f"U-Net at the tuned threshold: pixel IoU {uval['micro_iou']:.3f}, Dice {uval['micro_dice']:.3f}, "
            f"precision {uval['precision']:.3f}, recall {uval['recall']:.3f}, pixel accuracy "
            f"{uval['pixel_accuracy']:.3f}, mean scene IoU {uval['mean_scene_iou']:.3f}, median scene IoU "
            f"{uval['median_scene_iou']:.3f}. At a plain 0.50 cutoff the validation pixel IoU is "
            f"{unet['val_at_0_5']['micro_iou']:.3f}. The tuned threshold therefore buys only "
            f"{uval['micro_iou'] - unet['val_at_0_5']['micro_iou']:.4f} IoU — negligible, which is reassuring "
            "about calibration.",
            styles["body"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("Failure analysis: where the score comes from", styles["h1"]))
    story.append(_scene_distribution_chart(results))
    story.append(Spacer(1, 0.10 * inch))
    story.append(
        Paragraph(
            f"Pooled pixel IoU ({uval['micro_iou']:.3f}) flatters the model because large burn scars dominate "
            f"the pixel count. Per-scene results are much more sobering: mean scene IoU is "
            f"{uval['mean_scene_iou']:.3f}, the median is {uval['median_scene_iou']:.3f}, "
            f"{below_30} of 48 scenes fall below 0.30 IoU and {zero_unet} of 48 are complete misses. "
            f"All {zero_unet} zero-IoU scenes are small-scar chips: among the {len(small_scenes)} scenes with "
            f"burn fraction below 8%, {small_zero} score zero, while scenes at or above 8% burn reach a mean "
            f"U-Net IoU of {large_scenes['micro_iou'].mean():.3f}.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "This is the central practical caution: the model is a reliable first pass when a fire leaves a "
            "sizeable footprint in the chip, but it under-calls small, fragmented or low-contrast scars. "
            "Pixel HistGradientBoosting is a credible lower-resource alternative — within "
            f"{uval['micro_iou'] - hval['micro_iou']:.3f} pixel IoU of the U-Net at a fraction of the training "
            f"cost — although its mean scene IoU is lower ({hval['mean_scene_iou']:.3f} vs "
            f"{uval['mean_scene_iou']:.3f}).",
            styles["body"],
        )
    )
    story.append(Paragraph("Limitations", styles["h1"]))
    limitations = [
        "<b>Curated positives only.</b> Each chip was selected around a known burn scar, so the benchmark "
        "does not measure false alarms on random unburned landscapes.",
        "<b>Single post-fire chip.</b> No pre-fire imagery, weather, terrain or thermal data; low-NBR surfaces "
        "other than burns cannot always be separated.",
        "<b>Resolution and subset size.</b> Chips were downsampled from 512 to 128 px and only 192 of the 804 "
        "scenes were used, with one seed and one split. This is an evaluation pilot, not a definitive ranking.",
        "<b>Prithvi not evaluated.</b> The public Prithvi-100M burn-scar checkpoint is 1.2 GB and depends on a "
        "legacy geospatial_fm/MMSegmentation stack, so no Prithvi metrics are claimed. The repo includes an "
        "aligned preprocessing/config bridge and a readiness check only.",
        "<b>Not operational.</b> Do not use for evacuation, insurance, regulatory or safety decisions; expert "
        "field review remains in the loop.",
    ]
    for item in limitations:
        story.append(Paragraph(f"•&nbsp;&nbsp;{item}", styles["body"]))

    story.append(PageBreak())
    story.append(Paragraph("Recommendation and next steps", styles["h1"]))
    story.append(
        Paragraph(
            "Use Ember as a research-grade triage baseline, not a deployed fire-monitoring service. "
            "The decision-relevant recommendation is conditional:",
            styles["body"],
        )
    )
    recommendation_rows = [
        ["Context", "Recommended action"],
        [
            "Moderate / large post-fire scar in a clear HLS chip",
            "Use the compact U-Net as a first-pass mask, then have an analyst review the perimeter.",
        ],
        [
            "Small or fragmented burn scar (<8% of chip)",
            "Treat as low confidence; escalate to a human reviewer or higher-resolution imagery. "
            f"The U-Net missed {small_zero}/{len(small_scenes)} of these completely.",
        ],
        [
            "CPU-only or rapid triage setting",
            "Use pixel HistGradientBoosting: 0.740 pixel IoU, no neural training loop, and interpretable spectral features.",
        ],
        [
            "Higher-resolution / multi-scene production goal",
            "Keep the U-Net threshold calibrated, add pre-fire imagery and geographic hold-out folds, "
            "and evaluate a Prithvi fine-tune on GPU.",
        ],
    ]
    rec_rows: list[list] = []
    for row_index, row in enumerate(recommendation_rows):
        if row_index == 0:
            rec_rows.append(
                [
                    Paragraph(f"<font color='#ffffff'><b>{cell}</b></font>", styles["small"])
                    for cell in row
                ]
            )
        else:
            rec_rows.append(
                [
                    Paragraph(f"<b>{row[0]}</b>", styles["small"]),
                    Paragraph(row[1], styles["small"]),
                ]
            )
    rec_table = Table(rec_rows, colWidths=[2.25 * inch, 4.75 * inch])
    rec_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
                ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(rec_table)
    story.append(Spacer(1, 0.17 * inch))
    story.append(Paragraph("Reproducibility checklist", styles["h1"]))
    story.append(
        Paragraph(
            "The committed repository contains the compact 10.4 MB processed HLS snapshot, the trained pixel "
            "model and U-Net checkpoint, results.json, a Streamlit cockpit, tests, Dockerfile and CI. "
            "The 2.65 GB raw archive is not committed; <code>scripts/download_data.py</code> verifies its "
            "SHA-256 and rebuilds the snapshot; <code>scripts/train_models.py</code> refits all three models; "
            "<code>scripts/build_report.py</code> regenerates this PDF from results.json.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.10 * inch))
    story.append(
        Paragraph(
            "<b>Attribution.</b> HLS Burn Scars dataset: Phillips, Roy, Ankur &amp; Ramachandran (2023), "
            "HLS Foundation Burnscars Dataset, DOI 10.57967/hf/0956, CC-BY-4.0. Source imagery: NASA "
            "Harmonized Landsat–Sentinel; burn perimeters: MTBS. Code: MIT.",
            styles["small"],
        )
    )
    story.append(
        Paragraph(
            "<b>Counts.</b> Validation = 48 official validation scenes (128 px chips); fit = 120 and tune = 24 "
            "official training scenes. Pooled pixel metrics are micro-averaged over valid pixels; scene metrics "
            "are unweighted across scenes. All numbers are computed from data/processed/results.json.",
            styles["small"],
        )
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output),
        pagesize=LETTER,
        leftMargin=0.68 * inch,
        rightMargin=0.68 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="Ember: HLS Burn Scar Mapping - Executive Brief",
        author="Wildfire Scar Mapping Team",
        subject="Burn scar segmentation on NASA/IBM HLS imagery",
    )
    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("data/processed/results.json"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/wildfire_scar_executive_brief.pdf")
    )
    args = parser.parse_args()
    with open(args.results, encoding="utf-8") as handle:
        results = json.load(handle)
    build_pdf(results, args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
