from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from pypdf import PdfReader

from wildfire_scar_mapping.artifacts import load_results


def test_app_helpers_render_expected_tables_and_figures() -> None:
    import app

    results = load_results()
    table = app.model_table(results)
    assert list(table["Model"]) == ["NBR threshold", "Pixel HGB", "Compact U-Net"]
    assert list(table.columns)[:3] == ["Model", "Threshold", "Pixel IoU"]
    unet_iou = results["models"]["unet"]["val"]["micro_iou"]
    assert table.loc[table["Model"] == "Compact U-Net", "Pixel IoU"].iloc[0] == unet_iou
    custom = app.model_table(results, threshold=0.37)
    assert custom.loc[custom["Model"] == "Compact U-Net", "Threshold"].iloc[0] == 0.37

    splits = app.split_frame(results)
    assert list(splits["Scenes"]) == [120, 24, 48]
    assert "Burn pixels" in splits.columns

    figure = app.heatmap_figure(
        [[0.0, 0.5], [1.0, 0.2]], app.PROB_COLORSCALE, 0.0, 1.0, "demo", height=200
    )
    assert len(figure.data) == 1
    assert figure.data[0].type == "heatmap"
    assert figure.layout.height == 200
    styled = app.style_fig(figure, height=250, legend=False)
    assert styled.layout.height == 250
    assert styled.layout.showlegend is False


def test_required_deliverables_exist(project_root: Path) -> None:
    required = [
        "README.md",
        "CHANGELOG.md",
        "CITATION.cff",
        "LICENSE",
        "Dockerfile",
        ".dockerignore",
        ".gitignore",
        "pyproject.toml",
        "uv.lock",
        "app.py",
        ".github/workflows/ci.yml",
        "docs/data_card.md",
        "docs/model_card.md",
        "docs/evaluation_protocol.md",
        "docs/business_case.md",
        "docs/assets/dashboard.png",
        "reports/wildfire_scar_executive_brief.pdf",
        "data/processed/results.json",
        "data/processed/manifest.json",
        "data/processed/hls_subset.npz",
        "scripts/download_data.py",
        "scripts/train_models.py",
        "scripts/build_report.py",
        "scripts/prithvi_notes.py",
        "scripts/capture_app.py",
    ]
    missing = [name for name in required if not (project_root / name).exists()]
    assert not missing, f"missing deliverables: {missing}"
    for doc in ("data_card.md", "model_card.md", "evaluation_protocol.md", "business_case.md"):
        text = (project_root / "docs" / doc).read_text(encoding="utf-8")
        assert len(text) > 900, f"{doc} is too short to be substantive"
    ci_text = (project_root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    for token in ("uv sync --locked", "ruff check .", "ruff format --check .", "pytest"):
        assert token in ci_text
    dockerfile = (project_root / "Dockerfile").read_text(encoding="utf-8")
    assert "8501" in dockerfile and "streamlit" in dockerfile
    citation = (project_root / "CITATION.cff").read_text(encoding="utf-8")
    assert "cff-version" in citation and "wildfire" in citation.lower()


def test_screenshot_is_real_and_non_blank(project_root: Path) -> None:
    screenshot = project_root / "docs" / "assets" / "dashboard.png"
    with Image.open(screenshot) as image:
        width, height = image.size
        rgb = image.convert("RGB")
        extrema = rgb.getextrema()
        distinct = len(rgb.resize((200, 140)).getcolors(maxcolors=30_000) or [])
    assert width >= 1200, f"screenshot width {width} is too small"
    assert height >= 700, f"screenshot height {height} is too small"
    assert distinct > 40, "screenshot looks blank or nearly flat"
    assert any(low != high for low, high in extrema)


def test_executive_pdf_is_valid_and_contains_measured_results(project_root: Path) -> None:
    pdf_path = project_root / "reports" / "wildfire_scar_executive_brief.pdf"
    assert pdf_path.read_bytes()[:4] == b"%PDF"
    reader = PdfReader(str(pdf_path))
    assert 3 <= len(reader.pages) <= 7
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    lowered = text.lower()
    for token in ("ember", "burn scar", "iou", "limitations", "prithvi"):
        assert token in lowered, f"PDF text missing {token!r}"
    results = load_results()
    unet_iou = f"{results['models']['unet']['val']['micro_iou']:.3f}"
    assert unet_iou in text


def test_readme_leads_with_reproducible_headline_metrics(project_root: Path) -> None:
    readme = (project_root / "README.md").read_text(encoding="utf-8")
    results = load_results()
    unet_val = results["models"]["unet"]["val"]
    hgb_val = results["models"]["pixel_hgb"]["val"]
    nbr_val = results["models"]["nbr_threshold"]["val"]
    for value in (
        unet_val["micro_iou"],
        unet_val["micro_dice"],
        hgb_val["micro_iou"],
        nbr_val["micro_iou"],
    ):
        assert f"{value:.3f}" in readme
    assert "HLS Burn Scars" in readme
    assert "CC-BY-4.0" in readme
    assert "docs/assets/dashboard.png" in readme
    assert "Prithvi" in readme and "not executed" in readme.lower()
    assert "48" in readme and "120" in readme
    assert "data/processed/results.json" in readme
    # Results JSON must agree with the scene count reported in the README path text.
    assert results["dataset"]["val_scenes"] == 48
    assert pd.notna(unet_val["micro_iou"])
