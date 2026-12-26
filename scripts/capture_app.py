"""Capture real screenshots of the running Streamlit app with Playwright.

Requires Chrome or Edge installed and the Playwright Python package (dev group).
Starts a temporary Streamlit server on a local port, visits every view, asserts
there are no Streamlit exceptions, and writes PNGs to docs/assets/.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

VIEWS = [
    ("Overview", "dashboard.png", "NASA / IBM HLS BURN SCAR SEGMENTATION", False),
    ("Scene explorer", "scene_explorer.png", "SCENE EXPLORER", True),
    ("Benchmark", "benchmark.png", "BENCHMARK", True),
    ("Method & limits", "method_limits.png", "METHOD & LIMITS", False),
]


def wait_for_server(url: str, timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.6)
    raise RuntimeError(f"Streamlit server did not start at {url}")


def launch_browser(pw):
    last_error: Exception | None = None
    for channel in ("chrome", "msedge"):
        try:
            return pw.chromium.launch(channel=channel, headless=True)
        except Exception as exc:  # pragma: no cover - depends on local browser
            last_error = exc
    raise RuntimeError(f"Could not launch Chrome or Edge: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8594)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=1060)
    parser.add_argument("--output", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(args.port),
            "--server.headless=true",
            "--server.address=127.0.0.1",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_for_server(url)
        with sync_playwright() as pw:
            browser = launch_browser(pw)
            page = browser.new_page(viewport={"width": args.width, "height": args.height})
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(f"pageerror: {error}"))
            page.on(
                "console",
                lambda message: (
                    errors.append(f"console: {message.text}") if message.type == "error" else None
                ),
            )
            page.goto(url, wait_until="domcontentloaded")
            page.get_by_text(VIEWS[0][2], exact=True).wait_for(timeout=60_000)
            page.get_by_text("Export this review", exact=True).wait_for(timeout=60_000)
            page.get_by_role("button", name="Scene scores · CSV").wait_for(timeout=60_000)
            for view, filename, kicker, needs_plotly in VIEWS:
                if view != "Overview":
                    page.get_by_text(view, exact=True).first.click()
                    page.get_by_text(kicker, exact=True).wait_for(timeout=30_000)
                    page.wait_for_timeout(2500)
                if needs_plotly:
                    page.wait_for_selector(".js-plotly-plot", timeout=30_000)
                image_count = {"Overview": 4, "Scene explorer": 5}.get(view, 0)
                if image_count:
                    page.wait_for_function(
                        """count => {
                            const images = [...document.querySelectorAll('[data-testid="stImage"] img')];
                            return images.length >= count &&
                                images.every(image => image.complete && image.naturalWidth > 0);
                        }""",
                        arg=image_count,
                        timeout=60_000,
                    )
                if view != "Method & limits":
                    page.locator('[data-testid="stDataFrame"]').first.wait_for(timeout=60_000)
                page.wait_for_timeout(650)
                exceptions = page.locator('[data-testid="stException"]').count()
                if exceptions:
                    body = page.locator('[data-testid="stException"]').first.inner_text()
                    raise RuntimeError(f"{view} rendered an exception: {body[:400]}")
                target = args.output / filename
                page.screenshot(path=str(target))
                print(f"captured {view} -> {target} ({page.title()})")
            if errors:
                print("Browser console errors:")
                for item in errors:
                    print("  ", item)
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
    print("All views rendered with zero Streamlit exceptions.")


if __name__ == "__main__":
    main()
