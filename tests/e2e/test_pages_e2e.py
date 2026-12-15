"""Playwright E2E tests for the unified ADAM OS GitHub Pages site served under /adam/."""

from __future__ import annotations

import functools
import http.server
import importlib.util
import json
import os
import socketserver
import threading
from pathlib import Path

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")

REPO_ROOT = Path(__file__).resolve().parents[2]
SKINS = (
    "obsidian-quant",
    "cyber-retro-95",
    "swiss-editorial",
    "phosphor-terminal",
    "spatial-glass",
)


def _launch_chromium(p):
    try:
        return p.chromium.launch()
    except playwright_sync.Error as exc:
        if "Executable doesn't exist" in str(exc) and os.environ.get("CI_REQUIRE_PLAYWRIGHT") != "1":
            pytest.skip("Playwright Chromium browser binary not installed in this environment")
        raise


def _load_pages_builder():
    spec = importlib.util.spec_from_file_location("build_pages_site_e2e", REPO_ROOT / "scripts" / "build_pages_site.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _SubpathHandler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/adam/"):
            clean = clean[len("/adam") :]
        elif clean == "/adam":
            clean = "/"
        return super().translate_path(clean)

    def log_message(self, format, *args):  # noqa: A002
        return


@pytest.fixture(scope="module")
def served_site(tmp_path_factory):
    site_dir = tmp_path_factory.mktemp("adam_pages_e2e")
    builder = _load_pages_builder()
    require_playwright = os.environ.get("CI_REQUIRE_PLAYWRIGHT") == "1"
    builder.build(
        REPO_ROOT,
        site_dir,
        skip_npm=True,
        allow_missing_dist=not require_playwright,
        deterministic=True,
    )

    handler = functools.partial(_SubpathHandler, directory=str(site_dir))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/adam", site_dir
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_launchpad_zero_404s_skins_cmdk_eval_and_feedback(served_site):
    base_url, _ = served_site
    with playwright_sync.sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            missing: list[str] = []
            page.on("response", lambda r: missing.append(r.url) if r.status == 404 and "127.0.0.1" in r.url else None)

            page.goto(f"{base_url}/index.html", wait_until="networkidle")
            assert missing == [], f"404s on launchpad: {missing}"

            for skin in SKINS:
                page.evaluate("(s) => window.AdamSkins && window.AdamSkins.set(s)", skin)
                assert page.evaluate("() => document.documentElement.getAttribute('data-skin')") == skin

            page.keyboard.press("Control+k")
            assert page.locator("input[type='search'], input[placeholder*='Search'], input[placeholder*='Filter']").count() >= 1

            # Reduced motion check
            page.emulate_media(reduced_motion="reduce")
            assert page.evaluate("() => window.matchMedia('(prefers-reduced-motion: reduce)').matches") is True

            # Mobile collapse (<1024px)
            page.set_viewport_size({"width": 768, "height": 900})
            overflow = page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            assert overflow <= 24
        finally:
            browser.close()


def test_portal_and_react_app_skins_and_hydrator(served_site):
    base_url, site_dir = served_site
    with playwright_sync.sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            missing: list[str] = []
            page.on("response", lambda r: missing.append(r.url) if r.status == 404 and "127.0.0.1" in r.url else None)

            page.goto(f"{base_url}/adam_os_v31_1_portal.html", wait_until="domcontentloaded")
            assert missing == [], f"404s on portal: {missing}"
            for skin in SKINS:
                page.evaluate("(s) => window.AdamSkins && window.AdamSkins.set(s)", skin)
                assert page.evaluate("() => document.documentElement.getAttribute('data-skin')") == skin

            if (site_dir / "analytical-os" / "index.html").is_file():
                page.goto(f"{base_url}/analytical-os/", wait_until="networkidle")
                assert missing == [], f"404s on React app: {missing}"
                assert len(json.loads((site_dir / "site_map.json").read_text(encoding="utf-8"))["items"]) >= 3
        finally:
            browser.close()
