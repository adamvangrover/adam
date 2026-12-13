"""Playwright E2E tests for ADAM OS Pages _site/ served under /adam/ subpath."""

from __future__ import annotations

import functools
import http.server
import json
import os
import threading
from pathlib import Path

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SKINS = ["obsidian-quant", "cyber-retro-95", "swiss-editorial", "phosphor-terminal", "spatial-glass"]


def _launch_chromium(p):
    try:
        return p.chromium.launch()
    except playwright_sync.Error as exc:
        if "Executable doesn't exist" in str(exc) and os.environ.get("CI_REQUIRE_PLAYWRIGHT") != "1":
            pytest.skip("Playwright Chromium browser binary not installed in this environment")
        raise


class _SubpathHandler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/adam/"):
            path = "/" + clean[len("/adam/") :]
        elif clean == "/adam":
            path = "/"
        return super().translate_path(path)

    def log_message(self, format, *args):  # noqa: A002
        pass


@pytest.fixture(scope="module")
def pages_server(tmp_path_factory: pytest.TempPathFactory):
    from scripts import build_pages_site

    site_dir = REPO_ROOT / "_site"
    if not (site_dir / "index.html").exists():
        site_dir = tmp_path_factory.mktemp("adam_site")
        build_pages_site.build_site(REPO_ROOT, out_dir=site_dir, deterministic=True, skip_npm=True, include_heavy=False)

    handler = functools.partial(_SubpathHandler, directory=str(site_dir))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/adam/", site_dir
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_launchpad_subpath_zero_404s_skins_cmdk_eval_feedback(pages_server):
    base_url, _ = pages_server
    with playwright_sync.sync_playwright() as p:
        browser = _launch_chromium(p)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        not_found: list[str] = []
        page.on("response", lambda r: not_found.append(r.url) if r.status == 404 else None)

        page.goto(base_url, wait_until="networkidle")
        assert not not_found, f"404s under /adam/: {not_found}"

        # 5-skin switching
        sel = page.locator("[data-skin-switcher]").first
        if sel.count() > 0:
            for skin in SKINS:
                sel.select_option(skin)
                assert page.locator("html").get_attribute("data-skin") == skin

        # Cmd+K palette (if launchpad template rendered)
        if page.locator("#open-cmdk").count() > 0:
            page.locator("#open-cmdk").click()
            assert page.locator("[data-cmdk-modal]").is_visible()
            page.keyboard.press("Escape")

        # Eval drawer
        if page.locator("#open-eval").count() > 0:
            page.locator("#open-eval").click()
            assert page.locator("[data-eval-drawer]").is_visible()
            page.keyboard.press("Escape")

        # 5-channel Feedback dispatch
        if page.locator("#open-feedback").count() > 0:
            page.locator("#open-feedback").click()
            assert page.locator("[data-feedback-drawer]").is_visible()
            assert page.locator("[data-feedback-channel]").count() == 5
            page.keyboard.press("Escape")

        # Reduced-motion ticker pause
        page.emulate_media(reduced_motion="reduce")
        ticker = page.locator(".ticker-track, .adam-ticker-track").first
        if ticker.count() > 0:
            anim = ticker.evaluate("el => getComputedStyle(el).animationName")
            assert anim == "none"

        browser.close()


def test_portal_hydrator_skins_chart_and_responsive(pages_server):
    base_url, site_dir = pages_server
    if not (site_dir / "adam_os_v31_1_portal.html").exists():
        pytest.skip("Portal HTML not present in _site (PR-3 not yet merged)")

    with playwright_sync.sync_playwright() as p:
        browser = _launch_chromium(p)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto(base_url + "adam_os_v31_1_portal.html", wait_until="domcontentloaded")

        # 5-skin switching on portal
        for skin in SKINS:
            page.locator("#skin-select").select_option(skin)
            assert page.locator("html").get_attribute("data-skin") == skin

        # Hydrator reject invalid JSON
        page.locator('[data-ws="hydrator"]').click()
        page.locator("#hydrator-input").fill('{"meta": {"id": ""}, "ticker": null}')
        page.locator("#hydrator-apply").click()
        assert "REJECTED" in page.locator("#hydrator-status").inner_text()

        # Hydrator accept valid cartridge
        valid = json.loads((REPO_ROOT / "assets" / "cartridges" / "finance-macro.json").read_text(encoding="utf-8"))
        valid["meta"]["id"] = "e2e-swapped-cartridge"
        page.locator("#hydrator-input").fill(json.dumps(valid))
        page.locator("#hydrator-apply").click()
        assert "HYDRATED" in page.locator("#hydrator-status").inner_text()

        # Chart.js canvas non-empty after swap
        page.locator('[data-ws="mayhem"]').click()
        box = page.locator("#portal-mc-chart").bounding_box()
        assert box and box["width"] > 0 and box["height"] > 0

        # <1024px sidebar collapse
        page.set_viewport_size({"width": 900, "height": 800})
        assert not page.locator("#portal-sidebar").is_visible()

        browser.close()
