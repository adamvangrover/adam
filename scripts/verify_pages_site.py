#!/usr/bin/env python3
"""PR-08: Incremental GitHub Pages QA gate.

Delegates deterministic assembly, SHA-256 verification, and path safety to
``scripts/build_pages_site.py`` (no duplication), and adds:
  1. Headless Playwright smoke at 390x844 and 1440x900 on core routes (zero console errors).
  2. HTML5 landmark (<main>) + WCAG AA contrast check on shared/ui/adam_tokens.css.
  3. Orphan-page diff vs site_map.json.
  4. Strict broken-link and ``..``-escape enforcement under ``/adam/``.
  5. Strict JSON validation of ``_site/api/*.json``, ``eval_traces.json``, ``ag-ui.json``, ``site_map.json``.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import tempfile
import threading
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_pages_site as bps  # noqa: E402
from shared.ui.svg_library import wcag_contrast_ratio  # noqa: E402

SMOKE_ROUTES: tuple[str, ...] = (
    "/adam/",
    "/adam/directory/",
    "/adam/catalog/",
    "/adam/market-mayhem/",
    "/adam/fortress-hunt/",
)

LANDMARK_TARGETS: tuple[str, ...] = (
    "index.html",
    "directory/index.html",
    "catalog/index.html",
    "fortress-hunt/index.html",
    "api/index.html",
)

VIEWPORTS: tuple[tuple[int, int], ...] = (
    (390, 844),
    (1440, 900),
)


class _LandmarkAndLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.has_main = False
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = dict(attrs)
        if t == "main" or attr_map.get("role") == "main":
            self.has_main = True
        if t in ("a", "link", "script", "img"):
            for k in ("href", "src"):
                val = attr_map.get(k)
                if val:
                    self.links.append(val)


def validate_json_surfaces(site_dir: Path) -> list[str]:
    """Strictly validate _site/api/*.json, eval_traces.json, ag-ui.json, and site_map.json."""
    errors: list[str] = []

    for rel in ("site_map.json", "eval_traces.json", "ag-ui.json"):
        p = site_dir / rel
        if not p.is_file():
            errors.append(f"Missing required JSON surface: {rel}")
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {rel}: {exc}")
            continue
        if rel == "site_map.json":
            if "items" not in data or "schemaVersion" not in data:
                errors.append("site_map.json missing required v2 keys (schemaVersion, items)")
        elif rel == "ag-ui.json":
            if not isinstance(data, dict):
                errors.append("ag-ui.json must be a JSON object")

    api_dir = site_dir / "api"
    expected_api = (
        "prompts_index.json",
        "models_index.json",
        "track_record_summary.json",
        "a2a_inbox_status.json",
    )
    for name in expected_api:
        p = api_dir / name
        if not p.is_file():
            errors.append(f"Missing required read-only API endpoint: api/{name}")
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in api/{name}: {exc}")
            continue
        for key in ("schema_version", "as_of", "read_only"):
            if key not in payload:
                errors.append(f"api/{name} missing required key: {key}")
        if payload.get("read_only") is not True:
            errors.append(f"api/{name} must declare read_only=true")
    return errors


def validate_landmarks_and_wcag(site_dir: Path) -> list[str]:
    """Check HTML5 <main> landmarks and WCAG AA contrast ratios on shared/ui/adam_tokens.css."""
    errors: list[str] = []
    for rel in LANDMARK_TARGETS:
        p = site_dir / rel
        if not p.is_file():
            errors.append(f"Missing landmark target: {rel}")
            continue
        parser = _LandmarkAndLinkParser()
        parser.feed(p.read_text(encoding="utf-8", errors="replace"))
        if not parser.has_main:
            errors.append(f"Missing <main> HTML5 landmark in {rel}")

    tokens_css = site_dir / "shared" / "ui" / "adam_tokens.css"
    if not tokens_css.is_file():
        errors.append("Missing staged shared/ui/adam_tokens.css")
    else:
        css_text = tokens_css.read_text(encoding="utf-8")
        # Extract key dark/light theme hex pairs and check WCAG AA thresholds
        bg_dark = _extract_css_hex(css_text, "--adam-bg", "#0B0E14")
        fg_dark = _extract_css_hex(css_text, "--adam-fg", "#F3F6FC")
        muted_dark = _extract_css_hex(css_text, "--adam-fg-muted", "#A7B4C9")
        if wcag_contrast_ratio(fg_dark, bg_dark) < 7.0:
            errors.append(f"Primary dark contrast below 7.0:1 ({fg_dark} on {bg_dark})")
        if wcag_contrast_ratio(muted_dark, bg_dark) < 4.5:
            errors.append(f"Body muted dark contrast below 4.5:1 ({muted_dark} on {bg_dark})")
    return errors


def _extract_css_hex(css: str, var_name: str, default: str) -> str:
    m = re.search(rf"{re.escape(var_name)}\s*:\s*(#[0-9A-Fa-f]{{6}})", css)
    return m.group(1) if m else default


def validate_strict_links_and_orphans(site_dir: Path) -> tuple[list[str], dict[str, Any]]:
    """Invoke existing run_path_safety_pass + enforce strict /adam/ link confinement & orphan diff."""
    errors: list[str] = []
    site_map_path = site_dir / "site_map.json"
    site_map = json.loads(site_map_path.read_text(encoding="utf-8")) if site_map_path.is_file() else {"items": []}

    # Reuse existing path safety pass (no duplication)
    try:
        bps.run_path_safety_pass(site_dir, site_map, check_existence=True)
    except (SystemExit, ValueError) as exc:
        errors.append(f"run_path_safety_pass failed: {exc}")

    # Strict ..-escape check on new PR-03/07 HTML index surfaces
    for rel in ("index.html", "directory/index.html", "catalog/index.html", "api/index.html"):
        p = site_dir / rel
        if not p.is_file():
            continue
        parser = _LandmarkAndLinkParser()
        parser.feed(p.read_text(encoding="utf-8", errors="replace"))
        base_parent = p.parent.resolve()
        site_root_resolved = site_dir.resolve()
        for raw_url in parser.links:
            u = raw_url.split("#", 1)[0].split("?", 1)[0].strip()
            if not u or u.startswith(("http://", "https://", "mailto:", "tel:", "data:", "javascript:")):
                continue
            if u.startswith("/adam/"):
                target = (site_root_resolved / u[len("/adam/"):].lstrip("/")).resolve()
            elif u.startswith("/"):
                errors.append(f"Unconfined root-relative link {raw_url!r} in {rel} (must stay under /adam/)")
                continue
            else:
                target = (base_parent / u).resolve()
            try:
                target.relative_to(site_root_resolved)
            except ValueError:
                errors.append(f"Path escape via '..' ({raw_url!r}) in {rel}")
                continue
            if not (target.is_file() or (target.is_dir() and (target / "index.html").is_file())):
                errors.append(f"Broken link {raw_url!r} in {rel}")

    items = site_map.get("items", []) if isinstance(site_map, dict) else []
    orphans = [it.get("path") for it in items if isinstance(it, dict) and it.get("orphanFlag")]
    report = {
        "indexed_surfaces": len(items),
        "orphan_count": len(orphans),
        "orphan_sample": orphans[:10],
    }
    return errors, report


def run_playwright_smoke(site_dir: Path) -> list[str]:
    """Run headless Playwright smoke at 390x844 and 1440x900 under /adam/, asserting zero console errors."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return ["Playwright not installed (pass --skip-playwright when running without Playwright)."]

    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="adam_pages_qa_") as tmpdir:
        tmp_root = Path(tmpdir)
        os.symlink(site_dir.resolve(), tmp_root / "adam")

        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_root))

        class _QuietServer(socketserver.TCPServer):
            allow_reuse_address = True

        with _QuietServer(("127.0.0.1", 0), handler) as httpd:
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as p:
                    browser = p.chromium.launch(headless=True)
                    for width, height in VIEWPORTS:
                        context = browser.new_context(viewport={"width": width, "height": height})
                        page = context.new_page()
                        for route in SMOKE_ROUTES:
                            console_errs: list[str] = []
                            page_errs: list[str] = []
                            page.on("console", lambda msg, errs=console_errs: errs.append(msg.text) if msg.type == "error" else None)
                            page.on("pageerror", lambda exc, errs=page_errs: errs.append(str(exc)))
                            resp = page.goto(f"http://127.0.0.1:{port}{route}", wait_until="networkidle", timeout=15000)
                            if resp is None or resp.status != 200:
                                errors.append(f"HTTP {resp.status if resp else 'ERR'} on {route} at {width}x{height}")
                            if console_errs:
                                errors.append(f"Console errors on {route} at {width}x{height}: {console_errs}")
                            if page_errs:
                                errors.append(f"Page errors on {route} at {width}x{height}: {page_errs}")
                        context.close()
                    browser.close()
            finally:
                httpd.shutdown()
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Incremental GitHub Pages QA gate.")
    parser.add_argument("--site", type=Path, default=REPO_ROOT / "_site", help="Path to built _site directory.")
    parser.add_argument("--rebuild", action="store_true", help="Invoke build_pages_site.py --deterministic --verify-hash first.")
    parser.add_argument("--skip-playwright", action="store_true", help="Skip headless Playwright browser smoke.")
    args = parser.parse_args(argv)

    if args.rebuild:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_pages_site.py"),
            "--out",
            str(args.site),
            "--deterministic",
            "--verify-hash",
        ]
        if (REPO_ROOT / "analytical-os-template" / "dist").is_dir():
            cmd.append("--skip-npm")
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        if proc.returncode != 0:
            print("FAIL: build_pages_site.py --deterministic --verify-hash failed.", file=sys.stderr)
            return proc.returncode

    all_errors: list[str] = []
    all_errors.extend(validate_json_surfaces(args.site))
    all_errors.extend(validate_landmarks_and_wcag(args.site))
    link_errors, orphan_report = validate_strict_links_and_orphans(args.site)
    all_errors.extend(link_errors)

    if not args.skip_playwright:
        all_errors.extend(run_playwright_smoke(args.site))

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"PASS: Pages QA gate verified {args.site} "
        f"(surfaces={orphan_report['indexed_surfaces']}, orphans={orphan_report['orphan_count']}, "
        f"playwright={'skipped' if args.skip_playwright else 'ok'})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
