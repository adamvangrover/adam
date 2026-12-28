"""Unit tests for PR-02: shared/ui/ design system, WCAG contrast, and shell staging."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED_UI = ROOT / "shared" / "ui"

_svg_spec = importlib.util.spec_from_file_location("svg_library", SHARED_UI / "svg_library.py")
svg_lib = importlib.util.module_from_spec(_svg_spec)
_svg_spec.loader.exec_module(svg_lib)

_site_spec = importlib.util.spec_from_file_location("build_pages_site", ROOT / "scripts" / "build_pages_site.py")
site = importlib.util.module_from_spec(_site_spec)
_site_spec.loader.exec_module(site)

CDN_PATTERNS = (
    "fonts.googleapis.com",
    "cdn.jsdelivr.net",
    "cdnjs.cloudflare.com",
    "unpkg.com",
    "cdn.tailwindcss.com",
)


def _extract_css_vars(css_text: str, selector: str) -> dict[str, str]:
    pattern = re.escape(selector) + r"\s*\{([^}]*)\}"
    m = re.search(pattern, css_text, re.S)
    assert m, f"Missing CSS block for {selector}"
    return dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", m.group(1)))


def test_shared_ui_files_exist_and_zero_cdn_deps():
    expected = ("adam_tokens.css", "adam_print.css", "adam_icons.svg", "svg_library.py", "adam_shell.js")
    for name in expected:
        p = SHARED_UI / name
        assert p.is_file(), f"Missing {p}"
        text = p.read_text(encoding="utf-8")
        for cdn in CDN_PATTERNS:
            assert cdn not in text, f"Forbidden CDN {cdn} found in {name}"


def test_obsidian_slate_and_editorial_light_wcag_contrast():
    css = (SHARED_UI / "adam_tokens.css").read_text(encoding="utf-8")
    dark = _extract_css_vars(css, ':root,\n[data-theme="dark"]')
    light = _extract_css_vars(css, '[data-theme="light"]')

    assert dark["--adam-bg"].upper() == "#0B0E14"
    assert dark["--adam-accent-gold"].upper() == "#C8A24A"
    assert dark["--adam-accent-emerald"].upper() == "#10B981"

    # WCAG AA: >= 4.5:1 body text, >= 7:1 primary text on both themes
    for name, palette in (("dark", dark), ("light", light)):
        bg = palette["--adam-bg"].strip()
        primary = palette["--adam-text-primary"].strip()
        body = palette["--adam-text-body"].strip()
        muted = palette["--adam-text-muted"].strip()
        gold = palette["--adam-accent-gold"].strip()
        emerald = palette["--adam-accent-emerald"].strip()

        assert svg_lib.wcag_contrast_ratio(primary, bg) >= 7.0, f"{name} primary contrast < 7:1"
        assert svg_lib.wcag_contrast_ratio(body, bg) >= 4.5, f"{name} body contrast < 4.5:1"
        assert svg_lib.wcag_contrast_ratio(muted, bg) >= 4.5, f"{name} muted contrast < 4.5:1"
        assert svg_lib.wcag_contrast_ratio(gold, bg) >= 4.5, f"{name} gold accent contrast < 4.5:1"
        assert svg_lib.wcag_contrast_ratio(emerald, bg) >= 4.5, f"{name} emerald accent contrast < 4.5:1"


def test_print_css_and_svg_library():
    print_css = (SHARED_UI / "adam_print.css").read_text(encoding="utf-8")
    assert "@page" in print_css
    assert "@media print" in print_css

    icons_svg = (SHARED_UI / "adam_icons.svg").read_text(encoding="utf-8")
    assert 'id="adam-emblem"' in icons_svg
    assert "//A:" in icons_svg

    emblem = svg_lib.render_emblem()
    assert 'role="img"' in emblem and "//A:" in emblem
    flow = svg_lib.render_flow_diagram(["Ingest", "PDIL <Gate>", "Seal"], title="Pipeline")
    assert 'role="img"' in flow and 'aria-label="Pipeline"' in flow and "PDIL &lt;Gate&gt;" in flow


def test_shell_js_security_and_base_confinement():
    js = (SHARED_UI / "adam_shell.js").read_text(encoding="utf-8")
    assert 'window.__ADAM_BASE__) || "/adam/"' in js
    assert "site_map.json" in js
    assert "innerHTML" not in js
    assert "eval(" not in js
    assert "new Function" not in js


def test_shared_ui_staged_into_site(tmp_path):
    out = tmp_path / "site"
    skip_npm = (ROOT / "analytical-os-template" / "dist").is_dir()
    site.build(ROOT, out, skip_npm=skip_npm, deterministic=True)
    for name in ("adam_tokens.css", "adam_print.css", "adam_icons.svg", "adam_shell.js"):
        assert (out / "shared" / "ui" / name).is_file()
