"""Unit tests for PR-06: Tier A legacy HTML refresh (strict allowlist <= 15)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("refresh_legacy_html", ROOT / "scripts" / "refresh_legacy_html.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_allowlist_bounds_and_lane_isolation():
    assert 1 <= len(mod.TIER_A_ALLOWLIST) <= 15
    for rel in mod.TIER_A_ALLOWLIST:
        assert not any(rel.startswith(p) for p in mod.FORBIDDEN_PREFIXES), rel
        assert rel != "adam_os_v31_1_portal.html"


def test_tier_a_legacy_pages_pass_check_and_preserve_timestamps():
    errors = mod.check_refresh(ROOT)
    assert errors == [], f"Tier A legacy check failed: {errors}"

    # Verify original timestamps and content were preserved
    b1 = (ROOT / "briefings" / "fortress_hunt_20261027.html").read_text(encoding="utf-8")
    assert "Tuesday, Oct 27, 2026" in b1
    assert "75/25 BARBELL ACTIVE" in b1
    assert "cdn.tailwindcss.com" not in b1


def test_markdown_table_and_ascii_flowbox_converters():
    md = "| Ticker | Price | Yield |\n|---|---:|---:|\n| VVR | $2.80 | 11.67% |\n| MU | $760.19 | 0.50% |"
    table_html = mod.markdown_table_to_semantic_html(md, caption="Quotes")
    assert '<table class="adam-table"' in table_html
    assert 'tabular-nums' in table_html
    assert "$2.80" in table_html
    assert "11.67%" in table_html

    svg = mod.ascii_flowbox_to_svg("[Ingest] -> [PDIL Gate] -> [Publish]", label="Pipeline flow")
    assert '<svg ' in svg
    assert 'role="img"' in svg
    assert 'aria-label="Pipeline flow"' in svg
    assert "PDIL Gate" in svg
