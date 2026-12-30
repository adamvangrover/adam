"""Unit tests for Workstation Pages integration, Tutorials Hub, Showcase overhaul, and zero-orphan archive index."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_pages_site", ROOT / "scripts" / "build_pages_site.py")
site = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(site)

FORBIDDEN_CDNS = ("fonts.googleapis.com", "cdn.jsdelivr.net", "cdnjs.cloudflare.com", "unpkg.com", "cdn.tailwindcss.com")


def test_showcase_and_tutorials_use_shared_shell_zero_cdn_and_zero_innerhtml():
    targets = [
        ROOT / "showcase" / "index.html",
        ROOT / "public" / "tutorials" / "index.html",
        ROOT / "public" / "tutorials" / "credit-lmt-walkthrough.html",
        ROOT / "public" / "tutorials" / "portfolio-barbell-walkthrough.html",
        ROOT / "public" / "tutorials" / "slm-airgap-walkthrough.html",
    ]
    for path in targets:
        html_text = path.read_text(encoding="utf-8")
        assert "shared/ui/adam_tokens.css" in html_text, f"{path} missing adam_tokens.css"
        assert "shared/ui/adam_shell.js" in html_text, f"{path} missing adam_shell.js"
        assert "<main " in html_text, f"{path} missing <main> landmark"
        assert "innerHTML" not in html_text, f"{path} must avoid innerHTML"
        for cdn in FORBIDDEN_CDNS:
            assert cdn not in html_text, f"Forbidden CDN {cdn} found in {path}"


def test_full_pages_build_indexes_workstation_tutorials_and_zero_orphans(tmp_path):
    out = tmp_path / "site"
    skip_npm = (ROOT / "analytical-os-template" / "dist").is_dir()
    site_map, _ = site.build(ROOT, out, skip_npm=skip_npm, deterministic=True)

    by_path = {it["path"]: it for it in site_map["items"]}
    for expected in (
        "workstation/index.html",
        "workstation/afos_workstation_full.html",
        "workstation/afos_workstation_airgap.html",
        "tutorials/index.html",
        "tutorials/credit-lmt-walkthrough.html",
        "tutorials/portfolio-barbell-walkthrough.html",
        "tutorials/slm-airgap-walkthrough.html",
        "directory/archive.html",
    ):
        assert expected in by_path, f"Missing expected site_map entry: {expected}"
        assert by_path[expected]["orphanFlag"] is False, f"{expected} should not be orphaned"

    orphans = [it["path"] for it in site_map["items"] if it["orphanFlag"]]
    assert orphans == [], f"Expected 0 orphans with Complete Archive Index, got: {orphans[:10]}"

    # Showcase embeds all 3 vector visual assets
    sc = (out / "showcase" / "index.html").read_text(encoding="utf-8")
    for svg in (
        "2026-lookback-regime-map.svg",
        "2027-quarterly-horizon-radar.svg",
        "adam-agui-dual-surface-architecture.svg",
    ):
        assert svg in sc, f"Showcase missing visual asset {svg}"
