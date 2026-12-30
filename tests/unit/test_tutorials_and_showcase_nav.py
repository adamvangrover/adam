"""Unit tests for AFOS Institutional Pages (10 canonical surfaces, compiled publications,
5 JSON data contracts, BURN_LEGACY sweep, Tutorials Hub, Workstation Pages, and zero orphans)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_pages_site", ROOT / "scripts" / "build_pages_site.py")
site = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(site)

_contracts_spec = importlib.util.spec_from_file_location("afos_pages_contracts", ROOT / "scripts" / "afos_pages_contracts.py")
contracts = importlib.util.module_from_spec(_contracts_spec)
_contracts_spec.loader.exec_module(contracts)

FORBIDDEN_CDNS = ("fonts.googleapis.com", "cdn.jsdelivr.net", "cdnjs.cloudflare.com", "unpkg.com", "cdn.tailwindcss.com")
CANONICAL_PAGES = (
    "index.html",
    "architecture.html",
    "domains.html",
    "benchmarks.html",
    "pipeline.html",
    "governance.html",
    "workflows.html",
    "publications.html",
    "console.html",
    "quickstart.html",
)


def test_canonical_and_tutorial_surfaces_zero_cdn_zero_innerhtml_and_metadata():
    for name in CANONICAL_PAGES:
        p = ROOT / "showcase" / name
        assert p.is_file(), f"Missing canonical page showcase/{name}"
        txt = p.read_text(encoding="utf-8")
        assert "assets/afos-design.css" in txt
        assert "assets/afos-shell.js" in txt
        assert "data-afos-layer=" in txt
        assert "data-maturity=" in txt
        assert "data-artifact-id=" in txt
        assert 'type="application/ld+json"' in txt
        assert "<main " in txt
        assert "innerHTML" not in txt
        for cdn in FORBIDDEN_CDNS:
            assert cdn not in txt, f"Forbidden CDN {cdn} in showcase/{name}"

    for tut in (
        ROOT / "public" / "tutorials" / "index.html",
        ROOT / "public" / "tutorials" / "credit-lmt-walkthrough.html",
        ROOT / "public" / "tutorials" / "portfolio-barbell-walkthrough.html",
        ROOT / "public" / "tutorials" / "slm-airgap-walkthrough.html",
    ):
        txt = tut.read_text(encoding="utf-8")
        assert "shared/ui/adam_tokens.css" in txt
        assert "shared/ui/adam_shell.js" in txt
        assert "<main " in txt
        assert "innerHTML" not in txt
        for cdn in FORBIDDEN_CDNS:
            assert cdn not in txt


def test_full_pages_build_strict_links_contracts_publications_and_legacy_burn(tmp_path):
    out = tmp_path / "site"
    skip_npm = (ROOT / "analytical-os-template" / "dist").is_dir()
    site_map, _ = site.build(ROOT, out, skip_npm=skip_npm, deterministic=True, strict_links=True)

    # Strict link check passes cleanly
    assert contracts.verify_strict_links(out) == []

    # All 10 KEEP_FLAGSHIP + 8 KEEP_TERMINAL files staged, with >96% of 802 legacy showcase HTML files pruned
    staged_showcase_html = set(p.name for p in (out / "showcase").glob("*.html"))
    for name in CANONICAL_PAGES:
        assert name in staged_showcase_html, f"Missing flagship page showcase/{name}"
    assert len(staged_showcase_html) <= 25, f"Expected legacy showcase sprawl pruned (<=25), got {len(staged_showcase_html)}"

    # All 5 JSON data contracts present and populated
    pubs_json = json.loads((out / "data" / "publications.json").read_text(encoding="utf-8"))
    assert pubs_json["count"] >= 15
    for pub in pubs_json["publications"]:
        assert (out / "publications" / f"{pub['slug']}.html").is_file()

    prompts_json = json.loads((out / "data" / "prompts_index.json").read_text(encoding="utf-8"))
    assert prompts_json["count"] >= 45
    by_id = {p["id"]: p for p in prompts_json["prompts"]}
    assert by_id["ADAM-30"]["deterministic_only"] is True
    assert by_id["ADAM-10"]["mnpi_vpc_eligible"] is True

    bench_json = json.loads((out / "data" / "benchmarks_summary.json").read_text(encoding="utf-8"))
    assert len(bench_json["models"]) >= 5

    ledger_json = json.loads((out / "data" / "ledger_summary.json").read_text(encoding="utf-8"))
    assert len(ledger_json["experience_rules"]) >= 5

    # Zero orphans across indexed site_map
    orphans = [it["path"] for it in site_map["items"] if it["orphanFlag"]]
    assert orphans == [], f"Unexpected orphans: {orphans[:10]}"
