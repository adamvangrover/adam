"""Unit tests for PR-01: site_map v2, llms-full.txt, and pure emit_jsonld_prov()."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_pages_site", ROOT / "scripts" / "build_pages_site.py")
site = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(site)


def test_site_map_v2_preserves_v1_keys_and_adds_v2_fields(tmp_path):
    out = tmp_path / "site"
    skip_npm = (ROOT / "analytical-os-template" / "dist").is_dir()
    site_map, _ = site.build(ROOT, out, skip_npm=skip_npm, deterministic=True)

    # v1 top-level keys preserved
    for key in ("generatedAt", "basePath", "featured", "items"):
        assert key in site_map
    assert site_map["basePath"] == "/adam/"

    # v2 additive top-level key
    assert site_map["schemaVersion"] == "2.0.0"

    # Per-item v1 + v2 keys
    assert site_map["items"]
    for item in site_map["items"]:
        for v1_key in ("title", "archetype", "category", "path", "mtime", "skins"):
            assert v1_key in item
        for v2_key in ("series", "status", "editorialTag", "prevNext", "relatedAssets", "orphanFlag"):
            assert v2_key in item
        assert isinstance(item["series"], str) and item["series"]
        assert item["status"] in {"active", "legacy", "archived", "stale", "errata"}
        assert isinstance(item["prevNext"], dict)
        assert set(item["prevNext"].keys()) == {"prev", "next"}
        assert isinstance(item["relatedAssets"], list)
        assert isinstance(item["orphanFlag"], bool)

    # Canonical epistemic tags preserved in ag-ui.json
    ag_ui = json.loads((out / "ag-ui.json").read_text(encoding="utf-8"))
    assert ag_ui["agent"]["validEpistemicTags"] == [
        "LIVE_OBSERVED",
        "STRESS_SIM_TAIL",
        "FEED_REQ",
        "API_HYDRATE",
    ]
    assert ag_ui["endpoints"]["llmsFullTxt"] == "llms-full.txt"

    # eval_traces.json remains valid JSON
    eval_traces = json.loads((out / "eval_traces.json").read_text(encoding="utf-8"))
    assert eval_traces["records"]


def test_llms_txt_and_llms_full_txt_emitted(tmp_path):
    out = tmp_path / "site"
    skip_npm = (ROOT / "analytical-os-template" / "dist").is_dir()
    site_map, _ = site.build(ROOT, out, skip_npm=skip_npm, deterministic=True)

    llms_txt = (out / "llms.txt").read_text(encoding="utf-8")
    llms_full = (out / "llms-full.txt").read_text(encoding="utf-8")

    assert "/adam/llms-full.txt" in llms_txt
    assert "/adam/site_map.json" in llms_txt
    assert "/adam/eval_traces.json" in llms_txt
    assert "## Machine Catalog Inventory (site_map.json v2)" in llms_full
    assert f"indexedSurfaces: {len(site_map['items'])}" in llms_full
    assert "LIVE_OBSERVED, STRESS_SIM_TAIL, FEED_REQ, API_HYDRATE" in llms_full
    assert "/adam/index.html" in llms_full


def test_report_only_orphan_detection_and_editorial_tag_extraction(tmp_path):
    out = tmp_path / "site"
    (out / "analytical-os").mkdir(parents=True)
    (out / "market-mayhem").mkdir(parents=True)
    (out / "index.html").write_text(
        '<html><head><title>Home</title></head><body><a href="market-mayhem/linked.html">L</a></body></html>',
        encoding="utf-8",
    )
    (out / "analytical-os" / "index.html").write_text("<title>AOS</title>", encoding="utf-8")
    (out / "adam_os_v31_1_portal.html").write_text("<title>Portal</title>", encoding="utf-8")
    (out / "market-mayhem" / "linked.html").write_text(
        '<html data-editorial-tag="[ERRATA]"><head><title>Linked Issue</title></head><body>ok</body></html>',
        encoding="utf-8",
    )
    (out / "market-mayhem" / "orphan.html").write_text(
        '<html data-editorial-tag="[ARCHIVED]"><head><title>Orphan Issue</title></head><body>old</body></html>',
        encoding="utf-8",
    )

    payload = site.generate_site_map(out, [], epoch=1700000000)
    by_path = {it["path"]: it for it in payload["items"]}

    assert by_path["market-mayhem/linked.html"]["orphanFlag"] is False
    assert by_path["market-mayhem/linked.html"]["editorialTag"] == "[ERRATA]"
    assert by_path["market-mayhem/linked.html"]["status"] == "errata"

    assert by_path["market-mayhem/orphan.html"]["orphanFlag"] is True
    assert by_path["market-mayhem/orphan.html"]["editorialTag"] == "[ARCHIVED]"
    assert by_path["market-mayhem/orphan.html"]["status"] == "archived"

    # prevNext wired within market-mayhem series
    assert by_path["market-mayhem/linked.html"]["prevNext"]["next"] == "market-mayhem/orphan.html"
    assert by_path["market-mayhem/orphan.html"]["prevNext"]["prev"] == "market-mayhem/linked.html"


def test_related_assets_retains_generated_machine_endpoints_on_clean_build(tmp_path):
    (tmp_path / "index.html").write_text(
        '<html><body><a href="./ag-ui.json">AG-UI</a><a href="./.well-known/agent.json">Agent Card</a></body></html>',
        encoding="utf-8",
    )
    payload = site.generate_site_map(tmp_path, [], epoch=1798329600)
    by_path = {it["path"]: it for it in payload["items"]}
    assert "ag-ui.json" in by_path["index.html"]["relatedAssets"]
    assert ".well-known/agent.json" in by_path["index.html"]["relatedAssets"]


def test_emit_jsonld_prov_pure_helper():
    doc = site.emit_jsonld_prov(
        title="Market Mayhem — Dec 2026",
        path="market-mayhem/index.html",
        date_published="2026-12-24",
        description="Institutional macro brief",
        series="market-mayhem",
        epistemic_tag="LIVE_OBSERVED",
        editorial_tag="[ERRATA]",
        jsonlogic_version="pdil_v30.next",
        was_derived_from=["archive/raw/market-mayhem/index.html"],
        source_sha256="deadbeef",
    )
    assert doc["@context"]["@vocab"] == "https://schema.org/"
    assert doc["@context"]["prov"] == "http://www.w3.org/ns/prov#"
    assert doc["@type"] == ["Article", "prov:Entity"]
    assert doc["url"] == "https://adamvangrover.github.io/adam/market-mayhem/index.html"
    assert doc["prov:generatedAtTime"] == "2026-12-24"
    assert doc["prov:wasDerivedFrom"] == [
        {"@type": "prov:Entity", "@id": "https://adamvangrover.github.io/adam/archive/raw/market-mayhem/index.html"}
    ]
    prop_map = {p["name"]: p["value"] for p in doc["additionalProperty"]}
    assert prop_map["epistemicTag"] == "LIVE_OBSERVED"
    assert prop_map["editorialTag"] == "[ERRATA]"
    assert prop_map["sourceSha256"] == "deadbeef"

    tag = site.emit_jsonld_prov(
        title="Test </script> Escape",
        path="catalog/index.html",
        date_published="2026-12-24",
        as_script_tag=True,
    )
    assert tag.startswith('<script type="application/ld+json">')
    assert "</script>" in tag
    assert "<\\/script>" in tag

    with pytest.raises(ValueError, match="Unsupported epistemic_tag"):
        site.emit_jsonld_prov(title="Bad", path="a.html", date_published="2026-12-24", epistemic_tag="[ERRATA]")

    with pytest.raises(ValueError, match="escapes /adam/"):
        site.emit_jsonld_prov(title="Escape", path="../secret.html", date_published="2026-12-24")
