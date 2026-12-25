"""Unit tests for deterministic GitHub Pages build (`scripts/build_pages_site.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import build_pages_site as bps  # noqa: E402

VALID_EPISTEMIC = {"LIVE_OBSERVED", "STRESS_SIM_TAIL", "FEED_REQ", "API_HYDRATE"}


def _walk_epistemic(obj):
    if isinstance(obj, dict):
        if "epistemic" in obj:
            yield obj["epistemic"]
        for v in obj.values():
            yield from _walk_epistemic(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_epistemic(item)


def test_deterministic_pages_build_and_hash_parity(tmp_path: Path):
    dist_dir = REPO_ROOT / "analytical-os-template" / "dist"
    skip_npm = dist_dir.is_dir()

    out_a = tmp_path / "site_a"
    out_b = tmp_path / "site_b"

    site_map_a, dossiers_a = bps.build(REPO_ROOT, out_a, skip_npm=skip_npm, deterministic=True)
    site_map_b, _ = bps.build(REPO_ROOT, out_b, skip_npm=True, deterministic=True)

    assert len(dossiers_a) >= 1
    assert (out_a / ".nojekyll").is_file()
    assert (out_a / "ide" / "jules_ide.html").is_file()
    assert (out_a / "navigator" / "index.html").is_file()
    assert (out_a / "outlook-2027" / "index.html").is_file()
    assert (out_a / "dossiers" / "year-end-2026-outlook-2027.html").is_file()
    assert (out_a / "ag-ui.json").is_file()
    assert (out_a / ".well-known" / "agent.json").is_file()
    assert (out_a / "llms.txt").is_file()
    for svg in (
        "2026-lookback-regime-map.svg",
        "2027-quarterly-horizon-radar.svg",
        "adam-agui-dual-surface-architecture.svg",
    ):
        assert (out_a / "assets" / "visuals" / svg).is_file()

    # Byte-identical SHA-256 across two consecutive deterministic builds
    assert bps.compute_site_hash(out_a) == bps.compute_site_hash(out_b)

    # site_map.json schema & no ../ escapes
    raw_map = (out_a / "site_map.json").read_text(encoding="utf-8")
    assert "../" not in raw_map
    assert site_map_a["basePath"] == "/adam/"
    assert "outlook_2027" in site_map_a["featured"]
    paths = {it["path"]: it for it in site_map_a["items"]}
    assert "outlook-2027/" in paths
    assert "ide/jules_ide.html" in paths
    assert paths["ide/jules_ide.html"]["archetype"] == "ide"
    assert paths["ide/jules_ide.html"]["skins"] is True
    assert "navigator/index.html" in paths

    # AG-UI manifest structure & no ../ escapes
    raw_agui = (out_a / "ag-ui.json").read_text(encoding="utf-8")
    assert "../" not in raw_agui
    agui = json.loads(raw_agui)
    assert agui["protocol"] == "ag-ui/1.0"
    assert len(agui["tools"]) >= 4
    assert len(agui["evergreenVisuals"]) == 3

    # Cartridge validates against schema & epistemic tags are strictly in the allowed set
    schema = json.loads((REPO_ROOT / "assets" / "cartridges" / "schema.json").read_text(encoding="utf-8"))
    cart = json.loads((out_a / "assets" / "cartridges" / "finance-macro.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=cart, schema=schema)
    tags = list(_walk_epistemic(cart))
    assert tags and all(t in VALID_EPISTEMIC for t in tags)
