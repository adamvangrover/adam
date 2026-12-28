"""Unit tests for PR-03: launchpad template, directory/index.html, and catalog/index.html."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_pages_site", ROOT / "scripts" / "build_pages_site.py")
site = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(site)


def test_launchpad_template_preserves_placeholders_and_anchors():
    tmpl = (ROOT / "scripts" / "templates" / "launchpad.html").read_text(encoding="utf-8")
    assert "{{BUILD_DATE}}" in tmpl
    assert "shared/ui/adam_tokens.css" in tmpl
    assert "shared/ui/adam_print.css" in tmpl
    assert "shared/ui/adam_shell.js" in tmpl
    for anchor in (
        'id="hero-market-mayhem"',
        'id="hero-fortress-hunt"',
        'id="overlay-cmdk"',
        'id="overlay-feedback"',
        'id="overlay-eval"',
        'href="directory/"',
        'href="catalog/"',
    ):
        assert anchor in tmpl, f"Missing expected anchor/control: {anchor}"


def test_directory_and_catalog_staged_and_valid(tmp_path):
    out = tmp_path / "site"
    skip_npm = (ROOT / "analytical-os-template" / "dist").is_dir()
    site_map, _ = site.build(ROOT, out, skip_npm=skip_npm, deterministic=True)

    # Launchpad rendered with BUILD_DATE substituted
    root_html = (out / "index.html").read_text(encoding="utf-8")
    assert "{{BUILD_DATE}}" not in root_html

    # Directory page: cross-links, facets, zero-JS fallback, zero innerHTML
    dir_html = (out / "directory" / "index.html").read_text(encoding="utf-8")
    assert "../market-mayhem/" in dir_html
    assert "../fortress-hunt/" in dir_html
    assert "../outlook-2027/" in dir_html
    assert "../analytical-os/" in dir_html
    assert "../catalog/" in dir_html
    assert "<noscript>" in dir_html
    assert 'id="dir-topic"' in dir_html
    assert 'id="dir-series"' in dir_html
    assert 'id="dir-status"' in dir_html
    assert "innerHTML" not in dir_html

    # Catalog page: JSON-LD preview + links to all machine endpoints
    cat_html = (out / "catalog" / "index.html").read_text(encoding="utf-8")
    for target in (
        "../site_map.json",
        "../llms.txt",
        "../llms-full.txt",
        "../eval_traces.json",
        "../ag-ui.json",
    ):
        assert target in cat_html, f"Missing machine endpoint link {target}"
    m = re.search(r'<script[^>]+type="application/ld\+json"[^>]*>(.*?)</script>', cat_html, re.S)
    assert m, "Catalog missing JSON-LD script block"
    jsonld = json.loads(m.group(1))
    assert jsonld["@context"]["@vocab"] == "https://schema.org/"
    assert jsonld["@context"]["prov"] == "http://www.w3.org/ns/prov#"
    assert "innerHTML" not in cat_html

    # Indexed in site_map.json
    paths = {it["path"] for it in site_map["items"]}
    assert "directory/index.html" in paths
    assert "catalog/index.html" in paths
