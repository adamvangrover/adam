"""Unit tests for PR-6 deterministic GitHub Pages build pipeline and frontend-os bundle profile."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import build_adam, build_pages_site

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_deterministic_pages_build_and_hash_reproducibility(tmp_path: Path):
    out1 = tmp_path / "site1"
    out2 = tmp_path / "site2"
    r1 = build_pages_site.build_site(REPO_ROOT, out_dir=out1, deterministic=True, skip_npm=True, include_heavy=False)
    r2 = build_pages_site.build_site(REPO_ROOT, out_dir=out2, deterministic=True, skip_npm=True, include_heavy=False)
    assert r1["tree_sha256"] == r2["tree_sha256"]
    assert (out1 / ".nojekyll").exists()
    assert (out1 / "index.html").exists()
    assert (out1 / "dossiers" / "market-mayhem-dossier.html").exists()

    smap = json.loads((out1 / "site_map.json").read_text(encoding="utf-8"))
    assert "featured" in smap
    assert "market_mayhem" in smap["featured"]
    assert "fortress_hunt" in smap["featured"]
    assert len(smap["skins"]) == 5

    traces = json.loads((out1 / "eval_traces.json").read_text(encoding="utf-8"))
    assert len(traces["traces"]) >= 1


def test_path_safety_rejects_escape_above_adam_subpath(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    bad = tmp_path / "sub" / "bad.html"
    bad.write_text('<a href="../../escape.html">bad</a>', encoding="utf-8")
    violations = build_pages_site.verify_path_safety(tmp_path)
    assert len(violations) == 1
    assert "escapes above /adam/" in violations[0]


def test_market_mayhem_pagination_when_oversized(tmp_path: Path):
    src = tmp_path / "mm_src"
    dst = tmp_path / "mm_dst"
    src.mkdir()
    for i in range(60):
        (src / f"item_{i:03d}.html").write_text(f"<p>{i}</p>", encoding="utf-8")
    copied = build_pages_site._paginate_market_mayhem(src, dst, page_size=25)
    assert copied == 60
    assert (dst / "page-1.html").exists()
    assert (dst / "page-3.html").exists()


def test_frontend_os_bundle_profile(tmp_path: Path):
    out = build_adam.build_frontend_os_bundle(tmp_path / "bundle", skip_npm=True, include_heavy=False)
    assert (out / "_site" / "index.html").exists()
    assert (out / "Dockerfile").exists()
    assert (out / "nginx.conf").exists()
    assert "/adam/" in (out / "nginx.conf").read_text(encoding="utf-8")
    assert "nginx" in (out / "Dockerfile").read_text(encoding="utf-8")
