"""Unit tests for deterministic ADAM OS Pages pipeline, pagination, path safety, and frontend-os bundle."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_deterministic_pages_build_produces_identical_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    site_mod = _load_script("build_pages_site_det", "scripts/build_pages_site.py")
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1797019200")
    out1 = tmp_path / "site1"
    out2 = tmp_path / "site2"

    r1 = site_mod.build_site(REPO_ROOT, out_dir=out1, deterministic=True, skip_npm=True, allow_missing_dist=True)
    r2 = site_mod.build_site(REPO_ROOT, out_dir=out2, deterministic=True, skip_npm=True, allow_missing_dist=True)

    assert r1["build_hash"] == r2["build_hash"]
    assert (out1 / ".nojekyll").is_file()
    assert (out1 / "index.html").is_file()
    assert (out1 / "adam_os_v31_1_portal.html").is_file()
    assert (out1 / "site_map.json").is_file()
    assert (out1 / "eval_traces.json").is_file()

    smap = json.loads((out1 / "site_map.json").read_text(encoding="utf-8"))
    assert "featured" in smap
    assert "market_mayhem" in smap["featured"]
    assert "fortress_hunt" in smap["featured"]


def test_market_mayhem_pagination_splits_oversized_html(tmp_path: Path):
    site_mod = _load_script("build_pages_site_pag", "scripts/build_pages_site.py")
    mm_dir = tmp_path / "exports" / "market_mayhem"
    mm_dir.mkdir(parents=True)
    big_file = mm_dir / "oversized_issue.html"
    big_file.write_text("<html><body>" + ("A" * 5000) + "</body></html>", encoding="utf-8")

    count = site_mod.paginate_market_mayhem(tmp_path, max_bytes=2000)
    assert count == 1
    assert (mm_dir / "oversized_issue_part1.html").is_file()
    assert (mm_dir / "oversized_issue_part2.html").is_file()
    assert "Part 1" in big_file.read_text(encoding="utf-8")


def test_path_safety_rejects_parent_escape_above_base(tmp_path: Path):
    site_mod = _load_script("build_pages_site_sec", "scripts/build_pages_site.py")
    (tmp_path / "index.html").write_text('<a href="../../etc/passwd">escape</a>', encoding="utf-8")
    (tmp_path / "site_map.json").write_text(json.dumps({"items": [], "featured": {}}), encoding="utf-8")
    (tmp_path / "eval_traces.json").write_text(json.dumps({"records": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="escape|path|safety|outside|Path-safety"):
        site_mod.run_path_safety_pass(tmp_path, {"items": [], "featured": {}}, check_existence=False)


def test_frontend_os_bundle_profile_generates_dockerfile_and_cli(tmp_path: Path):
    import subprocess
    import sys

    build_adam = _load_script("build_adam_test", "scripts/build_adam.py")

    # Guard refuses to delete repo root or ancestor
    with pytest.raises(ValueError, match="overlaps repository checkout"):
        build_adam.build_frontend_os_bundle(REPO_ROOT, skip_npm=True)
    with pytest.raises(ValueError, match="overlaps repository checkout"):
        build_adam.build_frontend_os_bundle(REPO_ROOT.parent, skip_npm=True)

    bundle_dir = build_adam.build_frontend_os_bundle(
        tmp_path / "bundle",
        skip_npm=True,
        allow_missing_dist=True,
        include_mcp_sidecar=True,
    )

    assert (bundle_dir / "_site" / "index.html").is_file()
    assert (bundle_dir / "Dockerfile").is_file()
    assert (bundle_dir / "nginx.conf").is_file()
    assert (bundle_dir / "adam").is_file()
    assert (bundle_dir / "deploy" / "entrypoint_guard.sh").is_file()
    assert (bundle_dir / "adam-os" / "manifest.yaml").is_file()

    dockerfile = (bundle_dir / "Dockerfile").read_text(encoding="utf-8")
    assert "python3" in dockerfile
    assert "entrypoint_guard.sh" in dockerfile
    assert "/usr/share/nginx/html/adam/" in dockerfile
    assert "ADAM_MCP_SIDECAR=1" in dockerfile

    # Verify trusted manifest gate passes inside assembled bundle
    res = subprocess.run(
        [sys.executable, str(bundle_dir / "adam-os" / "cli.py"), "verify"],
        cwd=bundle_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"adam verify failed in bundle: {res.stdout}\n{res.stderr}"
