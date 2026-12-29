"""Integration tests for PR-08: Incremental Pages QA gate and workflow wiring."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("verify_pages_site", ROOT / "scripts" / "verify_pages_site.py")
vmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vmod)


@pytest.mark.integration
def test_pages_qa_gate_passes_on_deterministic_site(tmp_path):
    out_site = tmp_path / "_site"
    rc = vmod.main(["--site", str(out_site), "--rebuild", "--skip-playwright"])
    assert rc == 0


@pytest.mark.integration
def test_pages_qa_gate_catches_invalid_json_and_path_escape(tmp_path):
    out_site = tmp_path / "_site"
    rc = vmod.main(["--site", str(out_site), "--rebuild", "--skip-playwright"])
    assert rc == 0

    # Inject broken JSON in _site/api/prompts_index.json
    bad_json_site = tmp_path / "bad_json"
    shutil.copytree(out_site, bad_json_site)
    (bad_json_site / "api" / "prompts_index.json").write_text("{broken json", encoding="utf-8")
    errs = vmod.validate_json_surfaces(bad_json_site)
    assert any("prompts_index.json" in e for e in errs)

    # Inject ..-escape link in directory/index.html
    bad_link_site = tmp_path / "bad_link"
    shutil.copytree(out_site, bad_link_site)
    dir_idx = bad_link_site / "directory" / "index.html"
    dir_idx.write_text(dir_idx.read_text(encoding="utf-8") + '<a href="../../../etc/passwd">escape</a>', encoding="utf-8")
    link_errs, _ = vmod.validate_strict_links_and_orphans(bad_link_site)
    assert any("Path escape" in e for e in link_errs)


def test_workflows_configure_readonly_qa_gate_and_pre_upload_verify():
    qa_wf = yaml.safe_load((ROOT / ".github" / "workflows" / "pages-qa-gate.yml").read_text(encoding="utf-8"))
    assert qa_wf["permissions"] == {"contents": "read"}
    on_block = qa_wf.get("on") or qa_wf.get(True)
    assert "pull_request" in on_block
    steps = qa_wf["jobs"]["pages-qa"]["steps"]
    assert any("actions/cache@v4" in str(s.get("uses", "")) for s in steps)
    assert any("verify_pages_site.py" in str(s.get("run", "")) for s in steps)

    deploy_text = (ROOT / ".github" / "workflows" / "pages-deploy.yml").read_text(encoding="utf-8")
    verify_idx = deploy_text.index("verify_pages_site.py")
    upload_idx = deploy_text.index("upload-pages-artifact")
    assert verify_idx < upload_idx
