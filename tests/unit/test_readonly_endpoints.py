"""Unit tests for PR-07: Read-only _site/api/ endpoints and operator surface shell alignment."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_readonly_endpoints", ROOT / "scripts" / "build_readonly_endpoints.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_readonly_endpoints_schema_redaction_and_determinism(tmp_path):
    written = mod.build_readonly_endpoints(repo=ROOT, out_dir=tmp_path, deterministic=True)
    expected_json = (
        "prompts_index.json",
        "skills_index.json",
        "models_index.json",
        "track_record_summary.json",
        "a2a_inbox_status.json",
    )
    for name in expected_json:
        assert name in written
        data = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        assert data["schema_version"] == "1.0.0"
        assert data["as_of"] == mod.DETERMINISTIC_AS_OF
        assert data["read_only"] is True

    prompts = json.loads((tmp_path / "prompts_index.json").read_text(encoding="utf-8"))
    assert prompts["count"] == 50

    skills = json.loads((tmp_path / "skills_index.json").read_text(encoding="utf-8"))
    assert skills["count"] >= 34
    assert skills["total_description_chars"] <= 8000
    assert skills["authority_level"] == "proposal_only"
    assert ".devin/skills" in skills["discovery_clients"]
    assert any(s["bound_prompts"] for s in skills["skills"])
    slugs = {s["slug"]: s for s in skills["skills"]}
    assert "desk-and-risk-forensics" in slugs
    assert slugs["desk-and-risk-forensics"]["source_path"] == "skills/desk-and-risk-forensics/SKILL.md"

    models = json.loads((tmp_path / "models_index.json").read_text(encoding="utf-8"))
    assert models["count"] >= 1
    assert "ANTHROPIC_API_KEY" not in (tmp_path / "models_index.json").read_text(encoding="utf-8")

    tr = json.loads((tmp_path / "track_record_summary.json").read_text(encoding="utf-8"))
    assert tr["preserve_pre_baseline_gap"] is True
    assert tr["total_records"] >= 1

    a2a = json.loads((tmp_path / "a2a_inbox_status.json").read_text(encoding="utf-8"))
    assert a2a["pr1564_contracts_preserved"] is True

    idx_html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'application/ld+json' in idx_html
    assert 'http://www.w3.org/ns/prov#' in idx_html
    assert '/adam/data/terminal/SOIT_v30.2.html' in idx_html
    assert '/adam/adam_os_v31_1_portal.html' in idx_html
    assert '/adam/analytical-os/' in idx_html


def test_secret_and_pii_redaction():
    dirty = {
        "api_key": "sk-supersecret1234567890",
        "contact": "analyst@example.com",
        "nested": {"token": "ghp_1234567890abcdefghij123456", "safe": "ok"},
    }
    clean = mod.redact_value(dirty)
    assert clean["api_key"] == "[REDACTED]"
    assert clean["contact"] == "[REDACTED_EMAIL]"
    assert clean["nested"]["token"] == "[REDACTED]"
    assert clean["nested"]["safe"] == "ok"


def test_operator_surfaces_shell_aligned():
    soit = (ROOT / "data" / "terminal" / "SOIT_v30.2.html").read_text(encoding="utf-8")
    portal = (ROOT / "adam_os_v31_1_portal.html").read_text(encoding="utf-8")
    assert "shared/ui/adam_tokens.css" in soit
    assert "shared/ui/adam_shell.js" in soit
    assert "shared/ui/adam_tokens.css" in portal
    assert "shared/ui/adam_shell.js" in portal
