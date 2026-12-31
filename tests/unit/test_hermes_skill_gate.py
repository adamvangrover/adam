"""Unit & red-team tests for the Hermes v1.1.0 fail-closed skill blocklist & MCP SHA-256 gate."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from core.engine.harness.h_act import (
    ToolAccessControl,
    enforce_skill_access,
    enforce_tool_access,
    load_revoked_skills,
)
from server import mcp_hotload_bindings as hb

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_default_revoked_skills_yaml_is_valid_and_empty() -> None:
    path = REPO_ROOT / "config" / "revoked_skills.yaml"
    assert path.is_file()
    slugs, hashes = load_revoked_skills(path)
    assert slugs == set()
    assert hashes == set()


def test_tool_access_control_revoked_overrides_allowed_and_global_yaml(tmp_path: Path) -> None:
    revoked_yaml = tmp_path / "revoked_skills.yaml"
    bad_digest = hashlib.sha256(b"malicious-skill-content").hexdigest()
    revoked_yaml.write_text(
        f"""schema_version: afos-revoked-skills-v1.0
fail_closed: true
revoked_skills:
  - slug: global-bad-skill
    reason: prompt injection indicator
  - slug: renamed-payload
    sha256: "{bad_digest}"
    reason: compromised upstream digest
""",
        encoding="utf-8",
    )

    policy = ToolAccessControl(
        allowed_tools=["financial_statement_parser"],
        forbidden_tools=["execute_python_sandbox"],
        allowed_skills=["credit-risk-briefing", "local-bad-skill", "global-bad-skill", "renamed-alias"],
        revoked_skills=["local-bad-skill"],
    )

    # Legitimate tool & skill pass
    assert policy.is_tool_allowed("financial_statement_parser") is True
    assert enforce_tool_access("financial_statement_parser", policy) is None
    assert policy.is_skill_allowed("credit-risk-briefing", global_revoked_path=revoked_yaml) is True
    assert enforce_skill_access("credit-risk-briefing", policy, global_revoked_path=revoked_yaml) is None

    # Local revocation overrides allowed_skills
    assert policy.is_skill_allowed("local-bad-skill", global_revoked_path=revoked_yaml) is False
    denied_local = enforce_skill_access("local-bad-skill", policy, global_revoked_path=revoked_yaml)
    assert denied_local is not None and denied_local.ok is False
    assert denied_local.error is not None and denied_local.error["type"] == "SkillRevoked"

    # Global YAML slug revocation overrides allowed_skills
    assert policy.is_skill_allowed("global-bad-skill", global_revoked_path=revoked_yaml) is False
    denied_global = enforce_skill_access("global-bad-skill", policy, global_revoked_path=revoked_yaml)
    assert denied_global is not None and denied_global.error["type"] == "SkillRevoked"

    # Global YAML SHA-256 revocation blocks renamed copy
    assert policy.is_skill_allowed("renamed-alias", skill_sha256=bad_digest, global_revoked_path=revoked_yaml) is False
    denied_sha = enforce_skill_access("renamed-alias", policy, skill_sha256=bad_digest, global_revoked_path=revoked_yaml)
    assert denied_sha is not None and denied_sha.error["type"] == "SkillRevoked"

    # Unprovisioned skill denied
    denied_unlisted = enforce_skill_access("unprovisioned-skill", policy, global_revoked_path=revoked_yaml)
    assert denied_unlisted is not None and denied_unlisted.error["type"] == "SkillAccessDenied"


def test_corrupt_revoked_skills_yaml_fails_closed(tmp_path: Path) -> None:
    corrupt = tmp_path / "revoked_skills.yaml"
    corrupt.write_text("revoked_skills: [unterminated\n", encoding="utf-8")

    policy = ToolAccessControl(allowed_skills=["credit-risk-briefing"])
    assert policy.is_skill_allowed("credit-risk-briefing", global_revoked_path=corrupt) is False
    denied = enforce_skill_access("credit-risk-briefing", policy, global_revoked_path=corrupt)
    assert denied is not None and denied.ok is False
    assert denied.error is not None and denied.error["type"] == "SkillBlocklistCorrupt"


def test_mcp_hotload_read_confined_skill_enforces_revocation_and_sha256(tmp_path: Path) -> None:
    skills_dir = tmp_path / ".agents" / "skills"
    (skills_dir / "clean-skill").mkdir(parents=True)
    clean_bytes = b"---\nname: clean-skill\n---\n# Clean Skill\n"
    (skills_dir / "clean-skill" / "SKILL.md").write_bytes(clean_bytes)
    clean_sha = hashlib.sha256(clean_bytes).hexdigest()

    (skills_dir / "tampered-skill").mkdir(parents=True)
    (skills_dir / "tampered-skill" / "SKILL.md").write_bytes(b"# Tampered content!\n")

    (skills_dir / "unpinned-skill").mkdir(parents=True)
    (skills_dir / "unpinned-skill" / "SKILL.md").write_bytes(b"# Not in manifest\n")

    manifest_path = tmp_path / "adam.manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "skills": [
                    {"id": "clean-skill", "sha256": clean_sha},
                    {"id": "tampered-skill", "sha256": "0" * 64},
                ]
            }
        ),
        encoding="utf-8",
    )

    empty_revoked = tmp_path / "revoked_empty.yaml"
    empty_revoked.write_text("schema_version: afos-revoked-skills-v1.0\nrevoked_skills: []\n", encoding="utf-8")

    # 1. Valid pinned skill passes
    ok_md = hb._read_confined_skill(
        "clean-skill",
        revoked_path=empty_revoked,
        manifest_path=manifest_path,
        skills_dir=skills_dir,
        repo_root=tmp_path,
    )
    assert "# Clean Skill" in ok_md

    # 2. Tampered skill fails closed on SHA-256 mismatch
    tampered_res = hb._read_confined_skill(
        "tampered-skill",
        revoked_path=empty_revoked,
        manifest_path=manifest_path,
        skills_dir=skills_dir,
        repo_root=tmp_path,
    )
    assert tampered_res.startswith("Error: Layer 0 SHA-256 integrity mismatch")

    # 3. Unpinned skill fails closed
    unpinned_res = hb._read_confined_skill(
        "unpinned-skill",
        revoked_path=empty_revoked,
        manifest_path=manifest_path,
        skills_dir=skills_dir,
        repo_root=tmp_path,
    )
    assert "not pinned in adam.manifest.json" in unpinned_res

    # 4. Revoked by slug fails closed
    revoked_slug = tmp_path / "revoked_slug.yaml"
    revoked_slug.write_text("revoked_skills:\n  - slug: clean-skill\n", encoding="utf-8")
    slug_res = hb._read_confined_skill(
        "clean-skill",
        revoked_path=revoked_slug,
        manifest_path=manifest_path,
        skills_dir=skills_dir,
        repo_root=tmp_path,
    )
    assert "revoked skill 'clean-skill'" in slug_res

    # 5. Revoked by SHA-256 (even if slug differs) fails closed
    revoked_sha = tmp_path / "revoked_sha.yaml"
    revoked_sha.write_text(f"revoked_skills:\n  - slug: other-name\n    sha256: '{clean_sha}'\n", encoding="utf-8")
    sha_res = hb._read_confined_skill(
        "clean-skill",
        revoked_path=revoked_sha,
        manifest_path=manifest_path,
        skills_dir=skills_dir,
        repo_root=tmp_path,
    )
    assert "revoked skill digest" in sha_res


def test_path_b_hermes_benchmark_runs_cleanly_and_proves_savings(tmp_path: Path) -> None:
    report_path = tmp_path / "hermes_report.json"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "lab" / "hermes_tool_gate_bench.py"), "--out", str(report_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Benchmark failed:\n{proc.stdout}\n{proc.stderr}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = report["summary"]
    assert summary["unintended_denials"] == 0
    assert summary["adversarial_block_rate_pct"] == 100.0
    assert summary["avg_token_reduction_pct"] >= 60.0
    assert summary["verdict"] == "PROMOTE_CANDIDATE"
