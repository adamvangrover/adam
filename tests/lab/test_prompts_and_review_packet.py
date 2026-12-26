"""Phase 3 & 4 tests for externalized lab prompts and end-to-end ReviewPacket verification."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

import yaml

from lab.env_boot_credit_kernel import (
    REQUIRED_ARTIFACTS,
    ReviewPacket,
    boot_credit_kernel,
    compute_expected_digests,
)
from lab.routing_benchmarks.benchmark_bridge import BenchmarkBridge

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_PATH = REPO_ROOT / "prompt_library" / "lab_routing_kernel_prompts.yaml"
AUTHORITY_HEADER_PATH = REPO_ROOT / "prompt_library" / "authority_precedence_header.yaml"

EXPECTED_TEMPLATES = {
    "LAB-BOOT-01": "deterministic_core_policy",
    "LAB-KERN-01": "pdil_credit_strict",
    "LAB-ROUT-01": "evidence_gate_standard",
    "LAB-VER-01": "adversarial_red_team_eval",
    "LAB-SWARM-01": "path_a_engineering_security",
    "LAB-MNPI-01": "sovereign_mnpi_zero_egress",
}


def test_lab_prompt_library_has_all_six_templates_and_layer0_profiles() -> None:
    doc = yaml.safe_load(PROMPTS_PATH.read_text(encoding="utf-8"))
    authority = yaml.safe_load(AUTHORITY_HEADER_PATH.read_text(encoding="utf-8"))

    assert doc["suite_id"] == "lab_routing_kernel_prompts"
    assert doc["authority_precedence_profile"] == authority["profile_id"]
    assert doc["path_boundary"] == "PATH_B_LAB"

    profiles = doc["layer0_header_profiles"]
    assert set(profiles.keys()) == set(EXPECTED_TEMPLATES.values())
    for profile_name, profile in profiles.items():
        assert profile["profile_id"] == profile_name
        assert profile["precedence_ref"] == authority["profile_id"]
        assert profile["header"].strip()

    templates = {t["template_id"]: t for t in doc["templates"]}
    assert set(templates.keys()) == set(EXPECTED_TEMPLATES.keys())
    for template_id, expected_profile in EXPECTED_TEMPLATES.items():
        tpl = templates[template_id]
        assert tpl["layer0_profile"] == expected_profile
        assert (REPO_ROOT / tpl["target_module"]).is_file()
        assert len(tpl["parameters"]) >= 3
        for param in tpl["parameters"]:
            assert f"{{{{{param}}}}}" in tpl["system_prompt"], (
                f"Missing parameter placeholder {{{{{param}}}}} in {template_id}"
            )


def test_phase4_end_to_end_boot_benchmark_and_review_packet_verification(tmp_path: Path) -> None:
    run_id = "phase4-verify-001"
    log_root = tmp_path / "logs" / "lab_runs"
    expected_digests = compute_expected_digests(REPO_ROOT, REQUIRED_ARTIFACTS)
    boot_ctx = boot_credit_kernel(
        run_id=run_id,
        repo_root=REPO_ROOT,
        git_commit_sha="0" * 40,
        jsonlogic_version="v30.1.2",
        expected_digests=expected_digests,
        log_base_dir=log_root,
    )
    assert boot_ctx.manifest.run_id == run_id
    assert boot_ctx.manifest.egress_mode == "offline_replay"

    bridge = BenchmarkBridge(boot_ctx)
    result = bridge.run_stage(
        stage="B",
        models=("gpt-6.2-astra", "claude-sonnet-5-5"),
        control_alias="gpt-6.2-astra",
        dry_run=True,
        write_review_packet=True,
    )
    packet_path = log_root / run_id / "REVIEW_PACKET.json"
    assert result.review_packet_path == packet_path
    assert packet_path.is_file()

    reloaded = ReviewPacket.model_validate(json.loads(packet_path.read_text(encoding="utf-8")))
    assert reloaded.model_dump(mode="json") == result.review_packet.model_dump(mode="json")
    assert reloaded.boot_sha256 == boot_ctx.manifest.boot_sha256
    assert reloaded.layer0_verdict == "PASS"
    assert reloaded.adversarial_challenger_verdict == "ESCALATE_HITL"
    assert len(reloaded.artifact_sha256_list) == 3
    assert reloaded.prov_o_ledger_uri.startswith("file://")
    assert Path(urlparse(reloaded.prov_o_ledger_uri).path).is_file()
