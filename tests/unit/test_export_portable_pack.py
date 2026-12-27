"""Portable pack exporter: audited input only, stop gates preserved, output confined to the repo."""

from __future__ import annotations

import json

import pytest

from scripts.export_portable_pack import PROMPTS, REGISTRY, REPO_ROOT, build_pack, main


def _inputs() -> tuple[bytes, bytes]:
    return (REPO_ROOT / PROMPTS).read_bytes(), (REPO_ROOT / REGISTRY).read_bytes()


def test_envelopes_keep_the_stop_gates():
    pack = build_pack(*_inputs())
    assert pack == build_pack(*_inputs())
    envelopes = {e["PROMPT_ID"]: e for e in json.loads(pack["agent_envelopes.json"])}
    assert len(envelopes) == 50

    def gated(name):
        return {pid for pid, e in envelopes.items() if e["STOP_GATES"][name]}

    assert gated("deterministic_only") == {"ADAM-30"}
    assert gated("mnpi_vpc_eligible") == {"ADAM-10", "ADAM-35"}
    assert gated("persistent_allowed") == {"ADAM-03", "ADAM-16"}
    assert all(e["OUTPUT_CONTRACT"]["prov_o_hash_required"] for e in envelopes.values())
    assert envelopes["ADAM-30"]["VERIFIER_ROUTE"]["alias"] == "none"


def test_chat_bundle_leaves_out_mnpi_and_deterministic_prompts():
    chat = build_pack(*_inputs())["chat_prompt_bundle.md"]
    assert chat.count("### ADAM-") == chat.count("adam_agent_output_v1") == 47
    assert not any(f"### {pid}:" in chat for pid in ("ADAM-10", "ADAM-30", "ADAM-35"))


def test_failed_audit_blocks_the_export():
    prompts, registry = _inputs()
    with pytest.raises(ValueError, match="not in registry"):
        build_pack(prompts, registry.replace(b"alias: grok-4.7", b"alias: other"))


def test_output_outside_the_repo_is_refused(tmp_path):
    assert main(["--out-dir", str(tmp_path)]) == 1
    assert not list(tmp_path.iterdir())
