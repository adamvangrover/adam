"""Prompt-library auditor: every routing rule fails closed."""

from __future__ import annotations

import pytest
import yaml

from prompt_library.loader import load_prompt_template
from scripts.audit_prompt_library import REPO_ROOT, audit, main


def _model(alias: str, family: str, **kw) -> dict:
    return {"alias": alias, "family": family, "verifier_exclude_family": family, "tier": "T1", "api_model_id": alias,
            "max_wall_clock_sec": 1, "context_window_tokens": 1, "usd_per_1m_in": 0, "usd_per_1m_cached_in": 0,
            "usd_per_1m_out": 0, "license_class": "l", "license_name": "l", **kw}


REGISTRY = {"registry_version": "t", "providers": [_model("a", "x"), _model("a2", "x"), _model("b", "y"), _model("p", "x", persistent_allowed=True),
                          _model("va", "x", mnpi_vpc_eligible=True), _model("vb", "y", mnpi_vpc_eligible=True)]}


def _library(**kw) -> dict:
    prompt = {"id": "ADAM-01", "title": "t", "tier": "frontier_s2", "primary": "a", "verifier": "b", "profile": "std",
              "system_prompt": "s", "user_template": "u", **kw}
    profiles = {"std": "h", "sovereign_mnpi_zero_egress": "h", "deterministic_core_policy": "h"}
    return {"library_version": "t", "layer0_header_profiles": profiles, "prompts": [prompt]}


def test_valid_routes_pass():
    mnpi = {"profile": "sovereign_mnpi_zero_egress", "primary": "va", "verifier": "vb"}
    core = {"id": "ADAM-30", "tier": "deterministic_only", "primary": "adam-core-jsonlogic", "verifier": "none",
            "profile": "deterministic_core_policy"}
    for kw in ({}, mnpi, core, {"tier": "frontier_s2_persistent", "primary": "p"}):
        assert audit(_library(**kw), REGISTRY) == []


def test_each_violation_is_reported():
    cases = {
        "same-family": {"verifier": "a2"},
        "not in registry": {"primary": "zzz"},
        "persistent_allowed": {"tier": "frontier_s2_persistent"},
        "MNPI primary": {"profile": "sovereign_mnpi_zero_egress"},
        "MNPI verifier": {"profile": "sovereign_mnpi_zero_egress", "primary": "va"},
        "deterministic_only": {"id": "ADAM-30"},
        "missing tier": {"tier": None},
        "unknown header profiles": {"profile": "nope"},
        "placeholders": {"user_template": "{undeclared}"},
    }
    assert "MNPI primary" in " ".join(audit(_library(tier="sovereign_open"), REGISTRY))
    llm_gate = _library(id="ADAM-30", tier="deterministic_only", primary="a", verifier="none",
                        profile="deterministic_core_policy")
    assert "deterministic_only" in " ".join(audit(llm_gate, REGISTRY))
    for expected, kw in cases.items():
        assert expected in " ".join(audit(_library(**kw), REGISTRY)), expected


def test_registry_the_benchmark_runner_rejects_fails_the_audit():
    for extra in (_model("a", "z"), _model("c", "z", mnpi_vpc_eligible="maybe")):
        assert audit(_library(), {**REGISTRY, "providers": [*REGISTRY["providers"], extra]})


def test_quoted_false_does_not_grant_vpc_routing():
    registry = {**REGISTRY, "providers": [_model("a", "x", mnpi_vpc_eligible="false"), _model("b", "y", mnpi_vpc_eligible=True)]}
    assert "MNPI primary" in " ".join(audit(_library(profile="sovereign_mnpi_zero_egress"), registry))


def test_empty_inputs_fail():
    assert audit(_library(), {}) and audit({**_library(), "prompts": []}, REGISTRY) and audit({}, REGISTRY)


def test_cli_exit_codes(tmp_path):
    registry = tmp_path / "r.yaml"
    registry.write_text(yaml.safe_dump(REGISTRY))
    library = tmp_path / "l.yaml"
    for doc, code in ((_library(), 0), (_library(verifier="a2"), 1)):
        library.write_text(yaml.safe_dump(doc))
        assert main(["--prompts", str(library), "--registry", str(registry)]) == code


def test_committed_library_has_all_fifty_prompts_and_passes():
    prompt = load_prompt_template("ADAM-20", {"forecast_log_jsonl_sha256": "abc", "lookback_days": 30})
    assert "past 30 days" in prompt["user_prompt"]
    library, registry = (yaml.safe_load((REPO_ROOT / p).read_text()) for p in
                         ("prompt_library/top50_adam_prompts.yaml", "evals/model_registry.yaml"))
    assert [p["id"] for p in library["prompts"]] == [f"ADAM-{n:02d}" for n in range(1, 51)]
    assert audit(library, registry) == []


@pytest.mark.parametrize("role", ["primary", "verifier"])
def test_adam_35_fails_the_audit_if_a_model_loses_mnpi_eligibility(role):
    library, registry = (yaml.safe_load((REPO_ROOT / p).read_text()) for p in
                         ("prompt_library/top50_adam_prompts.yaml", "evals/model_registry.yaml"))
    entry = next(p for p in library["prompts"] if p["id"] == "ADAM-35")
    assert entry["skill_bindings"] == ["adam-harness-v3"] and entry["profile"] == "sovereign_mnpi_zero_egress"
    model = next(m for m in registry["providers"] if m["alias"] == entry[role])
    model["mnpi_vpc_eligible"] = False
    assert any(e.startswith("ADAM-35: MNPI") for e in audit(library, registry))
