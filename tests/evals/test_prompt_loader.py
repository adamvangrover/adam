import pytest
import yaml

from evals.runner.model_client import REPO_ROOT
from prompt_library.loader import PromptLibrary, load_prompt_template

PROFILES = {"evidence_gate_standard": "L0 EVIDENCE GATE HEADER", "deterministic_core_policy": "L0 DETERMINISTIC HEADER"}


def entry(pid, **kw):
    base = dict(id=pid, title=f"title {pid}", primary="p-model", verifier="v-model",
                profile="evidence_gate_standard", skill_bindings=["skill.a"], hitl_required=False, pdil_tools=[],
                variables=["obligor", "as_of"], system_prompt="Analyst for {obligor}.",
                user_template="Summarize {obligor} as of {as_of}.")
    return {**base, **kw}


@pytest.fixture
def library(repo_tmp):
    path = repo_tmp / "lib.yaml"
    path.write_text(yaml.safe_dump({"library_version": "test", "layer0_header_profiles": PROFILES, "prompts": [
        entry("ADAM-01"),
        entry("ADAM-30", verifier="none", profile="deterministic_core_policy", variables=["rule_id"],
              system_prompt="Policy engine.", user_template="Evaluate {rule_id}.", pdil_tools=["pdil.evaluate"])]}))
    return path.relative_to(REPO_ROOT).as_posix()


def test_header_prepended_and_variables_rendered(library):
    out = load_prompt_template("ADAM-01", {"obligor": "Acme", "as_of": "2026-11-25"}, library)
    assert out["system_prompt"] == "L0 EVIDENCE GATE HEADER\n\nAnalyst for Acme."
    assert out["user_prompt"] == "Summarize Acme as of 2026-11-25." and out["deterministic_only"] is False


def test_missing_variables_rejected(library):
    with pytest.raises(ValueError, match="missing variables.*as_of"):
        load_prompt_template("ADAM-01", {"obligor": "Acme"}, library)


@pytest.mark.parametrize("bad", ["../outside.yaml", "/etc/passwd"])
def test_path_escape_rejected(bad):
    with pytest.raises(ValueError, match="escapes"):
        load_prompt_template("ADAM-01", {}, bad)


def test_adam_30_none_verifier_is_deterministic(library):
    out = load_prompt_template("ADAM-30", {"rule_id": "softbank_arm_margin_loop"}, library)
    assert out["verifier"] == "none" and out["deterministic_only"] is True
    assert out["system_prompt"].startswith("L0 DETERMINISTIC HEADER")


def test_none_verifier_rejected_outside_deterministic_profile():
    with pytest.raises(ValueError, match="only allowed with profile"):
        PromptLibrary.model_validate({"library_version": "t", "layer0_header_profiles": PROFILES,
                                      "prompts": [entry("ADAM-02", verifier="none")]})


def test_undeclared_placeholder_rejected():
    with pytest.raises(ValueError, match="placeholders"):
        PromptLibrary.model_validate({"library_version": "t", "layer0_header_profiles": PROFILES,
                                      "prompts": [entry("ADAM-03", variables=["obligor"])]})
