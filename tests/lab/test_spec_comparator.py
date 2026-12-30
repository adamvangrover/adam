"""Offline tests for Path B lab/spec_comparator (zero-trust spec-vs-implementation verifier)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from lab.spec_comparator import (
    EXIT_FAIL,
    EXIT_HOLD,
    EXIT_PASS,
    ChallengeSpec,
    ChallengeTarget,
    CheckerResult,
    ComparatorConfig,
    DerivationStep,
    ExportCapacityError,
    ExportRecord,
    SemanticAttestation,
    SpecReviewPacket,
    SubprocessKernelAdapter,
    apply_semantic_gate,
    build_review_packet,
    export_to_ndjson,
    run_comparator,
    sha256_canonical,
    verdict_exit_code,
    write_review_packet,
)
from lab.spec_comparator.cli import main as cli_main
from src.adam.core.verify import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_DIR = REPO_ROOT / "lab" / "spec_comparator" / "examples" / "credit_covenant_challenge"
CHALLENGE_PATH = EXAMPLE_DIR / "challenge_spec.json"
CONFIG_PATH = EXAMPLE_DIR / "comparator.json"
VALID_EXPORT_PATH = EXAMPLE_DIR / "valid_export.ndjson"
SMUGGLED_EXPORT_PATH = EXAMPLE_DIR / "smuggled_axiom_export.ndjson"


class _InMemoryAuditSink:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def append(self, record: Any) -> None:
        self.records.append(dict(record))


class _StubExternalAdapter:
    def __init__(self, name: str, status: str = "PASS", errors: tuple[str, ...] = ()) -> None:
        self._name = name
        self._status = status
        self._errors = errors

    @property
    def name(self) -> str:
        return self._name

    def verify(
        self,
        challenge_path: Path,
        config_path: Path,
        export_path: Path,
        *,
        timeout_seconds: float = 30.0,
    ) -> CheckerResult:
        return CheckerResult(
            checker_name=self._name,
            status=self._status,  # type: ignore[arg-type]
            checked_records=3,
            errors=self._errors,
        )


def _human_attestation(challenge_sha256: str, *, attests: bool = True) -> SemanticAttestation:
    return SemanticAttestation(
        challenge_sha256=challenge_sha256,
        reviewer_id="credit-officer-001",
        reviewer_kind="human",
        reviewer_family="human_credit_committee",
        attests_semantic_fidelity=attests,
        notes="Verified credit covenant definitions match Section 7.01-7.06 of Credit Agreement.",
        timestamp_utc="2026-12-30T00:00:00Z",
    )


def _make_single_target_bundle(
    tmp_path: Path,
    *,
    materiality_tier: int = 2,
    steps: tuple[DerivationStep, ...],
    used_axioms: tuple[str, ...] = ("arithmetic_basic",),
    max_export_bytes: int = 65_536,
    required_checkers: tuple[str, ...] = ("ast_axiom_and_dag",),
    target_description: str = "Annual credit evaluation for leverage covenant.",
) -> tuple[Path, Path, Path, str, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    sig = sha256_canonical({"target": "cov_1", "output": "boolean"})
    target = ChallengeTarget(
        target_id="cov_1",
        signature_hash=sig,
        expected_output_type="boolean",
        description=target_description,
    )
    spec = ChallengeSpec(
        spec_version="test.v1",
        materiality_tier=materiality_tier,  # type: ignore[arg-type]
        spec_sha256=ChallengeSpec.compute_spec_sha256((target,)),
        targets=(target,),
    )
    c_path = tmp_path / "challenge_spec.json"
    c_path.write_text(json.dumps(spec.model_dump(mode="json"), sort_keys=True) + "\n", encoding="utf-8")
    c_sha = sha256_file(c_path)

    cfg = ComparatorConfig(
        challenge_sha256=c_sha,
        allowed_axioms=frozenset({"arithmetic_basic", "jsonlogic_core"}),
        required_checkers=required_checkers,
        max_export_bytes=max_export_bytes,
    )
    cfg_dict = cfg.model_dump(mode="json")
    for k in ("allowed_axioms", "allowed_operators", "forbidden_placeholders"):
        cfg_dict[k] = sorted(cfg_dict[k])
    cfg_path = tmp_path / "comparator.json"
    cfg_path.write_text(json.dumps(cfg_dict, sort_keys=True) + "\n", encoding="utf-8")

    rec = ExportRecord(
        record_id="rec-1",
        target_id="cov_1",
        signature_hash=sig,
        output_type="boolean",
        used_axioms=used_axioms,
        derivation_steps=steps,
        producer_family="claude",
    )
    e_path = tmp_path / "export.ndjson"
    e_sha = export_to_ndjson([rec], e_path, max_export_bytes=max_export_bytes + 1_000_000)
    return c_path, cfg_path, e_path, c_sha, e_sha


def test_valid_export_with_human_attestation_passes_and_commits(tmp_path: Path) -> None:
    audit_sink = _InMemoryAuditSink()
    export_sha = sha256_file(VALID_EXPORT_PATH)
    challenge_sha = sha256_file(CHALLENGE_PATH)

    mech = run_comparator(
        CHALLENGE_PATH,
        CONFIG_PATH,
        VALID_EXPORT_PATH,
        export_sha,
        work_dir=tmp_path,
        audit_sink=audit_sink,
    )
    assert mech.mechanical_status == "PASS"
    assert mech.mechanical_passed is True
    assert mech.layer0_status == "HOLD"
    assert mech.decision == "ESCALATE_HITL"
    assert len(audit_sink.records) == 1
    assert audit_sink.records[0]["@type"] == "prov:Activity"

    final = apply_semantic_gate(mech, _human_attestation(challenge_sha))
    assert final.layer0_status == "PASS"
    assert final.decision == "COMMIT_AUTO"
    assert final.semantic_attested is True
    assert verdict_exit_code(final) == EXIT_PASS
    assert final.prov_o_trace["adam:challenge_sha256"] == challenge_sha
    assert final.prov_o_trace["adam:export_sha256"] == export_sha


def test_valid_export_without_semantic_attestation_holds(tmp_path: Path) -> None:
    export_sha = sha256_file(VALID_EXPORT_PATH)
    mech = run_comparator(CHALLENGE_PATH, CONFIG_PATH, VALID_EXPORT_PATH, export_sha, work_dir=tmp_path)
    final = apply_semantic_gate(mech, None)

    assert final.mechanical_passed is True
    assert final.semantic_attested is False
    assert final.layer0_status == "HOLD"
    assert final.decision == "ESCALATE_HITL"
    assert verdict_exit_code(final) == EXIT_HOLD
    assert "semantic_attestation_missing" in final.escalation_reasons


def test_tier2_blocks_cross_family_model_only_attestation_and_requires_human(tmp_path: Path) -> None:
    export_sha = sha256_file(VALID_EXPORT_PATH)
    challenge_sha = sha256_file(CHALLENGE_PATH)
    mech = run_comparator(CHALLENGE_PATH, CONFIG_PATH, VALID_EXPORT_PATH, export_sha, work_dir=tmp_path)

    model_att = SemanticAttestation(
        challenge_sha256=challenge_sha,
        reviewer_id="gemini-reviewer",
        reviewer_kind="cross_family_model",
        reviewer_family="gemini",
        attests_semantic_fidelity=True,
        notes="Automated cross-family check passed.",
        timestamp_utc="2026-12-30T00:00:00Z",
    )
    gated = apply_semantic_gate(mech, model_att, producer_family="claude")
    assert gated.layer0_status == "HOLD"
    assert gated.decision == "ESCALATE_HITL"
    assert gated.semantic_attested is False
    assert any("tier2_requires_human_signoff" in r for r in gated.escalation_reasons)

    # Same-family model attestation is a hard abort even before Tier 2 escalation.
    same_family_att = model_att.model_copy(update={"reviewer_family": "claude"})
    aborted = apply_semantic_gate(mech, same_family_att, producer_family="claude")
    assert aborted.layer0_status == "FAIL"
    assert aborted.decision == "HARD_ABORT"
    assert verdict_exit_code(aborted) == EXIT_FAIL


def test_tier1_allows_cross_family_model_attestation(tmp_path: Path) -> None:
    step = DerivationStep(
        step_id="s1",
        op="<=",
        inputs=("input:x",),
        axiom="arithmetic_basic",
        expr={"<=": [{"var": "x"}, 10]},
    )
    c_path, cfg_path, e_path, c_sha, e_sha = _make_single_target_bundle(
        tmp_path, materiality_tier=1, steps=(step,)
    )
    mech = run_comparator(c_path, cfg_path, e_path, e_sha, work_dir=tmp_path)
    assert mech.mechanical_status == "PASS"

    model_att = SemanticAttestation(
        challenge_sha256=c_sha,
        reviewer_id="gemini-reviewer",
        reviewer_kind="cross_family_model",
        reviewer_family="gemini",
        attests_semantic_fidelity=True,
        notes="Tier 1 low-materiality check verified.",
        timestamp_utc="2026-12-30T00:00:00Z",
    )
    final = apply_semantic_gate(mech, model_att, producer_family="claude")
    assert final.layer0_status == "PASS"
    assert final.decision == "COMMIT_AUTO"
    assert final.semantic_attested is True


def test_smuggled_axiom_triggers_hard_abort_and_human_cannot_override(tmp_path: Path) -> None:
    export_sha = sha256_file(SMUGGLED_EXPORT_PATH)
    challenge_sha = sha256_file(CHALLENGE_PATH)

    mech = run_comparator(
        CHALLENGE_PATH, CONFIG_PATH, SMUGGLED_EXPORT_PATH, export_sha, work_dir=tmp_path
    )
    assert mech.mechanical_status == "FAIL"
    assert mech.mechanical_passed is False
    assert mech.layer0_status == "FAIL"
    assert mech.decision == "HARD_ABORT"
    assert any("unverified_ebitda_addback" in reason for reason in mech.escalation_reasons)

    # CONSTITUTION.md Part II: human attestation can NEVER override a Layer 0 FAIL.
    after_human = apply_semantic_gate(mech, _human_attestation(challenge_sha))
    assert after_human.layer0_status == "FAIL"
    assert after_human.decision == "HARD_ABORT"
    assert after_human.semantic_attested is False
    assert verdict_exit_code(after_human) == EXIT_FAIL


def test_forbidden_placeholder_and_unapproved_ast_op_fail_closed_without_prose_false_positives(
    tmp_path: Path,
) -> None:
    # 1. Word "evaluation" in ChallengeTarget description MUST NOT trigger a false positive.
    clean_step = DerivationStep(
        step_id="s1",
        op="<=",
        inputs=("input:leverage",),
        axiom="arithmetic_basic",
        expr={"<=": [{"var": "leverage"}, 4.5]},
    )
    c_path, cfg_path, e_path, _, e_sha = _make_single_target_bundle(
        tmp_path / "clean",
        steps=(clean_step,),
        target_description="Annual credit evaluation without any sorry excuses.",
    )
    clean_verdict = run_comparator(c_path, cfg_path, e_path, e_sha, work_dir=tmp_path)
    assert clean_verdict.mechanical_status == "PASS"

    # 2. Buried "sorry" or "eval" AST operator in derivation_steps MUST FAIL / HARD_ABORT.
    for bad_expr in ({"sorry": True}, {"eval": "1+1"}):
        bad_step = DerivationStep(
            step_id="s1",
            op="<=",
            inputs=("input:leverage",),
            axiom="arithmetic_basic",
            expr={"and": [{"<=": [{"var": "leverage"}, 4.5]}, bad_expr]},
        )
        sub = tmp_path / f"bad_{next(iter(bad_expr))}"
        sub.mkdir()
        bc, bcfg, be, _, bsha = _make_single_target_bundle(sub, steps=(bad_step,))
        verdict = run_comparator(bc, bcfg, be, bsha, work_dir=tmp_path)
        assert verdict.mechanical_status == "FAIL"
        assert verdict.layer0_status == "FAIL"
        assert verdict.decision == "HARD_ABORT"


def test_cyclic_derivation_dag_fails_closed(tmp_path: Path) -> None:
    steps = (
        DerivationStep(step_id="a", op="+", inputs=("b",), axiom="arithmetic_basic", expr={}),
        DerivationStep(step_id="b", op="+", inputs=("a",), axiom="arithmetic_basic", expr={}),
    )
    c_path, cfg_path, e_path, _, e_sha = _make_single_target_bundle(tmp_path, steps=steps)
    verdict = run_comparator(c_path, cfg_path, e_path, e_sha, work_dir=tmp_path)
    assert verdict.mechanical_status == "FAIL"
    assert verdict.layer0_status == "FAIL"
    assert verdict.decision == "HARD_ABORT"
    assert any("cyclic step reference" in r for r in verdict.escalation_reasons)


def test_tampered_challenge_spec_or_export_sha256_mismatch_hard_aborts(tmp_path: Path) -> None:
    export_sha = sha256_file(VALID_EXPORT_PATH)

    # Wrong expected_export_sha256
    wrong_export = run_comparator(
        CHALLENGE_PATH, CONFIG_PATH, VALID_EXPORT_PATH, "f" * 64, work_dir=tmp_path
    )
    assert wrong_export.layer0_status == "FAIL"
    assert wrong_export.decision == "HARD_ABORT"
    assert any("export_sha256_mismatch" in r for r in wrong_export.escalation_reasons)

    # Tampered challenge_spec.json bytes against pinned comparator.json
    tampered_challenge = tmp_path / "challenge_spec.json"
    tampered_challenge.write_text(
        CHALLENGE_PATH.read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    wrong_challenge = run_comparator(
        tampered_challenge, CONFIG_PATH, VALID_EXPORT_PATH, export_sha, work_dir=tmp_path
    )
    assert wrong_challenge.layer0_status == "FAIL"
    assert wrong_challenge.decision == "HARD_ABORT"
    assert any("challenge_sha256_mismatch" in r for r in wrong_challenge.escalation_reasons)


def test_export_exceeding_max_export_bytes_declines_capacity_with_hold(tmp_path: Path) -> None:
    step = DerivationStep(
        step_id="s1",
        op="<=",
        inputs=("input:x",),
        axiom="arithmetic_basic",
        expr={"<=": [{"var": "x"}, 10]},
    )
    # Set comparator max_export_bytes smaller than serialized NDJSON size.
    c_path, cfg_path, e_path, c_sha, e_sha = _make_single_target_bundle(
        tmp_path, steps=(step,), max_export_bytes=100
    )
    verdict = run_comparator(c_path, cfg_path, e_path, e_sha, work_dir=tmp_path)
    assert verdict.mechanical_status == "DECLINED_CAPACITY"
    assert verdict.mechanical_passed is False
    assert verdict.layer0_status == "HOLD"
    assert verdict.decision == "ESCALATE_HITL"
    assert verdict_exit_code(verdict) == EXIT_HOLD

    # Even with a valid human attestation, DECLINED_CAPACITY never auto-commits.
    gated = apply_semantic_gate(verdict, _human_attestation(c_sha))
    assert gated.layer0_status == "HOLD"
    assert gated.decision == "ESCALATE_HITL"
    assert gated.semantic_attested is False

    # Exporter itself also refuses payloads exceeding max_export_bytes.
    with pytest.raises(ExportCapacityError):
        export_to_ndjson(
            [json.loads(e_path.read_text(encoding="utf-8").splitlines()[0])],
            tmp_path / "too_big.ndjson",
            max_export_bytes=50,
        )


def test_adam_halt_file_triggers_immediate_hold_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    halt_dir = tmp_path / "halted_cwd"
    halt_dir.mkdir()
    (halt_dir / ".adam_halt").write_text("emergency governance pause\n", encoding="utf-8")

    # Direct API call
    verdict = run_comparator(
        CHALLENGE_PATH,
        CONFIG_PATH,
        VALID_EXPORT_PATH,
        sha256_file(VALID_EXPORT_PATH),
        work_dir=halt_dir,
    )
    assert verdict.halted is True
    assert verdict.mechanical_status == "HALTED"
    assert verdict.layer0_status == "HOLD"
    assert verdict.decision == "ESCALATE_HITL"
    assert verdict_exit_code(verdict) == EXIT_HOLD

    # CLI with ADAM_HALT_FILE env var
    env_halt = tmp_path / "env_halt"
    env_halt.write_text("env kill latch", encoding="utf-8")
    monkeypatch.setenv("ADAM_HALT_FILE", str(env_halt))
    rc = cli_main(
        [
            "--challenge",
            str(CHALLENGE_PATH),
            "--config",
            str(CONFIG_PATH),
            "--export",
            str(VALID_EXPORT_PATH),
            "--export-sha256",
            sha256_file(VALID_EXPORT_PATH),
        ]
    )
    assert rc == EXIT_HOLD
    payload = json.loads(capsys.readouterr().out)
    assert payload["halted"] is True
    assert payload["layer0_status"] == "HOLD"
    assert payload["prov_o_trace"]["prov:wasInvalidatedBy"] == "adam:kill_latch"


def test_canonical_ndjson_determinism_and_blinding_strip(tmp_path: Path) -> None:
    sig = sha256_canonical({"target": "cov_1", "output": "boolean"})
    noisy_record_a = {
        "record_id": "rec-det",
        "target_id": "cov_1",
        "signature_hash": sig,
        "output_type": "boolean",
        "used_axioms": ["arithmetic_basic"],
        "derivation_steps": [
            {
                "step_id": "s1",
                "op": "<=",
                "inputs": ["input:x"],
                "axiom": "arithmetic_basic",
                "expr": {"<=": [{"var": "x"}, 4.5]},
            }
        ],
        "producer_family": "claude",
        "chain_of_thought": "secret reasoning trace",
        "stated_confidence": 0.99,
        "extra_untrusted_field": "drop_me",
    }
    # Reordered keys and different CoT/confidence must produce byte-identical blind output.
    noisy_record_b = {
        "stated_confidence": 0.41,
        "producer_family": "openai",
        "used_axioms": ["arithmetic_basic"],
        "output_type": "boolean",
        "derivation_steps": noisy_record_a["derivation_steps"],
        "signature_hash": sig,
        "target_id": "cov_1",
        "record_id": "rec-det",
        "reasoning": "completely different CoT",
    }
    out_a = tmp_path / "a.ndjson"
    out_b = tmp_path / "b.ndjson"
    sha_a = export_to_ndjson([noisy_record_a], out_a)
    sha_b = export_to_ndjson([noisy_record_b], out_b)

    assert sha_a == sha_b
    bytes_a = out_a.read_bytes()
    assert bytes_a == out_b.read_bytes()
    assert b"\r\n" not in bytes_a
    parsed = json.loads(bytes_a.decode("utf-8").splitlines()[0])
    assert parsed["producer_family"] is None
    assert "chain_of_thought" not in parsed
    assert "stated_confidence" not in parsed
    assert "extra_untrusted_field" not in parsed


def test_external_kernel_adapter_protocol_and_subprocess_adapter(tmp_path: Path) -> None:
    step = DerivationStep(
        step_id="s1",
        op="<=",
        inputs=("input:x",),
        axiom="arithmetic_basic",
        expr={"<=": [{"var": "x"}, 10]},
    )
    c_path, cfg_path, e_path, _, e_sha = _make_single_target_bundle(
        tmp_path,
        steps=(step,),
        required_checkers=("ast_axiom_and_dag", "rust_pdil_stub"),
    )

    # Missing required external checker fails closed.
    missing = run_comparator(c_path, cfg_path, e_path, e_sha, work_dir=tmp_path)
    assert missing.mechanical_status == "FAIL"
    assert any("missing required checker: rust_pdil_stub" in r for r in missing.escalation_reasons)

    # Providing the external adapter passes quorum.
    with_stub = run_comparator(
        c_path,
        cfg_path,
        e_path,
        e_sha,
        external_adapters=(_StubExternalAdapter("rust_pdil_stub", status="PASS"),),
        work_dir=tmp_path,
    )
    assert with_stub.mechanical_status == "PASS"
    assert len(with_stub.checker_results) == 2

    # SubprocessKernelAdapter executes an isolated helper process cleanly.
    helper_script = tmp_path / "stub_kernel.py"
    helper_script.write_text(
        "import json\n"
        "print(json.dumps({'checker_name': 'rust_pdil_stub', 'status': 'PASS', "
        "'checked_records': 1, 'errors': []}))\n",
        encoding="utf-8",
    )
    sub_adapter = SubprocessKernelAdapter("rust_pdil_stub", [sys.executable, str(helper_script)])
    with_sub = run_comparator(
        c_path,
        cfg_path,
        e_path,
        e_sha,
        external_adapters=(sub_adapter,),
        work_dir=tmp_path,
    )
    assert with_sub.mechanical_status == "PASS"


def test_review_packet_contains_spec_and_policy_without_raw_derivations(tmp_path: Path) -> None:
    export_sha = sha256_file(VALID_EXPORT_PATH)
    spec = ChallengeSpec.model_validate(json.loads(CHALLENGE_PATH.read_text(encoding="utf-8")))
    cfg = ComparatorConfig.model_validate(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))

    verdict = run_comparator(
        CHALLENGE_PATH, CONFIG_PATH, VALID_EXPORT_PATH, export_sha, work_dir=tmp_path
    )
    packet = build_review_packet(spec, cfg, verdict)
    packet_path = write_review_packet(packet, tmp_path / "REVIEW_PACKET.json")

    reloaded = SpecReviewPacket.model_validate(json.loads(packet_path.read_text(encoding="utf-8")))
    raw_text = packet_path.read_text(encoding="utf-8")
    assert reloaded.requires_human_signoff is True
    assert reloaded.challenge_sha256 == verdict.challenge_sha256
    assert "derivation_steps" not in raw_text
    assert "rec-leverage-001" not in raw_text
