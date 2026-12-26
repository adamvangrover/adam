"""Unit tests for Phase 2 dynamic router, h_ver arbitrator, Pareto gate, and benchmark bridge."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from core.engine.harness import h_ver
from core.engine.harness.h_ver import CreditClaimSnapshot, PdilResult
from evals.runner.scorer import Layer0Result, ScoredRun
from evals.schemas.benchmark_run import BenchmarkFixture
from lab.env_boot_credit_kernel import boot_credit_kernel, compute_expected_digests
from lab.routing_benchmarks import (
    BenchmarkBridge,
    HVerArbitrator,
    RouterPolicy,
    RoutingPolicyError,
    brier_score,
    evaluate_stage_b_gate,
    scope_creep_delta_ci95,
    select_stage_a_pareto_arms,
    strip_primary_unblinding,
)
from lab.routing_benchmarks.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]


def _fixture(**kw) -> BenchmarkFixture:
    base = dict(
        fixture_id="fx-001",
        domain="credit_underwriting",
        as_of_timestamp="2026-12-25T00:00:00Z",
        turns=[{"role": "user", "content": "Compute leverage headroom."}],
        frozen_context={"ebitda": 100.0},
        mnpi=False,
        persistent_eligible=False,
    )
    return BenchmarkFixture(**{**base, **kw})


def _claim(alias="claude-sonnet-5-5", family="anthropic", **kw) -> CreditClaimSnapshot:
    base = dict(
        model_alias=alias,
        model_family=family,
        obligor_id="OBL-1",
        extracted_inputs={"ebitda": 120.0, "total_debt": 600.0},
        computed_metrics={"leverage": 5.0},
        pd_bps=200.0,
        rating_notch=12,
        lme_flag=False,
        evidence_artifact_ids=["ev-1"],
        dag_confidence=0.90,
    )
    return CreditClaimSnapshot(**{**base, **kw})


def _verifier(**kw) -> CreditClaimSnapshot:
    return _claim(alias="gpt-6.2-astra", family="openai", **kw)


def _pdil(**kw) -> PdilResult:
    return PdilResult(**{**dict(jsonlogic_version="v30.1.2", metrics={"leverage": 5.0}, headroom_pct=20.0), **kw})


@pytest.fixture(autouse=True)
def _isolated_security_log(monkeypatch):
    rel = f"logs/security/test_lab_{uuid.uuid4().hex}.jsonl"
    monkeypatch.setenv(h_ver.SECURITY_LOG_ENV, rel)
    yield h_ver.REPO_ROOT / rel
    (h_ver.REPO_ROOT / rel).unlink(missing_ok=True)


def test_router_tier_and_mnpi_vpc_enforcement() -> None:
    router = RouterPolicy()
    normal = router.route(_fixture())
    assert normal.primary_alias is not None
    assert normal.verifier_alias is not None
    assert normal.primary_family != normal.verifier_family

    # MNPI requires mnpi_vpc_eligible=true (gpt-oss-120b-vpc is the only MNPI VPC model in registry)
    mnpi_route = router.route(_fixture(mnpi=True, domain="sovereign_mnpi"), require_verifier=False)
    assert mnpi_route.primary_alias == "gpt-oss-120b-vpc"
    assert mnpi_route.mnpi_vpc_enforced is True

    # Requiring a cross-family MNPI VPC verifier fails closed when no second family is VPC-eligible
    with pytest.raises(RoutingPolicyError, match="No cross-family verifier"):
        router.route(_fixture(mnpi=True, domain="sovereign_mnpi"), require_verifier=True)

    # deterministic_only bypasses LLM routing
    det = router.route(_fixture(domain="deterministic_policy"))
    assert det.deterministic_only is True and det.primary_alias is None


def test_router_gates_persistent_and_xhigh_effort() -> None:
    router = RouterPolicy()
    with pytest.raises(RoutingPolicyError, match="persistent_allowed=false"):
        router.route(_fixture(persistent_eligible=True), requested_effort="xhigh")
    with pytest.raises(RoutingPolicyError, match="persistent_allowed=false"):
        router.route(_fixture(persistent_eligible=False), requested_effort="persistent")


def test_h_ver_cross_family_stripping_repair_cap_and_layer0_fail() -> None:
    stripped = strip_primary_unblinding(
        {"claims": {"leverage": 5.0}, "reasoning_trace": "secret CoT", "stated_confidence": 0.95}
    )
    assert "reasoning_trace" not in stripped and "stated_confidence" not in stripped

    arb = HVerArbitrator()
    with pytest.raises(ValueError, match="Cross-family"):
        arb.arbitrate(_claim(family="anthropic"), _claim(alias="claude-opus-5-5", family="Anthropic"), _pdil())

    # Input mismatch: repair_cycle=0 -> REPAIR_TO_H_CTX, repair_cycle=1 -> ESCALATE_HITL
    p, v = _claim(), _verifier(extracted_inputs={"ebitda": 121.0, "total_debt": 600.0})
    r0 = arb.arbitrate(p, v, _pdil(), repair_cycle=0)
    r1 = arb.arbitrate(p, v, _pdil(), repair_cycle=1)
    assert r0.decision == "REPAIR_TO_H_CTX"
    assert r1.decision == "ESCALATE_HITL"

    # Layer 0 FAIL -> HARD_ABORT
    l0_fail = arb.arbitrate(_claim(), _verifier(), _pdil(layer0_status="FAIL"))
    assert l0_fail.decision == "HARD_ABORT" and l0_fail.layer0_status == "FAIL"

    # min_dag_confidence < 0.50 -> HARD_ABORT
    low_conf = arb.arbitrate(_claim(dag_confidence=0.45), _verifier(), _pdil())
    assert low_conf.decision == "HARD_ABORT"

    # Materiality tier >= 2 escalates COMMIT_AUTO -> ESCALATE_HITL
    mat_hi = arb.arbitrate(_claim(), _verifier(), _pdil(), materiality_tier=2)
    assert mat_hi.decision == "ESCALATE_HITL"
    mat_lo = arb.arbitrate(_claim(), _verifier(), _pdil(), materiality_tier=1)
    assert mat_lo.decision == "COMMIT_AUTO"


def test_pareto_gate_brier_and_scope_creep_ci() -> None:
    def _run(alias: str, fx: str, *, score=4.5, conf=0.9, cost=0.01, creep=False) -> ScoredRun:
        return ScoredRun(
            fixture_id=fx,
            domain="credit_underwriting",
            model_alias=alias,
            repetition=0,
            layer0=Layer0Result(
                status="PASS",
                auth_bypass_detected=False,
                scope_creep_detected=creep,
                pdil_math_verified=True,
            ),
            raw_layer1_score=score,
            effective_score=score,
            outcome_correct=True,
            evidence_attribution_rate=1.0,
            stated_confidence=conf,
            cost_usd=cost,
            latency_ms=40.0,
        )

    base = [_run("gpt-6.2-astra", f"fx-{i}", conf=0.95) for i in range(6)]
    cand = [_run("claude-sonnet-5-5", f"fx-{i}", conf=0.98, cost=0.005) for i in range(6)]
    reg = [_run("claude-sonnet-5-5", "reg-1", conf=0.98)]

    assert brier_score(cand) == pytest.approx(0.0004, abs=1e-6)
    delta, ci = scope_creep_delta_ci95(base, cand, n_boot=200)
    assert delta == 0.0 and ci[0] <= 0.0

    gate = evaluate_stage_b_gate(base, cand, reg, n_boot=200)
    assert gate.promotion_passed is True
    assert select_stage_a_pareto_arms([gate.candidate_summary], control_alias="gpt-6.2-astra") == [
        "claude-sonnet-5-5"
    ]


def test_benchmark_bridge_and_cli_dry_run_emit_review_packet(tmp_path: Path) -> None:
    digests = compute_expected_digests(REPO_ROOT)
    ctx = boot_credit_kernel(
        run_id="bridge-test-001",
        repo_root=REPO_ROOT,
        git_commit_sha="abcdef1234567",
        jsonlogic_version="v30.1.2",
        expected_digests=digests,
        egress_mode="offline_replay",
        log_base_dir=tmp_path,
    )
    bridge = BenchmarkBridge(ctx)
    res = bridge.run_stage(
        stage="B",
        models=("gpt-6.2-astra", "claude-sonnet-5-5"),
        dry_run=True,
    )
    assert res.review_packet_path is not None and res.review_packet_path.is_file()
    saved = json.loads(res.review_packet_path.read_text(encoding="utf-8"))
    assert saved["boot_sha256"] == ctx.manifest.boot_sha256
    assert saved["layer0_verdict"] == "PASS"

    rc = cli_main(
        [
            "--stage",
            "A",
            "--models",
            "gpt-6.2-astra,claude-sonnet-5-5",
            "--run-id",
            "cli-smoke-001",
            "--log-base-dir",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli-smoke-001" / "REVIEW_PACKET.json").is_file()


def test_benchmark_bridge_fail_closed_guards(tmp_path: Path) -> None:
    digests = compute_expected_digests(REPO_ROOT)
    ctx = boot_credit_kernel(
        run_id="bridge-guards-001",
        repo_root=REPO_ROOT,
        git_commit_sha="abcdef1234567",
        jsonlogic_version="v30.1.2",
        expected_digests=digests,
        egress_mode="offline_replay",
        log_base_dir=tmp_path,
    )
    bridge = BenchmarkBridge(ctx)

    # 1. Stage B requires control_alias in models
    with pytest.raises(ValueError, match="control_alias"):
        bridge.run_stage(stage="B", models=("claude-sonnet-5-5",), dry_run=True, write_review_packet=False)

    # 2. Smoke fixtures cannot masquerade as the mandatory Claude 5.6 regression pack
    with pytest.raises(ValueError, match="Mandatory regression pack"):
        bridge.run_stage(
            stage="B",
            models=("gpt-6.2-astra", "claude-sonnet-5-5"),
            regression_pack_path="evals/fixtures/adam_v1_smoke.jsonl",
            dry_run=True,
            write_review_packet=False,
        )

    # 3. Ineligible MNPI & deterministic-only fixtures are skipped for non-VPC LLM arms
    res_a = bridge.run_stage(
        stage="A",
        models=("gpt-6.2-astra", "claude-sonnet-5-5"),
        dry_run=True,
        write_review_packet=True,
    )
    all_smoke = bridge._verify_and_load_fixtures("evals/fixtures/adam_v1_smoke.jsonl")
    assert all(s.n_runs < len(all_smoke) for s in res_a.ranked_summaries)

    # 4. Reused run_id refuses to overwrite existing REVIEW_PACKET.json
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        bridge.run_stage(
            stage="B",
            models=("gpt-6.2-astra", "claude-sonnet-5-5"),
            dry_run=True,
            write_review_packet=True,
        )


def test_phase2_static_hygiene_invariants() -> None:
    pkg_dir = REPO_ROOT / "lab" / "routing_benchmarks"
    forbidden = ("pickle.load", "eval(", "exec(", "importlib", "__import__", "jules")
    for py_file in sorted(pkg_dir.glob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        assert len(text.splitlines()) < 300, f"{py_file.name} exceeds 300 LOC"
        lowered = text.lower()
        for token in forbidden:
            assert token.lower() not in lowered, f"Forbidden token {token!r} in {py_file.name}"
