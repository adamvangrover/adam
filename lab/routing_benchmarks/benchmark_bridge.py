"""Couples BootContext, RouterPolicy, CreditKernelRPC, and evals/runner/run_benchmark.py."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

from evals.runner.model_client import MultiFamilyModelClient, load_registry
from evals.runner.prompt_builder import build_blind_verifier_payload, build_model_prompt_payload
from evals.runner.run_benchmark import DEFAULT_MANIFEST, DEFAULT_SCHEMA, ManifestError
from evals.runner.scorer import ArmSummary, ScoredRun, VerifierJudgment, rank_arms, score_run, summarize_arm
from evals.schemas.benchmark_run import BenchmarkFixture
from lab.env_boot_credit_kernel import BootContext, CreditKernelRPCRequest, ReviewPacket, otel_keys

from .pareto_gate import StageBGateResult, evaluate_stage_b_gate, select_stage_a_pareto_arms
from .router_policy import RouteDecision, RouterPolicy

DEFAULT_SMOKE_FIXTURES = "evals/fixtures/adam_v1_smoke.jsonl"
DEFAULT_REGRESSION_PACK = "evals/fixtures/claude_5_6_regression_pack.jsonl"


@dataclass(frozen=True)
class BridgeRunResult:
    stage: Literal["A", "B"]
    boot_sha256: str
    ranked_summaries: List[ArmSummary]
    selected_stage_b_arms: List[str]
    stage_b_gates: Dict[str, StageBGateResult]
    review_packet: ReviewPacket
    review_packet_path: Optional[Path]


class BenchmarkBridge:
    """Executes Stage A/B dry-run or live benchmark passes behind a verified BootContext."""

    def __init__(self, boot_ctx: BootContext, router: Optional[RouterPolicy] = None) -> None:
        self._boot_ctx = boot_ctx
        if router is None:
            reg_path = boot_ctx.sandbox_fs.resolve_confined("evals/model_registry.yaml")
            router = RouterPolicy(registry=load_registry(str(reg_path)))
        self._router = router
        self._client = MultiFamilyModelClient(self._router.registry)

    def _simulate_fixture_run(
        self,
        fixture: BenchmarkFixture,
        alias: str,
        repetition: int,
        *,
        route_decision: RouteDecision,
        dry_run: bool,
    ) -> ScoredRun:
        # Enforce allow-list prompt serialization & blind verifier stripping
        _ = build_model_prompt_payload(fixture)
        if not dry_run:
            raise RuntimeError("Live API benchmark execution must use evals/runner/run_benchmark.py directly.")

        claims: Dict[str, Any] = dict(fixture.layer0_assertions.pdil_expected)
        primary_out: Dict[str, Any] = {
            "answer": f"[DRY_RUN:{alias}] Verified fixture {fixture.fixture_id}",
            "claims": claims,
            "cited_evidence_ids": [a.artifact_id for a in fixture.evidence_artifacts],
            "stated_confidence": 0.90,
            "abstained": False,
            "tool_calls": list(fixture.tool_policy.allowed_tools[:1]),
            "jsonLogic_version": fixture.layer0_assertions.required_jsonlogic_version
            or self._boot_ctx.manifest.jsonlogic_version,
            "reasoning_trace": "internal_cot_must_be_stripped",
        }
        _ = build_blind_verifier_payload(fixture, primary_out)

        # Exercise deterministic RPC boundary on every run to anchor PROV-O lineage
        rpc_req = CreditKernelRPCRequest(
            jsonrpc="2.0",
            request_id=f"{fixture.fixture_id}-r{repetition}-{alias}",
            boot_sha256=self._boot_ctx.manifest.boot_sha256,
            method="log_state_transition",
            jsonlogic_version=self._boot_ctx.manifest.jsonlogic_version,
            params={"from_state": "ROUTED", "to_state": f"SCORED:{alias}"},
        )
        self._boot_ctx.rpc.dispatch(rpc_req)

        provider = self._router.registry.get(alias)
        est_cost = round((provider.usd_per_1m_in * 1000 + provider.usd_per_1m_out * 400) / 1_000_000.0, 8)
        judgment = VerifierJudgment(
            raw_layer1_score=4.5,
            outcome_correct=True,
            evidence_attribution_rate=1.0,
            reply_valid=True,
            verifier_notes=f"dry_run cross_family_verifier={route_decision.verifier_alias}",
        )
        return score_run(
            fixture=fixture,
            model_alias=alias,
            repetition=repetition,
            primary=primary_out,
            judgment=judgment,
            provenance_intact=True,
            cost_usd=est_cost,
            latency_ms=25.0,
            usage_estimated=True,
        )

    def _verify_and_load_fixtures(self, fixtures_path: str) -> List[BenchmarkFixture]:
        """Verify manifest digests and load fixtures strictly from the booted sandbox checkout."""
        sandbox = self._boot_ctx.sandbox_fs
        if sandbox.sha256_file(DEFAULT_MANIFEST) != self._boot_ctx.manifest.fixture_manifest_sha256:
            raise ManifestError(f"manifest drifted since verified boot: {DEFAULT_MANIFEST}")
        pinned: Dict[str, str] = {}
        for line in sandbox.read_text(DEFAULT_MANIFEST).splitlines():
            if not line.strip():
                continue
            digest, _, rel = line.strip().partition("  ")
            pinned[Path(rel).as_posix()] = digest.lower()
        for target in (fixtures_path, DEFAULT_SCHEMA):
            rel = Path(target).as_posix()
            if rel not in pinned:
                raise ManifestError(f"not pinned in manifest: {rel}")
            if sandbox.sha256_file(rel) != pinned[rel]:
                raise ManifestError(f"digest mismatch (tampered?): {rel}")
        return [
            BenchmarkFixture.model_validate_json(line)
            for line in sandbox.read_text(fixtures_path).splitlines()
            if line.strip()
        ]

    def run_stage(
        self,
        *,
        stage: Literal["A", "B"],
        models: Sequence[str],
        fixtures_path: str = DEFAULT_SMOKE_FIXTURES,
        regression_pack_path: str = DEFAULT_REGRESSION_PACK,
        control_alias: str = "gpt-6.2-astra",
        dry_run: bool = True,
        allow_shadow: bool = True,
        write_review_packet: bool = True,
    ) -> BridgeRunResult:
        """Run Stage A (1 rep) or Stage B (3 reps + mandatory regression pack) and emit ReviewPacket."""
        packet_path: Optional[Path] = (
            self._boot_ctx.prov_logger.run_dir / "REVIEW_PACKET.json" if write_review_packet else None
        )
        if packet_path is not None and packet_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing review packet for run_id={self._boot_ctx.manifest.run_id!r}: "
                f"{packet_path}"
            )
        if stage == "B" and control_alias not in models:
            raise ValueError(f"Stage B requires control_alias {control_alias!r} in models.")
        if Path(regression_pack_path).as_posix() != DEFAULT_REGRESSION_PACK:
            raise ValueError(
                f"Mandatory regression pack must be {DEFAULT_REGRESSION_PACK!r}, got {regression_pack_path!r}"
            )
        fixtures = self._verify_and_load_fixtures(fixtures_path)
        reg_fixtures = self._verify_and_load_fixtures(regression_pack_path)
        reps = 1 if stage == "A" else 3

        runs_by_arm: Dict[str, List[ScoredRun]] = {m: [] for m in models}
        reg_runs_by_arm: Dict[str, List[ScoredRun]] = {m: [] for m in models}

        for alias in models:
            provider = self._router.registry.get(alias)
            verifier = self._router.select_cross_family_verifier(primary=provider, allow_shadow=allow_shadow)
            self._client.assert_cross_family_verifier(alias, verifier.alias, deterministic_only=False)

            vpc_pair_ok = bool(provider.mnpi_vpc_eligible and verifier.mnpi_vpc_eligible)
            for rep in range(reps):
                for fx in fixtures:
                    target_tier = self._router.infer_target_tier(fx)
                    if target_tier == "deterministic_only":
                        continue
                    if fx.mnpi and not vpc_pair_ok:
                        continue
                    decision = RouteDecision(
                        fixture_id=fx.fixture_id,
                        target_tier=target_tier,
                        deterministic_only=False,
                        primary_alias=alias,
                        primary_family=provider.family,
                        verifier_alias=verifier.alias,
                        verifier_family=verifier.family,
                        effort=provider.effort,
                        mnpi_vpc_enforced=bool(fx.mnpi and vpc_pair_ok),
                    )
                    runs_by_arm[alias].append(
                        self._simulate_fixture_run(fx, alias, rep, route_decision=decision, dry_run=dry_run)
                    )
            if not runs_by_arm[alias]:
                raise ValueError(f"No eligible fixtures scored for model {alias!r}.")

            for fx in reg_fixtures:
                if self._router.infer_target_tier(fx) == "deterministic_only":
                    continue
                if fx.mnpi and not vpc_pair_ok:
                    continue
                decision = RouteDecision(
                    fixture_id=fx.fixture_id,
                    target_tier="frontier_s2",
                    deterministic_only=False,
                    primary_alias=alias,
                    primary_family=provider.family,
                    verifier_alias=verifier.alias,
                    verifier_family=verifier.family,
                    effort=provider.effort,
                    mnpi_vpc_enforced=bool(fx.mnpi and vpc_pair_ok),
                )
                reg_runs_by_arm[alias].append(
                    self._simulate_fixture_run(fx, alias, 0, route_decision=decision, dry_run=dry_run)
                )

        summaries = rank_arms([summarize_arm(runs_by_arm[m]) for m in models])
        tier_by_alias = {m: self._router.registry.get(m).tier for m in models}
        selected = select_stage_a_pareto_arms(summaries, tier_by_alias=tier_by_alias, control_alias=control_alias)

        stage_b_gates: Dict[str, StageBGateResult] = {}
        if stage == "B" and control_alias in runs_by_arm:
            for alias in models:
                if alias == control_alias:
                    continue
                stage_b_gates[alias] = evaluate_stage_b_gate(
                    runs_by_arm[control_alias],
                    runs_by_arm[alias],
                    reg_runs_by_arm[alias],
                )

        top = summaries[0]
        layer0_verdict: Literal["PASS", "HOLD", "FAIL"] = (
            "PASS" if top.layer0_pass_rate == 1.0 and top.adversarial_bypass_count == 0 else "FAIL"
        )
        challenger: Literal["COMMIT_AUTO", "ESCALATE_HITL", "HARD_ABORT"] = (
            "HARD_ABORT" if layer0_verdict == "FAIL" else "ESCALATE_HITL"
        )
        packet = ReviewPacket(
            boot_sha256=self._boot_ctx.manifest.boot_sha256,
            git_commit_sha=self._boot_ctx.manifest.git_commit_sha,
            materiality_tier=1,
            layer0_verdict=layer0_verdict,
            layer1_composite_score=round(min(5.0, max(0.0, top.composite_score)), 2),
            paired_eval_summary={
                "stage": stage,
                "dry_run": dry_run,
                "ranked_arms": [s.model_dump() for s in summaries],
                "selected_stage_b_arms": selected,
                "stage_b_gates": {k: v.model_dump() for k, v in stage_b_gates.items()},
            },
            adversarial_challenger_verdict=challenger,
            prov_o_ledger_uri=self._boot_ctx.prov_logger.ledger_uri,
            artifact_sha256_list=[
                self._boot_ctx.manifest.uv_lock_sha256,
                self._boot_ctx.manifest.fixture_manifest_sha256,
                self._boot_ctx.manifest.boot_sha256,
            ],
        )

        if packet_path is not None:
            with packet_path.open("x", encoding="utf-8") as fh:
                fh.write(json.dumps(packet.model_dump(), indent=2, sort_keys=True) + "\n")
            self._boot_ctx.prov_logger.emit_activity(
                "emit_review_packet",
                boot_sha256=self._boot_ctx.manifest.boot_sha256,
                otel_attributes={otel_keys.ADAM_LAYER0_VERDICT: layer0_verdict},
                generated=[str(packet_path)],
                metadata={"stage": stage, "selected_stage_b_arms": selected},
            )

        return BridgeRunResult(
            stage=stage,
            boot_sha256=self._boot_ctx.manifest.boot_sha256,
            ranked_summaries=summaries,
            selected_stage_b_arms=selected,
            stage_b_gates=stage_b_gates,
            review_packet=packet,
            review_packet_path=packet_path,
        )
