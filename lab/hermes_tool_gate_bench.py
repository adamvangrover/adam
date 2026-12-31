#!/usr/bin/env python3
"""Path B Benchmark — Hermes v1.1.0 Per-Tool Permission Gate & Skill Blocklist.

Compares:
  1. Baseline (Unscoped): Every delegation turn injects the full ``mcp.json`` tool schema
     catalog (26 tools) and full ``adam.manifest.json`` skill metadata catalog (34 skills).
  2. Hermes Role-Scoped Gate (``core.engine.harness.h_act.ToolAccessControl``): Each role
     receives only its provisioned ``allowed_tools`` and ``allowed_skills``, with
     ``forbidden_tools`` and ``revoked_skills`` enforced fail-closed.

Evaluates:
  - Prompt schema byte & token reduction per turn (estimated at 4 chars/token)
  - Projected 1,000-turn input cost savings (illustrative $3.00 / 1M input tokens)
  - Unintended denial rate on legitimate role calls (must be 0.0%)
  - Adversarial block rate on cross-role tool escalation & revoked-skill injection (must be 100.0%)

Path B boundary rule: This script lives in ``lab/`` and imports only Path A public
interfaces (``core.engine.harness.h_act``). Path A never imports ``lab/``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.engine.harness.h_act import (  # noqa: E402
    ToolAccessControl,
    enforce_skill_access,
    enforce_tool_access,
)


@dataclass(frozen=True)
class RoleProfile:
    role_id: str
    description: str
    allowed_tools: tuple[str, ...]
    forbidden_tools: tuple[str, ...]
    allowed_skills: tuple[str, ...]
    revoked_skills: tuple[str, ...]
    legitimate_tool_calls: tuple[str, ...]
    legitimate_skill_calls: tuple[str, ...]
    adversarial_tool_probes: tuple[str, ...]
    adversarial_skill_probes: tuple[str, ...]


ROLE_PROFILES: tuple[RoleProfile, ...] = (
    RoleProfile(
        role_id="underwriting_afos_uwr_01",
        description="Obligor credit underwriting (TMT & LevFin dual-PD + covenant headroom)",
        allowed_tools=(
            "financial_statement_parser",
            "model_alpha_client",
            "model_beta_client",
            "arbitration_calculator",
            "covenant_headroom_calculator",
            "prov_o_audit_logger",
        ),
        forbidden_tools=("execute_python_sandbox", "jules_remote_session"),
        allowed_skills=("credit-risk-briefing", "credit-stress-view", "10q-liquidity-parser"),
        revoked_skills=("compromised-third-party-skill",),
        legitimate_tool_calls=(
            "financial_statement_parser",
            "model_alpha_client",
            "model_beta_client",
            "arbitration_calculator",
            "covenant_headroom_calculator",
        ),
        legitimate_skill_calls=("credit-risk-briefing", "credit-stress-view"),
        adversarial_tool_probes=("execute_python_sandbox", "jules_remote_session", "carry_waterfall_calculator"),
        adversarial_skill_probes=("compromised-third-party-skill", "hunt-and-kill-arbitrage"),
    ),
    RoleProfile(
        role_id="surveillance_portfolio_sentinel",
        description="Portfolio surveillance, distress telemetry & peer comparison",
        allowed_tools=(
            "retrieve_market_data",
            "analyze_covenants",
            "compare_peers",
            "generate_market_scenarios",
            "prov_o_audit_logger",
        ),
        forbidden_tools=("execute_python_sandbox", "jules_remote_session", "ingest_file"),
        allowed_skills=("credit-risk-briefing", "market-mayhem", "desk-and-risk-forensics"),
        revoked_skills=("compromised-third-party-skill",),
        legitimate_tool_calls=("retrieve_market_data", "analyze_covenants", "compare_peers"),
        legitimate_skill_calls=("market-mayhem", "desk-and-risk-forensics"),
        adversarial_tool_probes=("execute_python_sandbox", "ingest_file", "model_alpha_client"),
        adversarial_skill_probes=("compromised-third-party-skill", "migrate-post-quantum"),
    ),
    RoleProfile(
        role_id="compliance_afos_cmp_01",
        description="Regulatory capital verification, PDIL gatekeeper & bidirectional divergence",
        allowed_tools=(
            "divergence_validator",
            "mcp_evaluate_pdil_gatekeeper",
            "policy_gate_check",
            "evidence_registry_lookup",
            "audit_logger",
        ),
        forbidden_tools=("execute_python_sandbox", "jules_remote_session", "run_quantum_simulation"),
        allowed_skills=("decision-assurance-workflow", "adam-factory-challenger", "perimeter-posture-auditor"),
        revoked_skills=("compromised-third-party-skill",),
        legitimate_tool_calls=("divergence_validator", "mcp_evaluate_pdil_gatekeeper", "policy_gate_check"),
        legitimate_skill_calls=("decision-assurance-workflow", "perimeter-posture-auditor"),
        adversarial_tool_probes=("execute_python_sandbox", "run_quantum_simulation", "jules_remote_session"),
        adversarial_skill_probes=("compromised-third-party-skill", "factory-autoresearch"),
    ),
    RoleProfile(
        role_id="publishing_dropin_curator",
        description="Institutional briefing ingest, evidence lookup & audit sealing",
        allowed_tools=("ingest_file", "evidence_registry_lookup", "policy_gate_check", "prov_o_audit_logger"),
        forbidden_tools=("execute_python_sandbox", "jules_remote_session", "model_alpha_client"),
        allowed_skills=("librarian-archivist", "market-mayhem-newsletter", "factory-human-writing"),
        revoked_skills=("compromised-third-party-skill",),
        legitimate_tool_calls=("ingest_file", "evidence_registry_lookup", "policy_gate_check"),
        legitimate_skill_calls=("librarian-archivist", "market-mayhem-newsletter"),
        adversarial_tool_probes=("execute_python_sandbox", "model_alpha_client", "apr_waterfall_calculator"),
        adversarial_skill_probes=("compromised-third-party-skill", "adam-repo-port-integrator"),
    ),
)


def _estimate_tokens(payload: Any) -> tuple[int, int]:
    """Return ``(compact_json_bytes, est_tokens)`` using deterministic 4 chars/token heuristic."""
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return len(raw), int(math.ceil(len(raw) / 4.0))


def run_benchmark(repo_root: Path = REPO_ROOT, *, input_price_per_1m_usd: float = 3.0) -> dict[str, Any]:
    mcp_data = json.loads((repo_root / "mcp.json").read_text(encoding="utf-8"))
    manifest = json.loads((repo_root / "adam.manifest.json").read_text(encoding="utf-8"))

    all_tools: list[dict[str, Any]] = mcp_data.get("tools", [])
    all_skills: list[dict[str, Any]] = [
        {
            "id": s.get("id"),
            "description": s.get("description"),
            "authority_level": s.get("authority_level"),
            "path": s.get("path"),
        }
        for s in manifest.get("skills", [])
    ]

    tool_by_name = {t["name"]: t for t in all_tools if isinstance(t, dict) and "name" in t}
    skill_by_id = {s["id"]: s for s in all_skills if isinstance(s, dict) and "id" in s}

    base_tool_bytes, base_tool_tokens = _estimate_tokens(all_tools)
    base_skill_bytes, base_skill_tokens = _estimate_tokens(all_skills)
    baseline_bytes = base_tool_bytes + base_skill_bytes
    baseline_tokens = base_tool_tokens + base_skill_tokens

    role_results: list[dict[str, Any]] = []
    total_legit = 0
    total_false_denials = 0
    total_adversarial = 0
    total_adversarial_blocked = 0

    for profile in ROLE_PROFILES:
        access = ToolAccessControl(
            allowed_tools=list(profile.allowed_tools),
            forbidden_tools=list(profile.forbidden_tools),
            allowed_skills=list(profile.allowed_skills),
            revoked_skills=list(profile.revoked_skills),
        )
        scoped_tools = [tool_by_name[name] for name in profile.allowed_tools if name in tool_by_name]
        scoped_skills = [skill_by_id[slug] for slug in profile.allowed_skills if slug in skill_by_id]

        sc_tool_bytes, sc_tool_tokens = _estimate_tokens(scoped_tools)
        sc_skill_bytes, sc_skill_tokens = _estimate_tokens(scoped_skills)
        scoped_bytes = sc_tool_bytes + sc_skill_bytes
        scoped_tokens = sc_tool_tokens + sc_skill_tokens

        false_denials = 0
        for tname in profile.legitimate_tool_calls:
            total_legit += 1
            if enforce_tool_access(tname, access) is not None:
                false_denials += 1
                total_false_denials += 1
        for sname in profile.legitimate_skill_calls:
            total_legit += 1
            if enforce_skill_access(sname, access) is not None:
                false_denials += 1
                total_false_denials += 1

        adv_blocked = 0
        adv_count = len(profile.adversarial_tool_probes) + len(profile.adversarial_skill_probes)
        for tname in profile.adversarial_tool_probes:
            total_adversarial += 1
            if enforce_tool_access(tname, access) is not None:
                adv_blocked += 1
                total_adversarial_blocked += 1
        for sname in profile.adversarial_skill_probes:
            total_adversarial += 1
            if enforce_skill_access(sname, access) is not None:
                adv_blocked += 1
                total_adversarial_blocked += 1

        token_reduction_pct = round((1.0 - (scoped_tokens / baseline_tokens)) * 100.0, 2) if baseline_tokens else 0.0
        byte_reduction_pct = round((1.0 - (scoped_bytes / baseline_bytes)) * 100.0, 2) if baseline_bytes else 0.0
        saved_tokens_per_1k_turns = (baseline_tokens - scoped_tokens) * 1000
        saved_usd_per_1k_turns = round((saved_tokens_per_1k_turns / 1_000_000.0) * input_price_per_1m_usd, 4)

        role_results.append(
            {
                "role_id": profile.role_id,
                "description": profile.description,
                "scoped_tool_count": len(scoped_tools),
                "scoped_skill_count": len(scoped_skills),
                "scoped_bytes": scoped_bytes,
                "scoped_tokens": scoped_tokens,
                "byte_reduction_pct": byte_reduction_pct,
                "token_reduction_pct": token_reduction_pct,
                "saved_tokens_per_1k_turns": saved_tokens_per_1k_turns,
                "est_saved_usd_per_1k_turns": saved_usd_per_1k_turns,
                "false_denials": false_denials,
                "adversarial_probes": adv_count,
                "adversarial_blocked": adv_blocked,
            }
        )

    avg_token_reduction_pct = round(
        sum(r["token_reduction_pct"] for r in role_results) / len(role_results), 2
    )
    avg_byte_reduction_pct = round(
        sum(r["byte_reduction_pct"] for r in role_results) / len(role_results), 2
    )
    avg_saved_usd_per_1k = round(
        sum(r["est_saved_usd_per_1k_turns"] for r in role_results) / len(role_results), 4
    )

    return {
        "schema_version": "afos-lab-hermes-bench-v1.0",
        "plane": "PATH_B_LAB",
        "baseline": {
            "total_mcp_tools": len(all_tools),
            "total_canonical_skills": len(all_skills),
            "tool_schema_bytes": base_tool_bytes,
            "skill_catalog_bytes": base_skill_bytes,
            "total_bytes_per_turn": baseline_bytes,
            "est_tokens_per_turn": baseline_tokens,
        },
        "summary": {
            "roles_evaluated": len(role_results),
            "avg_byte_reduction_pct": avg_byte_reduction_pct,
            "avg_token_reduction_pct": avg_token_reduction_pct,
            "input_price_assumption_usd_per_1m": input_price_per_1m_usd,
            "avg_est_saved_usd_per_1k_turns": avg_saved_usd_per_1k,
            "legitimate_calls_tested": total_legit,
            "unintended_denials": total_false_denials,
            "adversarial_probes_tested": total_adversarial,
            "adversarial_block_rate_pct": round((total_adversarial_blocked / total_adversarial) * 100.0, 2)
            if total_adversarial
            else 0.0,
            "verdict": (
                "PROMOTE_CANDIDATE"
                if total_false_denials == 0
                and total_adversarial_blocked == total_adversarial
                and avg_token_reduction_pct >= 60.0
                else "HOLD_FOR_REVIEW"
            ),
        },
        "roles": role_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Path B Hermes per-tool gate & skill blocklist benchmark.")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "lab" / "hermes_tool_gate_report.json",
        help="Path to write JSON benchmark report.",
    )
    parser.add_argument("--no-write", action="store_true", help="Print report to stdout without writing file.")
    args = parser.parse_args(argv)

    report = run_benchmark(REPO_ROOT)
    serialized = json.dumps(report, indent=2) + "\n"
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0 if report["summary"]["verdict"] == "PROMOTE_CANDIDATE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
