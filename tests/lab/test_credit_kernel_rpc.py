"""PDIL parity, boundary equality, missing vars, and divide-by-zero tests for CreditKernelRPC."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from json_logic import jsonLogic

from lab.env_boot_credit_kernel import (
    CreditKernelRPCRequest,
    RPCContractError,
    boot_credit_kernel,
    compute_expected_digests,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def booted_ctx(tmp_path: Path):
    digests = compute_expected_digests(REPO_ROOT)
    return boot_credit_kernel(
        run_id="rpc-parity-001",
        repo_root=REPO_ROOT,
        git_commit_sha="abcdef1234567",
        jsonlogic_version="v30.1.2",
        expected_digests=digests,
        egress_mode="offline_replay",
        log_base_dir=tmp_path,
    )


def _req(ctx, method: str, params: dict, req_id: str = "req-1") -> CreditKernelRPCRequest:
    return CreditKernelRPCRequest(
        jsonrpc="2.0",
        request_id=req_id,
        boot_sha256=ctx.manifest.boot_sha256,
        method=method,
        jsonlogic_version=ctx.manifest.jsonlogic_version,
        params=params,
    )


def test_covenant_headroom_boundary_equality_not_breached(booted_ctx) -> None:
    resp = booted_ctx.rpc.dispatch(
        _req(booted_ctx, "covenant_headroom_calculator", {"actual_leverage": 5.0, "max_leverage": 5.0})
    )
    assert resp.result["headroom_turns"] == 0.0
    assert resp.result["headroom_pct"] == 0.0
    assert resp.result["breached"] is False

    breached = booted_ctx.rpc.dispatch(
        _req(booted_ctx, "covenant_headroom_calculator", {"actual_leverage": 5.0001, "max_leverage": 5.0})
    )
    assert breached.result["breached"] is True


def test_covenant_headroom_dscr_boundary_and_divide_by_zero(booted_ctx) -> None:
    ok = booted_ctx.rpc.dispatch(
        _req(
            booted_ctx,
            "covenant_headroom_calculator",
            {
                "actual_leverage": 3.5,
                "max_leverage": 5.0,
                "net_operating_income": 125.0,
                "debt_service": 100.0,
                "min_dscr": 1.25,
            },
        )
    )
    assert ok.result["dscr"] == 1.25
    assert ok.result["dscr_breached"] is False

    # Sub-minimum DSCR that rounds up to 1.25 at 4 decimals must still report a breach
    sub_min = booted_ctx.rpc.dispatch(
        _req(
            booted_ctx,
            "covenant_headroom_calculator",
            {
                "actual_leverage": 3.5,
                "max_leverage": 5.0,
                "net_operating_income": 124.996,
                "debt_service": 100.0,
                "min_dscr": 1.25,
            },
        )
    )
    assert sub_min.result["dscr"] == 1.25
    assert sub_min.result["dscr_breached"] is True

    # Exact decimal equality (0.375 / 0.3 == 1.25, though binary float is 1.2499999999999998) must not breach
    exact_dec = booted_ctx.rpc.dispatch(
        _req(
            booted_ctx,
            "covenant_headroom_calculator",
            {
                "actual_leverage": 3.5,
                "max_leverage": 5.0,
                "net_operating_income": 0.375,
                "debt_service": 0.3,
                "min_dscr": 1.25,
            },
        )
    )
    assert exact_dec.result["dscr"] == 1.25
    assert exact_dec.result["dscr_breached"] is False

    with pytest.raises(RPCContractError, match="divide-by-zero"):
        booted_ctx.rpc.dispatch(
            _req(
                booted_ctx,
                "covenant_headroom_calculator",
                {
                    "actual_leverage": 3.5,
                    "max_leverage": 5.0,
                    "net_operating_income": 125.0,
                    "debt_service": 0.0,
                },
            )
        )


def test_covenant_headroom_rejects_zero_max_leverage_and_missing_vars(booted_ctx) -> None:
    with pytest.raises(RPCContractError, match="max_leverage must be positive"):
        booted_ctx.rpc.dispatch(
            _req(booted_ctx, "covenant_headroom_calculator", {"actual_leverage": 2.0, "max_leverage": 0.0})
        )
    with pytest.raises(RPCContractError, match="Missing or non-numeric"):
        booted_ctx.rpc.dispatch(_req(booted_ctx, "covenant_headroom_calculator", {"actual_leverage": 2.0}))


def test_simulate_credit_risk_pdil_parity_and_stress(booted_ctx) -> None:
    resp = booted_ctx.rpc.dispatch(
        _req(
            booted_ctx,
            "simulate_credit_risk",
            {
                "pd": 0.04,
                "lgd": 0.45,
                "ead": 10_000_000.0,
                "stress_factor": 0.20,
                "asset_value_usd": 100_000_000.0,
                "total_debt_usd": 65_000_000.0,
                "policy_rule": "default_credit_risk",
            },
        )
    )
    assert resp.result["expected_loss"] == 180_000.0
    assert resp.result["stressed_ead"] == 8_000_000.0
    assert resp.result["stressed_expected_loss"] == 144_000.0
    assert resp.result["ltv"] == 0.65

    # Parity check against jsonLogic directly
    direct_passed = bool(jsonLogic({"<=": [{"var": "ltv"}, 0.65]}, {"ltv": 0.65}))
    assert resp.result["policy_passed"] is direct_passed is True


def test_simulate_credit_risk_rejects_nan_and_out_of_range(booted_ctx) -> None:
    with pytest.raises(RPCContractError, match="Non-finite"):
        booted_ctx.rpc.dispatch(
            _req(booted_ctx, "simulate_credit_risk", {"pd": math.nan, "lgd": 0.4, "ead": 100.0})
        )
    with pytest.raises(RPCContractError, match="Invalid simulate_credit_risk"):
        booted_ctx.rpc.dispatch(
            _req(booted_ctx, "simulate_credit_risk", {"pd": 1.5, "lgd": 0.4, "ead": 100.0})
        )


def test_arbitration_calculator_uses_rules_jsonlogic_and_composite(booted_ctx) -> None:
    arb = booted_ctx.rpc.dispatch(
        _req(
            booted_ctx,
            "arbitration_calculator",
            {"layer0_status": "PASS", "pd_divergence_bps": 150.0, "pdil_headroom_pct": 5.0},
        )
    )
    assert arb.result["decision"] == "COMMIT_AUTO"

    hard_abort = booted_ctx.rpc.dispatch(
        _req(
            booted_ctx,
            "arbitration_calculator",
            {"layer0_status": "FAIL", "sentinel_alert": True},
        )
    )
    assert hard_abort.result["decision"] == "HARD_ABORT"

    held = booted_ctx.rpc.dispatch(
        _req(
            booted_ctx,
            "arbitration_calculator",
            {"layer0_status": "HOLD", "pd_divergence_bps": 0.0, "pdil_headroom_pct": 20.0},
        )
    )
    assert held.result["decision"] == "ESCALATE_HITL"

    composite = booted_ctx.rpc.dispatch(
        _req(
            booted_ctx,
            "arbitration_calculator",
            {"layer0_verdict": "PASS", "grounding": 4.5, "reasoning": 4.0, "learning": 4.0},
        )
    )
    assert composite.result["final_score"] == round(0.45 * 4.5 + 0.35 * 4.0 + 0.20 * 4.0, 2)


def test_log_state_transition_read_only(booted_ctx) -> None:
    resp = booted_ctx.rpc.dispatch(
        _req(booted_ctx, "log_state_transition", {"from_state": "BOOTED", "to_state": "EVALUATED"})
    )
    assert resp.result["persisted_live"] is False
    with pytest.raises(RPCContractError, match="required"):
        booted_ctx.rpc.dispatch(_req(booted_ctx, "log_state_transition", {"from_state": "", "to_state": "X"}))
