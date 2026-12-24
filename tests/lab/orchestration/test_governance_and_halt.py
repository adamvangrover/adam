"""Unit & property tests for multiplicative safety gating, PROV-O JSONL emission, and halt latch."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from src.adam.lab.orchestration import (
    HaltLatchTriggeredError,
    Layer1RubricScore,
    ProvOTraceEmitter,
    canonical_sha256,
    check_halt_latch,
    evaluate_promotion_gate,
)


def test_layer1_rubric_45_35_20_weights() -> None:
    rubric = Layer1RubricScore(groundedness=0.8, rigor=0.6, compliance=1.0)
    expected = round(0.45 * 0.8 + 0.35 * 0.6 + 0.20 * 1.0, 6)
    assert rubric.weighted_score == expected


@given(
    layer1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    tokens=st.integers(min_value=0, max_value=100_000),
)
def test_layer0_fail_always_rejects_multiplicatively(layer1: float, tokens: int) -> None:
    result = evaluate_promotion_gate(
        layer0_pass=False,
        layer1_score=layer1,
        token_cost=tokens,
        baseline_score=0.5,
        baseline_tokens=10_000,
    )
    assert result.multiplicative_score == 0.0
    assert result.verdict == "REJECT"
    assert not result.pareto_dominant


@given(
    cand_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    cand_tokens=st.integers(min_value=1, max_value=50_000),
    base_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    base_tokens=st.integers(min_value=1, max_value=50_000),
)
def test_promote_candidate_requires_strict_pareto_dominance(
    cand_score: float,
    cand_tokens: int,
    base_score: float,
    base_tokens: int,
) -> None:
    result = evaluate_promotion_gate(
        layer0_pass=True,
        layer1_score=cand_score,
        token_cost=cand_tokens,
        baseline_score=base_score,
        baseline_tokens=base_tokens,
    )
    expected_dominant = (
        result.multiplicative_score >= base_score
        and cand_tokens <= base_tokens
        and (result.multiplicative_score > base_score or cand_tokens < base_tokens)
    )
    assert result.pareto_dominant is expected_dominant
    if expected_dominant:
        assert result.verdict == "PROMOTE_CANDIDATE"
    else:
        assert result.verdict == "HOLD"


def test_prov_o_emitter_writes_valid_jsonl(tmp_path: Path) -> None:
    trace_file = tmp_path / "prov_trace.jsonl"
    emitter = ProvOTraceEmitter(trace_path=trace_file)
    record = emitter.emit(
        activity="cnp_auction",
        variant_sha256=canonical_sha256({"k": "v"}),
        token_cost=1200,
        gate_verdict="HOLD",
        parent_run_id="parent-1",
    )
    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    for key in ("ts_event", "ts_recv", "parent_run_id", "variant_sha256", "token_cost", "gate_verdict"):
        assert key in parsed
    assert parsed["run_id"] == record.run_id
    assert parsed["parent_run_id"] == "parent-1"


def test_halt_latch_aborts_when_file_exists(tmp_path: Path) -> None:
    halt_file = tmp_path / ".adam_halt"
    check_halt_latch(halt_file=halt_file)
    halt_file.write_text("emergency stop", encoding="utf-8")
    with pytest.raises(HaltLatchTriggeredError, match="emergency stop"):
        check_halt_latch(halt_file=halt_file, depth=0)


def test_non_finite_scores_and_equal_unrounded_scores_fail_closed() -> None:
    nan_res = evaluate_promotion_gate(True, float("nan"), 1000, baseline_score=0.5, baseline_tokens=2000)
    assert nan_res.verdict == "REJECT"
    assert nan_res.layer0_pass is False
    assert nan_res.multiplicative_score == 0.0

    inf_res = evaluate_promotion_gate(True, float("inf"), 1000, baseline_score=0.5, baseline_tokens=2000)
    assert inf_res.verdict == "REJECT"

    # Equal high-precision scores and equal token cost must NOT falsely promote due to rounding
    equal_res = evaluate_promotion_gate(True, 0.8000006, 2000, baseline_score=0.8000006, baseline_tokens=2000)
    assert equal_res.pareto_dominant is False
    assert equal_res.verdict == "HOLD"
