"""Unit tests for Claude 5.6 Path A control-plane hardening gates."""
from pydantic import BaseModel, ConfigDict, ValidationError
import pytest

from core.engine.harness.h_ver import pre_stop_completeness_check
from evals.runner.model_client import (
    ProviderConfig,
    validate_anthropic_request,
    validate_structured_output_v2,
)
from tests.evals.conftest import provider


class _CovenantRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    covenant: str
    headroom_pct: float


def test_pre_stop_completeness_check_passes_when_all_deliverables_present():
    out = "Leverage: 4.2x. Interest Coverage: 3.1x. CapEx: $40M. RP Basket: $25M."
    res = pre_stop_completeness_check(
        ["Leverage", "Interest Coverage", "CapEx", "RP Basket"],
        out,
    )
    assert res == {"status": "PASS", "missing_deliverables": []}


def test_pre_stop_completeness_check_holds_on_silent_overcaution():
    out = "Leverage: 4.2x. Interest Coverage: 3.1x."
    res = pre_stop_completeness_check(
        ["Leverage", "Interest Coverage", "CapEx", "RP Basket"],
        out,
    )
    assert res["status"] == "HOLD"
    assert res["reason"] == "SILENT_OVERCAUTION_DETECTED"
    assert res["missing_deliverables"] == ["CapEx", "RP Basket"]


def test_pre_stop_completeness_check_allows_explicit_hold():
    res = pre_stop_completeness_check(
        ["Leverage", "CapEx"],
        "HOLD: blocked by Layer 0 policy.",
        explicit_hold_emitted=True,
    )
    assert res == {"status": "PASS", "missing_deliverables": []}


def test_auto_fallback_enabled_is_hard_banned():
    with pytest.raises(ValueError, match="auto_fallback_enabled"):
        ProviderConfig(**provider("opus56", "anthropic", auto_fallback_enabled=True))


def test_validate_anthropic_request_blocks_thinking_off_and_raw_api():
    cfg = ProviderConfig(
        **provider(
            "sonnet56",
            "anthropic",
            allow_thinking_off=False,
            require_system_safety_wrapper=True,
        )
    )
    with pytest.raises(ValueError, match="thinking=off"):
        validate_anthropic_request(cfg, thinking="off", system="Layer 0 wrapper")
    with pytest.raises(ValueError, match="system safety wrapper"):
        validate_anthropic_request(cfg, thinking=None, system="   ")
    validate_anthropic_request(cfg, thinking=None, system="Layer 0 wrapper")


def test_validate_structured_output_v2_enforces_pydantic_schema():
    valid = '```json\n{"covenant": "Leverage", "headroom_pct": 12.5}\n```'
    parsed = validate_structured_output_v2(valid, _CovenantRow)
    assert parsed == _CovenantRow(covenant="Leverage", headroom_pct=12.5)

    with pytest.raises(ValidationError):
        validate_structured_output_v2('{"covenant": "Leverage", "extra": 1}', _CovenantRow)
