"""h_ver: estimate/holiday clearing metrics must be tagged ``[MODEL EST.]`` or the output is aborted."""

from __future__ import annotations

import pytest

from core.engine.harness import h_ver, load_harness_policy
from core.schemas.agent_schema import AgentOutput
from src.pdil.models import build_provenance_header

POLICY = load_harness_policy()


def _output(metadata: dict, version: str = "1.0.0") -> AgentOutput:
    header = build_provenance_header({"a": 1}, jsonLogic_version=version, confidence_score=0.9,
                                     derivation_path="test", source_data_object="src")
    return AgentOutput(answer="ok", confidence=0.95, metadata=metadata, provenance_trace=[header])


@pytest.mark.parametrize("key", ["us10y_est", "estSofr", "holiday_spx", "spxHolidayClose", "SPX_EST", "hyEstimated"])
def test_untagged_estimate_hard_aborts(key: str):
    out = h_ver.pre_stop(_output({"clearing_metrics": {key: 1.0}}), POLICY)
    assert out.metadata["confidence_tier"] == "hard_abort"
    assert out.metadata["harness_violations"] == [f"untagged_model_estimate:{key}"]


@pytest.mark.parametrize("tag", ["[MODEL EST.]", "SOFR [MODEL EST.] holiday carry", ["[FACT]", "[MODEL EST.]"]])
def test_tagged_estimate_passes(tag):
    out = h_ver.pre_stop(_output({"clearing_metrics": {"us10y_est": 5.0}, "epistemic_tags": {"us10y_est": tag}}), POLICY)
    assert out.metadata["confidence_tier"] == "autonomous"


@pytest.mark.parametrize("tags", [{"us10y_est": "[FACT]"}, {"other": "[MODEL EST.]"}, ["[MODEL EST.]"], None])
def test_wrong_or_malformed_tags_abort(tags):
    metadata = {"clearing_metrics": {"us10y_est": 5.0}, "epistemic_tags": tags}
    assert h_ver.pre_stop(_output(metadata), POLICY).metadata["confidence_tier"] == "hard_abort"


@pytest.mark.parametrize("key", ["spx_close", "west_texas_usd", "interest_rate", "latest_vix"])
def test_settled_metrics_need_no_tag(key: str):
    assert h_ver.validate_market_telemetry({"clearing_metrics": {key: 1.0}}) == []


def test_malformed_metrics_fail_closed():
    assert h_ver.validate_market_telemetry({"clearing_metrics": ["us10y_est"]}) == ["malformed_clearing_metrics"]


def test_missing_jsonlogic_version_still_aborts():
    output = _output({})
    output.provenance_trace[0] = output.provenance_trace[0].model_copy(update={"jsonLogic_version": ""})
    out = h_ver.pre_stop(output, POLICY)
    assert out.metadata["harness_violations"] == ["missing_jsonLogic_version"]
