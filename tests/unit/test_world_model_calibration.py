"""Unit tests for world-model ergonomic extras and end-to-end confidence calibration."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.engine.swarm.mirofish_engine import (
    AgentPersonaAdapter,
    MiroFishSwarmEngine,
    ScoredOutcome,
)
from core.engine.swarm.pheromone_board import PheromoneBoard
from core.engine.world_model import (
    CALIBRATED_LABEL,
    UNCALIBRATED_LABEL,
    AdamWorldModel,
    CalibratedConfidenceScorer,
    CalibrationModel,
    Fidelity,
    L3FullAdapter,
    SimulationBudget,
)
from scripts.score_world_model import (
    fit_and_save_calibration,
    load_resolved_catalysts,
    main as score_main,
    reconcile_predictions,
)


class _StubAdapter:
    def __init__(self, fidelity: Fidelity, prediction: Any, confidence: float = 0.88):
        self.fidelity = fidelity
        self._prediction = prediction
        self._confidence = confidence

    async def run(self, state: Dict[str, Any], depth: int, budget: SimulationBudget) -> Tuple[Any, float, Dict[str, Any]]:
        return self._prediction, self._confidence, {"adapter": f"stub_{self.fidelity.value}", "calibrated": False}


def _make_overconfident_records(n: int = 24, fidelity: str = "L2_SWARM") -> list[Dict[str, Any]]:
    """Synthetic labeled records where raw confidence 0.90 only wins 50% of the time."""
    records = []
    for idx in range(n):
        records.append(
            {
                "fidelity": fidelity,
                "confidence": 0.90,
                "outcome": 1 if idx % 2 == 0 else 0,
            }
        )
    return records


def test_simulation_budget_and_downstream_payload_extras(tmp_path: Path):
    budget = SimulationBudget(agent_count=6, max_cycles=4, max_latency_ms=2500, max_tokens=1024)
    assert budget.cycles == 4
    assert budget.max_latency_ms == 2500
    assert budget.max_tokens == 1024


@pytest.mark.asyncio
async def test_l3_dynamic_agent_hook_and_validation_failure_degrades_to_l2(tmp_path: Path):
    hook_calls: list[Tuple[str, int]] = []

    def _dynamic_hook(state: Dict[str, Any], depth: int) -> list[str]:
        hook_calls.append((str(state.get("target")), depth))
        return ["DynamicCreditScout"]

    async def _failing_validator(synthesis: str, prompt: str) -> Dict[str, Any]:
        return {"passed": False, "reason": "covenant breach invariant violated"}

    l3 = L3FullAdapter(
        swarm_engine=MiroFishSwarmEngine(agent_count=3, max_cycles=1),
        validator=_failing_validator,
        dynamic_agent_hook=_dynamic_hook,
    )
    l2_fallback = _StubAdapter(Fidelity.L2_SWARM, {"status": "L2 fallback"}, confidence=0.64)

    wm = AdamWorldModel(
        adapters={
            Fidelity.L3_FULL: l3,
            Fidelity.L2_SWARM: l2_fallback,
        },
        predictions_log=tmp_path / "preds.jsonl",
    )

    res = await wm.simulate(
        state={"target": "ACME"},
        depth=2,
        fidelity=Fidelity.L3_FULL,
        budget=SimulationBudget(agent_count=3, max_cycles=1, mock_mode=False),
    )

    assert hook_calls == [("ACME", 2)]
    assert res.fidelity is Fidelity.L2_SWARM
    assert res.degraded is True
    assert res.degraded_from is Fidelity.L3_FULL

    payload = res.to_downstream_payload()
    assert payload["fidelity"] == "L2_SWARM"
    assert payload["degraded_from"] == "L3_FULL"
    assert payload["confidence_label"] == UNCALIBRATED_LABEL
    assert payload["prediction"] == {"status": "L2 fallback"}


def test_calibration_model_min_samples_guard_and_improvement(tmp_path: Path):
    tiny = CalibrationModel.fit(_make_overconfident_records(n=4), min_samples_for_calibration=10)
    assert tiny.is_fitted is False
    val, is_cal = tiny.calibrate(0.9, fidelity="L2_SWARM")
    assert val == pytest.approx(0.9)
    assert is_cal is False

    fitted = CalibrationModel.fit(_make_overconfident_records(n=24), num_bins=5, min_samples_for_calibration=10)
    assert fitted.is_fitted is True
    assert fitted.brier_before is not None and fitted.brier_after is not None
    assert fitted.brier_after < fitted.brier_before
    assert fitted.ece_before is not None and fitted.ece_after is not None
    assert fitted.ece_after < fitted.ece_before

    artifact = tmp_path / "cal.json"
    fitted.save(artifact)
    reloaded = CalibrationModel.load(artifact)
    assert reloaded.is_fitted is True
    cal_prob, cal_flag = reloaded.calibrate(0.90, fidelity="L2_SWARM")
    assert cal_flag is True
    assert 0.45 <= cal_prob <= 0.65


@pytest.mark.asyncio
async def test_calibrated_scorer_wired_into_mirofish_and_world_model(tmp_path: Path):
    model = CalibrationModel.fit(_make_overconfident_records(n=20, fidelity="L2_SWARM"), min_samples_for_calibration=10)
    scorer = CalibratedConfidenceScorer(model=model, default_fidelity="L2_SWARM")
    assert scorer.is_calibrated is True

    # 1. MiroFish AgentPersonaAdapter + PheromoneBoard deposit
    board = PheromoneBoard()
    fake_agent = MagicMock()
    fake_agent.name = "CreditAgent"
    fake_agent.execute = AsyncMock(return_value={"sentiment": "Bearish", "confidence": 0.90})

    adapter = AgentPersonaAdapter(agent=fake_agent, board=board, scorer=scorer)
    action = await adapter.act(cycle=1)
    assert action is not None
    assert action.confidence < 0.75
    signals = await board.sniff("simulation.actions.agent")
    assert signals
    assert signals[-1].data["calibrated"] is True
    assert signals[-1].data["confidence_label"] == CALIBRATED_LABEL

    # ScoredOutcome.confidence_label property
    uncal = ScoredOutcome(sentiment="Neutral", confidence=0.5, calibrated=False)
    assert uncal.confidence_label == UNCALIBRATED_LABEL

    # 2. AdamWorldModel calibrates raw adapter confidence and preserves raw_confidence
    wm = AdamWorldModel(
        adapters={Fidelity.L2_SWARM: _StubAdapter(Fidelity.L2_SWARM, {"status": "ok"}, confidence=0.90)},
        predictions_log=tmp_path / "cal_preds.jsonl",
        calibrator=scorer,
    )
    res = await wm.simulate({"target": "SPY"}, depth=1, fidelity=Fidelity.L2_SWARM)
    assert res.calibrated is True
    assert res.confidence_label == CALIBRATED_LABEL
    assert res.metadata["raw_confidence"] == pytest.approx(0.90)
    assert res.confidence < 0.75


@pytest.mark.asyncio
async def test_meta_orchestrator_wires_shared_confidence_scorer(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delitem(sys.modules, "core.engine.meta_orchestrator", raising=False)
    mo = importlib.import_module("core.engine.meta_orchestrator")
    with patch.object(mo, "LLMPlugin"):
        orch = mo.MetaOrchestrator(legacy_orchestrator=MagicMock())

    assert isinstance(orch.confidence_scorer, CalibratedConfidenceScorer)
    assert orch.world_model.calibrator is orch.confidence_scorer
    # Persona scorer stays passthrough so whole-forecast calibration is not double-applied
    assert orch.mirofish_engine.confidence_scorer is not orch.confidence_scorer


@pytest.mark.asyncio
async def test_score_world_model_direct_state_hash_and_fit_calibration_end_to_end(tmp_path: Path):
    preds_path = tmp_path / "predictions.jsonl"
    ledger_path = tmp_path / "ledger.json"
    cal_path = tmp_path / "calibration.json"
    report_path = tmp_path / "report.json"

    pred_rows = []
    ledger_entries = []
    for idx in range(12):
        h = f"hash_{idx:02d}"
        pred_rows.append(
            {
                "ts_recv": "2026-12-26T00:00:00Z",
                "state_hash": h,
                "fidelity": "L0_DETERMINISTIC",
                "depth": 1,
                "prediction": {"direction": "Bearish"},
                "confidence": 0.90,
            }
        )
        ledger_entries.append({"state_hash": h, "resolved_outcome": idx % 2 == 0})

    preds_path.write_text("\n".join(json.dumps(r) for r in pred_rows) + "\n", encoding="utf-8")
    ledger_path.write_text(json.dumps({"entries": ledger_entries}), encoding="utf-8")

    # Verify direct helper + CLI
    catalysts = load_resolved_catalysts(ledger_path)
    labeled = reconcile_predictions(pred_rows, catalysts, [])
    assert len(labeled) == 12
    fit_and_save_calibration(labeled, cal_path, num_bins=5, min_samples=10)
    assert cal_path.is_file()

    rc = score_main(
        [
            "--predictions",
            str(preds_path),
            "--ledger",
            str(ledger_path),
            "--snapshots-dir",
            str(tmp_path / "no_snaps"),
            "--bins",
            "5",
            "--min-samples",
            "10",
            "--fit-calibration",
            str(cal_path),
            "--output",
            str(report_path),
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["matched_predictions"] == 12
    assert report["calibration_artifact"]["is_fitted"] is True
    assert report["calibration_artifact"]["brier_after"] < report["calibration_artifact"]["brier_before"]

    # Feed fitted artifact directly into AdamWorldModel
    wm = AdamWorldModel(
        adapters={Fidelity.L0_DETERMINISTIC: _StubAdapter(Fidelity.L0_DETERMINISTIC, {"status": "ok"}, confidence=0.90)},
        predictions_log=tmp_path / "after_preds.jsonl",
        calibrator=cal_path,
    )
    res = await wm.simulate({"target": "HYG"}, depth=1, fidelity=Fidelity.L0_DETERMINISTIC)
    assert res.calibrated is True
    assert res.confidence_label == CALIBRATED_LABEL
    assert res.confidence < 0.75
