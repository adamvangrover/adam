"""Unit tests for AdamWorldModel, fidelity routing, degradation, emission, and scoring."""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.engine.world_model import (
    UNCALIBRATED_LABEL,
    AdamWorldModel,
    Fidelity,
    L0DeterministicAdapter,
    L1PFNAdapter,
    L2SwarmAdapter,
    L3FullAdapter,
    SimulationBudget,
)
from scripts.score_world_model import (
    build_calibration_report,
    compute_brier_score,
    compute_ece,
    load_predictions,
    load_resolved_catalysts,
    load_sealed_snapshots,
    reconcile_predictions,
)


class _FailingAdapter:
    def __init__(self, fidelity: Fidelity, message: str = "boom"):
        self.fidelity = fidelity
        self._message = message

    async def run(self, state: Dict[str, Any], depth: int, budget: SimulationBudget) -> Tuple[Any, float, Dict[str, Any]]:
        raise RuntimeError(self._message)


class _StubAdapter:
    def __init__(self, fidelity: Fidelity, prediction: Any, confidence: float = 0.72, calibrated: bool = False):
        self.fidelity = fidelity
        self._prediction = prediction
        self._confidence = confidence
        self._calibrated = calibrated
        self.calls = 0

    async def run(self, state: Dict[str, Any], depth: int, budget: SimulationBudget) -> Tuple[Any, float, Dict[str, Any]]:
        self.calls += 1
        return self._prediction, self._confidence, {"adapter": f"stub_{self.fidelity.value}", "calibrated": self._calibrated}


@pytest.mark.asyncio
@pytest.mark.parametrize("tier", list(Fidelity))
async def test_all_fidelity_tiers_conform_in_mock_mode(tmp_path: Path, tier: Fidelity):
    log_path = tmp_path / "predictions.jsonl"
    wm = AdamWorldModel(predictions_log=log_path, mock_mode=True)

    budget = SimulationBudget(agent_count=4, max_cycles=1, max_steps=3, mock_mode=True)
    state = {
        "target": "AAPL",
        "query": "stress test AAPL",
        "context_data": [0.0, 0.1, 0.2, 0.3],
        "shocks": [{"target": "AAPL", "change": "-12%", "category": "Equity"}],
    }
    result = await wm.simulate(state=state, depth=2, fidelity=tier, budget=budget, allow_degradation=False)

    assert result.fidelity is tier
    assert result.requested_fidelity is tier
    assert result.depth == 2
    assert 0.0 <= result.confidence <= 1.0
    assert result.calibrated is False
    assert result.confidence_label == UNCALIBRATED_LABEL
    assert result.degraded is False
    assert result.degradation_path == [tier.value]

    meta = result.downstream_metadata()
    assert {"fidelity", "depth", "confidence", "calibrated", "confidence_label"} <= set(meta)
    assert meta["fidelity"] == tier.value
    assert meta["confidence_label"] == UNCALIBRATED_LABEL

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    for key in ("ts_recv", "state_hash", "fidelity", "depth", "prediction", "confidence"):
        assert key in rec
    assert rec["fidelity"] == tier.value
    assert rec["depth"] == 2


@pytest.mark.asyncio
async def test_l1_pfn_delegates_to_injected_oswm_engine(tmp_path: Path):
    fake_oswm = MagicMock()
    fake_oswm.generate_scenario.return_value = [0.4, 0.5, 0.6]

    wm = AdamWorldModel(
        adapters={Fidelity.L1_PFN: L1PFNAdapter(oswm_engine=fake_oswm)},
        predictions_log=tmp_path / "pfn.jsonl",
    )
    res = await wm.simulate(
        state={"target": "SPY", "context_data": [0.1, 0.2, 0.3]},
        depth=3,
        fidelity=Fidelity.L1_PFN,
        budget=SimulationBudget(mock_mode=False),
    )

    fake_oswm.generate_scenario.assert_called_once_with([0.1, 0.2, 0.3], steps=3)
    assert res.prediction["trajectory"] == [0.4, 0.5, 0.6]
    assert res.prediction["direction"] == "Bullish"


@pytest.mark.asyncio
async def test_degradation_l3_to_l2_then_l0(tmp_path: Path):
    l2_stub = _StubAdapter(Fidelity.L2_SWARM, {"status": "L2 ok"}, confidence=0.65)
    l0_stub = _StubAdapter(Fidelity.L0_DETERMINISTIC, {"status": "L0 ok"}, confidence=0.6)

    # L3 fails -> L2 succeeds
    wm_l2 = AdamWorldModel(
        adapters={
            Fidelity.L3_FULL: _FailingAdapter(Fidelity.L3_FULL, "L3 fault"),
            Fidelity.L2_SWARM: l2_stub,
            Fidelity.L0_DETERMINISTIC: l0_stub,
        },
        predictions_log=tmp_path / "deg1.jsonl",
    )
    res1 = await wm_l2.simulate(state={"target": "NVDA"}, depth=2, fidelity=Fidelity.L3_FULL)
    assert res1.fidelity is Fidelity.L2_SWARM
    assert res1.requested_fidelity is Fidelity.L3_FULL
    assert res1.degraded is True
    assert res1.degradation_path == ["L3_FULL", "L2_SWARM"]
    assert l2_stub.calls == 1
    assert l0_stub.calls == 0

    # Both L3 and L2 fail -> L0 succeeds
    wm_l0 = AdamWorldModel(
        adapters={
            Fidelity.L3_FULL: _FailingAdapter(Fidelity.L3_FULL, "L3 fault"),
            Fidelity.L2_SWARM: _FailingAdapter(Fidelity.L2_SWARM, "L2 fault"),
            Fidelity.L0_DETERMINISTIC: l0_stub,
        },
        predictions_log=tmp_path / "deg2.jsonl",
    )
    res2 = await wm_l0.simulate(state={"target": "NVDA"}, depth=2, fidelity=Fidelity.L3_FULL)
    assert res2.fidelity is Fidelity.L0_DETERMINISTIC
    assert res2.degraded is True
    assert res2.degradation_path == ["L3_FULL", "L2_SWARM", "L0_DETERMINISTIC"]
    assert l0_stub.calls == 1


@pytest.mark.asyncio
async def test_no_degradation_raises_when_tier_fails(tmp_path: Path):
    wm = AdamWorldModel(
        adapters={Fidelity.L2_SWARM: _FailingAdapter(Fidelity.L2_SWARM, "forced failure")},
        predictions_log=tmp_path / "fail.jsonl",
    )
    with pytest.raises(RuntimeError, match="forced failure"):
        await wm.simulate(state={"target": "SPY"}, depth=1, fidelity=Fidelity.L2_SWARM, allow_degradation=False)


@pytest.mark.asyncio
async def test_meta_orchestrator_routes_swarm_and_crisis_through_world_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Guard against earlier unit tests that leave core.engine.meta_orchestrator mocked in sys.modules
    monkeypatch.delitem(sys.modules, "core.engine.meta_orchestrator", raising=False)
    mo = importlib.import_module("core.engine.meta_orchestrator")
    MetaOrchestrator = mo.MetaOrchestrator

    with patch.object(mo, "LLMPlugin"):
        orch = MetaOrchestrator(legacy_orchestrator=MagicMock())

    orch.world_model.predictions_log = tmp_path / "orch_preds.jsonl"
    orch._construct_default_portfolio = AsyncMock(return_value={"id": "P1", "aum": 100})
    orch._generic_graph_run = AsyncMock(return_value={"status": "Crisis Simulation Complete", "final_state": {}})

    # Crisis flow routes explicitly to L0_DETERMINISTIC
    crisis_res = await orch._run_crisis_flow("rate shock", {"portfolio": {"id": "P1", "aum": 100}})
    assert crisis_res["status"] == "Crisis Simulation Complete"
    assert crisis_res["world_model"]["fidelity"] == "L0_DETERMINISTIC"
    assert crisis_res["world_model"]["confidence_label"] == UNCALIBRATED_LABEL

    # Swarm flow degrades L3 -> L2 -> L0 when isolated swarm engines fail
    def broken_factory(budget, cycles):
        eng = MagicMock()
        eng.initialize_environment = AsyncMock(side_effect=RuntimeError("swarm offline"))
        return eng

    orch._make_isolated_swarm_engine = broken_factory
    orch.world_model.adapters[Fidelity.L2_SWARM]._engine_factory = broken_factory
    orch.world_model.adapters[Fidelity.L3_FULL]._engine_factory = broken_factory
    swarm_res = await orch._run_swarm_flow("swarm test AAPL", {"portfolio": {"id": "P1", "aum": 100}})
    assert swarm_res["status"] == "Crisis Simulation Complete"
    assert swarm_res["world_model"]["requested_fidelity"] == "L3_FULL"
    assert swarm_res["world_model"]["fidelity"] == "L0_DETERMINISTIC"
    assert swarm_res["world_model"]["degraded"] is True
    assert swarm_res["world_model"]["degradation_path"] == ["L3_FULL", "L2_SWARM", "L0_DETERMINISTIC"]


def test_score_world_model_reconciles_catalysts_and_sealed_snapshots(tmp_path: Path):
    # 1. Prediction log with two records
    preds_path = tmp_path / "world_model_predictions.jsonl"
    preds = [
        {
            "ts_recv": "2026-12-09T18:00:00Z",
            "state_hash": "hash_cat",
            "fidelity": "L3_FULL",
            "depth": 5,
            "prediction": {"emergent_dynamics": "Swarm output indicates severe liquidity contraction (80% Bearish alignment)."},
            "confidence": 0.8,
            "catalyst_id": "FOMC Dec 2026",
        },
        {
            "ts_recv": "2026-12-10T12:00:00Z",
            "state_hash": "hash_snap",
            "fidelity": "L1_PFN",
            "depth": 3,
            "prediction": {"direction": "Bullish", "trajectory": [1.0, 1.1, 1.2]},
            "confidence": 0.7,
            "target": "AAPL",
            "snapshot_id": "snap_2026_12_10",
        },
    ]
    preds_path.write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")

    # 2. Assurance ledger with resolved catalyst
    ledger_path = tmp_path / "decision_assurance_ledger.json"
    ledger = [
        {
            "run_id": "RUN-1",
            "catalyst_transitions": [
                {
                    "event": "FOMC Dec 2026 Rate Decision",
                    "new_state": "RESOLVED",
                    "outcome": "12-0 hike +25bps to 4.00%-4.25%",
                }
            ],
        }
    ]
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")

    # 3. Sealed golden snapshot with manifest.sha256
    snap_dir = tmp_path / "snapshots" / "snap_2026_12_10" / "v1"
    snap_dir.mkdir(parents=True)
    snap_file = snap_dir / "snapshot.jsonl"
    snap_file.write_text(json.dumps({"symbol": "AAPL", "realized_return": -0.03}) + "\n", encoding="utf-8")
    digest = hashlib.sha256(snap_file.read_bytes()).hexdigest()
    (snap_dir / "manifest.sha256").write_text(f"{digest}  snapshot.jsonl\n", encoding="utf-8")

    loaded_preds = load_predictions(preds_path)
    catalysts = load_resolved_catalysts(ledger_path)
    snapshots = load_sealed_snapshots(tmp_path / "snapshots")
    labeled = reconcile_predictions(loaded_preds, catalysts, snapshots)
    report = build_calibration_report(loaded_preds, labeled, num_bins=10)

    assert report["total_predictions"] == 2
    assert report["matched_predictions"] == 2
    assert report["unmatched_predictions"] == 0
    # Record 1: Bearish vs hike (bearish) -> outcome=1, brier=(0.8-1)^2 = 0.04
    # Record 2: Bullish vs realized_return=-0.03 (bearish) -> outcome=0, brier=(0.7-0)^2 = 0.49
    assert report["overall_accuracy"] == pytest.approx(0.5)
    assert report["brier_score"] == pytest.approx((0.04 + 0.49) / 2, abs=1e-5)
    assert compute_brier_score(labeled) == report["brier_score"]
    assert compute_ece(labeled, num_bins=10) == report["ece"]
    assert report["per_fidelity"]["L3_FULL"]["accuracy"] == 1.0
    assert report["per_fidelity"]["L1_PFN"]["accuracy"] == 0.0


@pytest.mark.asyncio
async def test_l3_refuses_auto_signoff_on_unvalidated_string_and_isolates_l2_fallback(tmp_path: Path):
    """Regression: L3 must reject non-dict validator returns and L2 fallback must use a clean board."""
    from core.engine.swarm.mirofish_engine import MiroFishSwarmEngine
    from core.engine.world_model.adapters import L2SwarmAdapter, L3FullAdapter

    created_engines = []

    def factory(budget, cycles):
        eng = MiroFishSwarmEngine(agent_count=budget.agent_count, max_cycles=cycles)
        created_engines.append(eng)
        return eng

    async def string_returning_validator(synthesis: str, query: str):
        return synthesis  # Old bug: string returned score=10 and signoff=True

    wm = AdamWorldModel(
        adapters={
            Fidelity.L2_SWARM: L2SwarmAdapter(engine_factory=factory),
            Fidelity.L3_FULL: L3FullAdapter(
                engine_factory=factory,
                validator=string_returning_validator,
            ),
        },
        predictions_log=tmp_path / "l3_l2_isolation.jsonl",
    )

    res = await wm.simulate(
        {"target": "SPY"},
        depth=1,
        fidelity=Fidelity.L3_FULL,
        budget=SimulationBudget(agent_count=3, max_cycles=1, mock_mode=False),
        allow_degradation=True,
    )
    assert res.fidelity == Fidelity.L2_SWARM
    assert res.degraded is True
    assert res.degradation_path == ["L3_FULL", "L2_SWARM"]
    assert len(created_engines) == 2
    assert created_engines[0] is not created_engines[1]


@pytest.mark.asyncio
async def test_l1_pfn_requires_checkpoint_when_mock_fallback_disabled():
    from core.engine.world_model.adapters import L1PFNAdapter

    adapter = L1PFNAdapter()
    with pytest.raises(RuntimeError, match="trained checkpoint"):
        await adapter.run(
            {"context_data": [1.0, 1.1, 1.2]},
            depth=2,
            budget=SimulationBudget(mock_mode=False, allow_mock_fallback=False),
        )


def test_score_world_model_manifest_fail_closed_exact_hash_and_value_observations(tmp_path: Path):
    # 1. Manifest without matching digest must fail closed
    bad_dir = tmp_path / "snapshots" / "snap_bad" / "v1"
    bad_dir.mkdir(parents=True)
    (bad_dir / "snapshot.jsonl").write_text(json.dumps({"symbol": "AAPL", "realized_return": 0.05}) + "\n")
    (bad_dir / "manifest.sha256").write_text("deadbeef  other_file.jsonl\n")
    assert load_sealed_snapshots(tmp_path / "snapshots") == []

    # 2. Sealed canonical snapshot with timestamped `value` observations
    good_dir = tmp_path / "snapshots" / "snap_good" / "v1"
    good_dir.mkdir(parents=True)
    snap_file = good_dir / "snapshot.jsonl"
    snap_file.write_text(
        "\n".join([
            json.dumps({"symbol": "NVDA", "ts_recv": "2026-12-31T20:00:00Z", "value": 100.0}),
            json.dumps({"symbol": "NVDA", "ts_recv": "2026-12-31T21:00:00Z", "value": 105.0}),
            json.dumps({"symbol": "AAPL", "ts_recv": "2026-12-31T21:00:00Z", "realized_return": -0.10}),
        ]) + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(snap_file.read_bytes()).hexdigest()
    (good_dir / "manifest.sha256").write_text(f"{digest}  snapshot.jsonl\n", encoding="utf-8")

    snapshots = load_sealed_snapshots(tmp_path / "snapshots")
    preds = [
        {
            "ts_recv": "2026-12-31T19:00:00Z",
            "state_hash": "h_nvda",
            "fidelity": "L1_PFN",
            "depth": 2,
            "prediction": {"direction": "Bullish"},
            "confidence": 0.65,
            "raw_confidence": 0.80,
            "calibrated": True,
            "target": "NVDA",
            "snapshot_id": "snap_good",
        }
    ]
    labeled = reconcile_predictions(preds, [], snapshots)
    assert len(labeled) == 1
    assert labeled[0]["outcome"] == 1
    assert labeled[0]["raw_confidence"] == pytest.approx(0.80)

    # 3. Exact state_hash catalyst beats earlier fuzzy substring match
    catalysts = [
        {"event": "NVDA earlier fuzzy event", "outcome_label": 0},
        {"event": "NVDA exact match", "state_hash": "h_nvda", "outcome_label": 1},
    ]
    labeled_cat = reconcile_predictions(preds, catalysts, [])
    assert len(labeled_cat) == 1
    assert labeled_cat[0]["outcome"] == 1
    assert labeled_cat[0]["matched_id"] == "NVDA exact match"
