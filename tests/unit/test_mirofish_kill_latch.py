"""MiroFish swarm honours the out-of-band kill latch at round boundaries (no change without a latch)."""
import asyncio
import sys

from core.engine.swarm.mirofish_engine import MiroFishSwarmEngine


class _Persona:
    def __init__(self, latch=None):
        self.latch, self.cycles = latch, []

    async def act(self, cycle):
        self.cycles.append(cycle)
        if self.latch is not None:
            self.latch.write_text("operator halt")


def _run(engine, persona, cycles):
    engine.is_running, engine.active_agents = True, [persona]
    return asyncio.run(engine.run_simulation_cycles(cycles))


def test_latch_set_mid_swarm_stops_before_next_round(tmp_path, monkeypatch):
    latch = tmp_path / ".adam_halt"
    monkeypatch.setenv("ADAM_HALT_FILE", str(latch))
    engine, persona = MiroFishSwarmEngine(agent_count=1, max_cycles=5), _Persona(latch)
    assert isinstance(_run(engine, persona, 5), list)
    assert persona.cycles == [0]
    assert engine.halt_record["reason"] == "kill_latch" and engine.halt_record["halted_before_cycle"] == 2


def test_no_latch_runs_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("ADAM_HALT_FILE", str(tmp_path / "absent"))
    engine, persona = MiroFishSwarmEngine(agent_count=1, max_cycles=3), _Persona()
    _run(engine, persona, 3)
    assert persona.cycles == [0, 1, 2] and engine.halt_record is None


def test_halt_record_cleared_on_next_run_after_latch_removed(tmp_path, monkeypatch):
    latch = tmp_path / ".adam_halt"
    monkeypatch.setenv("ADAM_HALT_FILE", str(latch))
    engine = MiroFishSwarmEngine(agent_count=1, max_cycles=3)
    _run(engine, _Persona(latch), 3)
    assert engine.halt_record is not None
    latch.unlink()
    persona = _Persona()
    _run(engine, persona, 3)
    assert persona.cycles == [0, 1, 2] and engine.halt_record is None


def test_latch_set_during_final_round_still_halts(tmp_path, monkeypatch):
    latch = tmp_path / ".adam_halt"
    monkeypatch.setenv("ADAM_HALT_FILE", str(latch))
    engine, persona = MiroFishSwarmEngine(agent_count=1, max_cycles=1), _Persona(latch)
    _run(engine, persona, 1)
    assert persona.cycles == [0]
    assert engine.halt_record["reason"] == "kill_latch" and engine.halt_record["halted_at"] == "final_round_boundary"


def test_swarm_flow_returns_halt_instead_of_synthesis(tmp_path, monkeypatch):
    # Other unit tests replace this module with a MagicMock in sys.modules at import time; load the real one here.
    monkeypatch.delitem(sys.modules, "core.engine.meta_orchestrator", raising=False)
    from core.engine.meta_orchestrator import MetaOrchestrator

    monkeypatch.setenv("ADAM_HALT_FILE", str(tmp_path / ".adam_halt"))
    orchestrator = MetaOrchestrator()
    engine = orchestrator.mirofish_engine

    async def init(**_):
        engine.is_running, engine.active_agents = True, [_Persona(tmp_path / ".adam_halt")]

    async def no_synthesis():
        raise AssertionError("synthesis must not run after a kill-latch halt")

    engine.initialize_environment, engine.synthesize_report = init, no_synthesis
    orchestrator._make_isolated_swarm_engine = lambda budget, cycles: engine
    result = asyncio.run(orchestrator._run_swarm_flow("swarm AAPL", {}))
    assert result["status"] == "harness_halt" and result["reason"] == "kill_latch"
