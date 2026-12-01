"""MiroFish swarm honours the out-of-band kill latch at round boundaries (no change without a latch)."""
import asyncio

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
