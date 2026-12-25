"""MiroFish board is run-scoped: earlier runs stay on the board but never vote, seeds carry no hard-coded
direction, and the same seeds plus ``rng_seed`` replay a run exactly."""
import asyncio
import sys

from core.engine.swarm import board_seed
from core.engine.swarm.mirofish_engine import MiroFishSwarmEngine
from core.engine.swarm.personas import InstitutionalTraderPersona

RUN_A = board_seed.RunScope(run_id="run_A")


def _engine():  # 2 retail + 1 institutional + 1 regulator; no dynamic core agents
    return MiroFishSwarmEngine(agent_count=4, max_cycles=3, consensus_threshold=1.1)


async def _preload_run_a(engine, n=40):
    for i in range(n):
        data = board_seed.envelope(board_seed.ACTION, RUN_A, cycle=0, agent_id=f"A{i}", sentiment="Bearish")
        await engine.board.deposit(board_seed.AGENT_ACTIONS, data, 10.0, f"A{i}")


async def _run(engine, seeds, rng_seed=None, cycles=3):
    await engine.initialize_environment(seeds, rng_seed=rng_seed)
    log = await engine.run_simulation_cycles(cycles)
    return log, await engine.synthesize_report()


def test_earlier_run_actions_never_vote_in_a_new_run():
    async def scenario():
        engine = _engine()
        await _preload_run_a(engine)
        await engine.initialize_environment({"target": "AAPL"})
        assert await engine._check_consensus_reached(0) is False
        assert "No emergent dynamics" in await engine.synthesize_report()
        persona = InstitutionalTraderPersona("i_probe", engine.board, engine.scope)
        assert (await persona.act(0)).action_type == "HOLD"  # would fade run_A's 100% Bearish without scoping
        log = await engine.run_simulation_cycles(2)
        assert log and {entry["run_id"] for entry in log} == {engine.scope.run_id}
        assert all(entry["kind"] == "action" for entry in log)
        assert len(await engine.board.sniff(board_seed.AGENT_ACTIONS)) > len(log)  # run_A kept, not deleted

    asyncio.run(scenario())


def test_untagged_legacy_messages_still_count_before_any_run():
    async def scenario():
        engine = _engine()
        await engine.board.deposit(board_seed.AGENT_ACTIONS, {"sentiment": "Bearish"}, 10.0, "1")
        assert "liquidity contraction" in await engine.synthesize_report()
        await engine.initialize_environment({"target": "AAPL"})
        assert "No emergent dynamics" in await engine.synthesize_report()

    asyncio.run(scenario())


def test_environment_seed_has_no_direction_without_context_signal():
    seed = board_seed.environment_seed("AAPL", {})
    assert seed["derived_sentiment"] is None and seed["epistemic_tag"] is None
    assert "Bearish" not in repr(seed)
    tagged = board_seed.environment_seed("AAPL", {"sentiment": "Bullish", "sentiment_source_ref": "sha256:ab"})
    assert tagged["derived_sentiment"] == "Bullish" and tagged["epistemic_tag"] == "[VERIFIED]"
    assert board_seed.environment_seed("AAPL", {"sentiment": "Moon"})["derived_sentiment"] is None


def test_swarm_flow_seeds_from_context_not_hard_coded_bearish(monkeypatch, tmp_path):
    # Other unit tests replace this module with a MagicMock in sys.modules at import time; load the real one here.
    monkeypatch.delitem(sys.modules, "core.engine.meta_orchestrator", raising=False)
    from core.engine.meta_orchestrator import MetaOrchestrator

    monkeypatch.setenv("ADAM_HALT_FILE", str(tmp_path / "absent"))
    orchestrator = MetaOrchestrator()
    engine, seen = orchestrator.mirofish_engine, {}

    async def init(seed_parameters, **_):
        seen.update(seed_parameters)
        raise RuntimeError("stop after seeding")

    async def crisis(*_):
        return {"status": "fallback"}

    engine.initialize_environment, orchestrator._run_crisis_flow = init, crisis
    asyncio.run(orchestrator._run_swarm_flow("swarm AAPL", {}))
    assert seen["target"] == "AAPL" and seen["derived_sentiment"] is None
    assert "sentiment" not in seen and "Bearish" not in repr(seen)


def test_same_seeds_and_rng_seed_replay_identically_after_other_runs():
    def fingerprint(log):
        return [(e["cycle"], e["agent_id"], e["action_type"], e["sentiment"], e["confidence"]) for e in log]

    async def scenario():
        engine, seeds = _engine(), {"target": "AAPL", "derived_sentiment": None}
        log_b, report_b = await _run(engine, seeds, rng_seed=1234)
        snapshot_b = engine.seed_snapshot
        await _run(engine, {"target": "MSFT"}, rng_seed=99)  # run_C appends to the same board
        log_replay, report_replay = await _run(engine, seeds, rng_seed=1234)
        assert engine.seed_snapshot["seed_digest"] == snapshot_b["seed_digest"]
        assert engine.seed_snapshot["rng_seed"] == 1234 and engine.seed_snapshot["run_id"] != snapshot_b["run_id"]
        assert fingerprint(log_replay) == fingerprint(log_b) and report_replay == report_b

    asyncio.run(scenario())


def test_seed_watermark_hides_seeds_posted_after_run_start():
    async def scenario():
        engine = _engine()
        await engine.initialize_environment({"target": "AAPL"})
        late = board_seed.envelope(board_seed.SEED, engine.scope, event="LATE", key="k", value="v")
        await engine.board.deposit(board_seed.GLOBAL_EVENTS, late, 10.0, "intruder")
        seeds, _ = await engine.active_agents[0].read_board()
        assert [s.data["key"] for s in seeds] == ["target"]

    asyncio.run(scenario())
