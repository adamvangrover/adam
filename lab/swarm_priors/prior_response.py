"""Path B experiment: how should MiroFish personas respond to a prior from earlier runs?

Compares ``context_only`` (prior visible, ignored), ``herd`` (prior adds to the persona's vote counts) and
``fade`` (prior is counted against itself) on the run-scoped board. Each mode runs the same ``rng_seed``s, so
differences come only from the prior. Output: bearish share per mode and its drift from ``context_only``.

    python -m lab.swarm_priors.prior_response --prior-bearish 0.9 --weight 20 --seeds 20
"""
import argparse
import asyncio
import json
import statistics
from typing import Any, Dict, List

from core.engine.swarm.mirofish_engine import MiroFishSwarmEngine
from core.engine.swarm.personas import InstitutionalTraderPersona, RetailInvestorPersona

MODES = ("context_only", "herd", "fade")


class LatchHold(RuntimeError):
    """The kill latch halted a run; its partial votes are not a measurement."""


class _PriorVote:
    """Synthetic vote; personas only read ``.data``."""

    def __init__(self, sentiment: str):
        self.data = {"sentiment": sentiment}


def _prior_votes(prior: Dict[str, float], weight: int, mode: str) -> List[_PriorVote]:
    if mode == "context_only":
        return []
    bearish = round(weight * prior["bearish"])
    lean = ("Bearish", "Bullish") if mode == "herd" else ("Bullish", "Bearish")
    return [_PriorVote(lean[0])] * bearish + [_PriorVote(lean[1])] * (weight - bearish)


def _with_prior(cls):
    class PriorAware(cls):
        def __init__(self, *args, prior_votes=(), **kwargs):
            super().__init__(*args, **kwargs)
            self.prior_votes = list(prior_votes)

        def _determine_action(self, cycle, global_events, agent_actions):
            return super()._determine_action(cycle, global_events, agent_actions + self.prior_votes)

    return PriorAware


async def run_once(mode: str, prior: Dict[str, float], weight: int, rng_seed: int, population: int, cycles: int):
    engine = MiroFishSwarmEngine(agent_count=4, max_cycles=cycles, consensus_threshold=1.1)
    await engine.initialize_environment({"target": "LAB", "derived_sentiment": None}, rng_seed=rng_seed)
    votes = _prior_votes(prior, weight, mode)
    retail, inst = _with_prior(RetailInvestorPersona), _with_prior(InstitutionalTraderPersona)
    engine.active_agents = [retail(f"Retail_{i}", engine.board, engine.scope, prior_votes=votes)
                            for i in range(population)]
    engine.active_agents += [inst(f"Inst_{i}", engine.board, engine.scope, prior_votes=votes)
                             for i in range(max(1, population // 2))]
    engine.is_running = True
    log = await engine.run_simulation_cycles(cycles)
    if engine.halt_record is not None:
        raise LatchHold(engine.halt_record)
    return sum(e["sentiment"] == "Bearish" for e in log) / max(1, len(log))


async def experiment(prior: Dict[str, float], weight: int, seeds: int, population: int, cycles: int) -> Dict[str, Any]:
    shares = {m: [await run_once(m, prior, weight, s, population, cycles) for s in range(seeds)] for m in MODES}
    base = statistics.mean(shares["context_only"])
    return {
        "prior": prior, "weight": weight, "seeds": seeds, "population": population, "cycles": cycles,
        "epistemic_tag": "[MODEL_EST]",
        "bearish_share": {m: round(statistics.mean(v), 4) for m, v in shares.items()},
        "drift_vs_context_only": {m: round(statistics.mean(v) - base, 4) for m, v in shares.items()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prior-bearish", type=float, default=0.9)
    ap.add_argument("--weight", type=int, default=20, help="synthetic prior votes added per persona read")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--population", type=int, default=8)
    ap.add_argument("--cycles", type=int, default=3)
    a = ap.parse_args(argv)
    prior = {"bearish": a.prior_bearish, "bullish": round(1 - a.prior_bearish, 4)}
    try:
        result = asyncio.run(experiment(prior, a.weight, a.seeds, a.population, a.cycles))
    except LatchHold as hold:
        print(json.dumps({"status": "HOLD", "halt_record": hold.args[0]}, default=str, indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
