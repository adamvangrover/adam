"""Thin fidelity-tier adapters wrapping existing ADAM simulation engines."""
from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol, Tuple

from core.engine.simulation_engine import CrisisSimulationEngine
from core.engine.swarm.mirofish_engine import MiroFishSwarmEngine
from core.engine.world_model.types import Fidelity, SimulationBudget

logger = logging.getLogger(__name__)

NeuroSymbolicValidator = Callable[[str, str], Awaitable[Dict[str, Any]]]
DynamicAgentHook = Callable[[Dict[str, Any], int], Any]
SwarmEngineFactory = Callable[[SimulationBudget, int], MiroFishSwarmEngine]


class FidelityAdapter(Protocol):
    """Uniform async adapter interface implemented by each fidelity tier."""

    fidelity: Fidelity

    async def run(
        self,
        state: Dict[str, Any],
        depth: int,
        budget: SimulationBudget,
    ) -> Tuple[Any, float, Dict[str, Any]]: ...


class L0DeterministicAdapter:
    """L0_DETERMINISTIC: thin adapter over CrisisSimulationEngine (and optional crisis graph hook)."""

    fidelity: Fidelity = Fidelity.L0_DETERMINISTIC

    def __init__(
        self,
        crisis_engine: Optional[CrisisSimulationEngine] = None,
        crisis_graph_runner: Optional[Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]] = None,
    ):
        self._crisis_engine = crisis_engine
        self._crisis_graph_runner = crisis_graph_runner

    def _get_engine(self) -> CrisisSimulationEngine:
        if self._crisis_engine is None:
            self._crisis_engine = CrisisSimulationEngine()
        return self._crisis_engine

    async def run(
        self,
        state: Dict[str, Any],
        depth: int,
        budget: SimulationBudget,
    ) -> Tuple[Any, float, Dict[str, Any]]:
        graph_runner = state.get("_crisis_graph_runner") or self._crisis_graph_runner
        if graph_runner is not None:
            result = await graph_runner(state)
            confidence = float(result.get("confidence", 0.6)) if isinstance(result, dict) else 0.6
            return result, max(0.0, min(1.0, confidence)), {"adapter": "crisis_graph", "calibrated": False}

        engine = self._get_engine()
        scenario_id = state.get("scenario_id")
        scenario_filepath = state.get("scenario_filepath")

        if scenario_filepath:
            loaded = engine.load_scenario_from_markdown(str(scenario_filepath))
            scenario_id = loaded["id"]
        elif not scenario_id or not any(s.get("id") == scenario_id for s in engine.active_scenarios):
            scenario_id = str(scenario_id or f"L0-INLINE-{abs(hash(str(state.get('target', 'MARKET')))) % 100000}")
            shocks = state.get("shocks")
            if not shocks:
                target = str(state.get("target") or state.get("query") or "SPX").strip() or "SPX"
                magnitude = state.get("shock_pct", "-10%")
                shocks = [{"target": target.upper()[:12], "change": str(magnitude), "category": "Market"}]
            engine.active_scenarios.append(
                {
                    "id": scenario_id,
                    "title": str(state.get("title") or state.get("query") or "Deterministic Crisis Shock"),
                    "tags": list(state.get("tags") or ["L0_DETERMINISTIC"]),
                    "shocks": shocks,
                    "raw_content": "",
                }
            )

        sim_log = engine.run_simulation(scenario_id)
        prediction = {
            "status": "Crisis Simulation Complete",
            "scenario_id": scenario_id,
            "simulation_log": sim_log,
        }
        return prediction, 0.6, {"adapter": "CrisisSimulationEngine", "calibrated": False}


class L1PFNAdapter:
    """L1_PFN: thin adapter over core/research/oswm/inference.py OSWMInference."""

    fidelity: Fidelity = Fidelity.L1_PFN

    def __init__(
        self,
        oswm_engine: Optional[Any] = None,
        checkpoint_path: Optional[Path | str] = None,
    ):
        self._oswm_engine = oswm_engine
        self._checkpoint_path = Path(checkpoint_path) if checkpoint_path else None

    @staticmethod
    def _mock_rollout(context_data: List[float], steps: int) -> List[float]:
        """Deterministic fixture rollout when running without torch/live feeds in CI."""
        series = [float(x) for x in context_data] if context_data else [0.0, 0.1, 0.05, 0.15, 0.2]
        if len(series) >= 2:
            drift = (series[-1] - series[0]) / max(1, len(series) - 1)
        else:
            drift = 0.0
        last = series[-1]
        out: List[float] = []
        for idx in range(1, steps + 1):
            # Mildly damped linear extrapolation for deterministic bounded predictions
            last = last + drift * (0.95 ** idx)
            out.append(round(last, 6))
        return out

    async def run(
        self,
        state: Dict[str, Any],
        depth: int,
        budget: SimulationBudget,
    ) -> Tuple[Any, float, Dict[str, Any]]:
        steps = budget.max_steps or max(1, depth)
        raw_context = state.get("context_data") or state.get("prices")
        context_data: List[float] = [float(x) for x in raw_context] if raw_context else [0.0, 0.1, 0.05, 0.15, 0.2]

        engine = self._oswm_engine
        used_mock = False

        if engine is None and not budget.mock_mode:
            ckpt = state.get("oswm_checkpoint_path") or self._checkpoint_path
            ckpt_path = Path(ckpt) if ckpt else None
            if ckpt_path is None or not ckpt_path.is_file():
                if not budget.allow_mock_fallback:
                    raise RuntimeError(
                        "OSWMInference requires a trained checkpoint; none configured or found."
                    )
                logger.info(
                    "OSWMInference checkpoint not configured; using deterministic fixture rollout."
                )
                used_mock = True
            else:
                try:
                    from core.research.oswm.inference import OSWMInference

                    engine = OSWMInference(model_path=str(ckpt_path))
                    self._oswm_engine = engine
                except (ImportError, TypeError, OSError, RuntimeError) as exc:
                    if not budget.allow_mock_fallback:
                        raise RuntimeError(f"OSWMInference unavailable: {exc}") from exc
                    logger.info(
                        "OSWMInference unavailable (%s); using deterministic fixture rollout.", exc
                    )
                    used_mock = True

        if engine is not None and not budget.mock_mode:
            trajectory = engine.generate_scenario(context_data, steps=steps)
            adapter_name = "OSWMInference"
        else:
            trajectory = self._mock_rollout(context_data, steps=steps)
            adapter_name = "OSWMInference[fixture]"
            used_mock = True

        direction = "Bullish" if trajectory and trajectory[-1] >= context_data[-1] else "Bearish"
        prediction = {
            "status": "PFN Trajectory Complete",
            "steps": steps,
            "trajectory": trajectory,
            "direction": direction,
            "terminal_value": trajectory[-1] if trajectory else None,
            "mock_mode": used_mock,
        }
        return prediction, 0.55, {"adapter": adapter_name, "mock_mode": used_mock, "calibrated": False}


def _average_event_confidence(events: List[Dict[str, Any]], default: float = 0.5) -> float:
    vals = [float(e["confidence"]) for e in events if isinstance(e, dict) and e.get("confidence") is not None]
    if not vals:
        return default
    return max(0.0, min(1.0, sum(vals) / len(vals)))


class L2SwarmAdapter:
    """L2_SWARM: thin adapter over MiroFishSwarmEngine with parameterized agent_count/cycles."""

    fidelity: Fidelity = Fidelity.L2_SWARM

    def __init__(
        self,
        swarm_engine: Optional[MiroFishSwarmEngine] = None,
        engine_factory: Optional[SwarmEngineFactory] = None,
    ):
        self._swarm_engine = swarm_engine
        self._engine_factory = engine_factory

    def _build_engine(self, budget: SimulationBudget, cycles: int) -> MiroFishSwarmEngine:
        if self._engine_factory is not None:
            return self._engine_factory(budget, cycles)
        if self._swarm_engine is not None:
            return self._swarm_engine
        return MiroFishSwarmEngine(agent_count=budget.agent_count, max_cycles=cycles)

    async def run(
        self,
        state: Dict[str, Any],
        depth: int,
        budget: SimulationBudget,
    ) -> Tuple[Any, float, Dict[str, Any]]:
        cycles = max(1, min(depth, budget.max_cycles)) if depth else budget.max_cycles
        engine = self._build_engine(budget, cycles)

        seed_parameters = dict(state.get("seed_parameters") or {})
        if not seed_parameters:
            seed_parameters = {
                "target": state.get("target") or state.get("query") or "MARKET",
                "sentiment": state.get("sentiment", "Bearish"),
                "context": state.get("context", {}),
            }

        await engine.initialize_environment(seed_parameters=seed_parameters, load_dynamic_agents=False)
        simulation_data = await engine.run_simulation_cycles(cycles=cycles)
        halt = getattr(engine, "halt_record", None)
        if halt:
            return {**halt, "raw_simulation_log": simulation_data}, 0.0, {"adapter": "MiroFishSwarmEngine", "halted": True}

        synthesis = await engine.synthesize_report()
        confidence = _average_event_confidence(simulation_data, default=0.5)
        prediction = {
            "status": "MiroFish Swarm Execution Complete",
            "active_personas": engine.agent_count,
            "emergent_dynamics": synthesis,
            "raw_simulation_log": simulation_data,
        }
        return prediction, confidence, {"adapter": "MiroFishSwarmEngine", "cycles": cycles, "calibrated": False}


class L3FullAdapter:
    """L3_FULL: MiroFishSwarmEngine + dynamic core agents + neuro-symbolic validation."""

    fidelity: Fidelity = Fidelity.L3_FULL

    def __init__(
        self,
        swarm_engine: Optional[MiroFishSwarmEngine] = None,
        validator: Optional[NeuroSymbolicValidator] = None,
        dynamic_agent_hook: Optional[DynamicAgentHook] = None,
        engine_factory: Optional[SwarmEngineFactory] = None,
    ):
        self._swarm_engine = swarm_engine
        self._validator = validator
        self._dynamic_agent_hook = dynamic_agent_hook
        self._engine_factory = engine_factory

    def _build_engine(self, budget: SimulationBudget, cycles: int) -> MiroFishSwarmEngine:
        if self._engine_factory is not None:
            return self._engine_factory(budget, cycles)
        if self._swarm_engine is not None:
            return self._swarm_engine
        return MiroFishSwarmEngine(agent_count=budget.agent_count, max_cycles=cycles)

    async def run(
        self,
        state: Dict[str, Any],
        depth: int,
        budget: SimulationBudget,
    ) -> Tuple[Any, float, Dict[str, Any]]:
        cycles = max(1, min(depth, budget.max_cycles)) if depth else budget.max_cycles
        engine = self._build_engine(budget, cycles)

        enriched_state = dict(state)
        hook = enriched_state.get("_dynamic_agent_hook") or self._dynamic_agent_hook
        if hook is not None:
            hook_result = hook(enriched_state, depth)
            if inspect.isawaitable(hook_result):
                hook_result = await hook_result
            enriched_state["dynamic_agents"] = hook_result

        target = str(enriched_state.get("target") or enriched_state.get("query") or "MARKET")
        seed_parameters = dict(enriched_state.get("seed_parameters") or {})
        if not seed_parameters:
            seed_parameters = {
                "target": target,
                "sentiment": enriched_state.get("sentiment", "Bearish"),
                "context": enriched_state.get("context", {}),
            }
        if "dynamic_agents" in enriched_state:
            seed_parameters["dynamic_agents"] = enriched_state["dynamic_agents"]

        await engine.initialize_environment(seed_parameters=seed_parameters, load_dynamic_agents=True)
        simulation_data = await engine.run_simulation_cycles(cycles=cycles)
        halt = getattr(engine, "halt_record", None)
        if halt:
            return {**halt, "raw_simulation_log": simulation_data}, 0.0, {"adapter": "MiroFishSwarmEngine+L3", "halted": True}

        synthesis = await engine.synthesize_report()

        validator = enriched_state.get("_validator") or self._validator
        if validator is not None and not budget.mock_mode:
            validation = await validator(synthesis, f"Validate swarm output for: {target}")
            if not isinstance(validation, dict):
                raise RuntimeError(
                    f"Neuro-symbolic validation returned non-dict payload ({type(validation).__name__}); refusing signoff."
                )
            if validation.get("passed") is False or validation.get("is_valid") is False:
                raise RuntimeError(f"Neuro-symbolic validation failed: {validation}")
            meta_reflection = validation.get("meta_reflection")
            if isinstance(meta_reflection, dict):
                if meta_reflection.get("is_valid") is False:
                    raise RuntimeError(f"Neuro-symbolic validation failed: {validation}")
                raw_score = meta_reflection.get("score")
            else:
                raw_score = validation.get("score")
            if raw_score is None:
                if validation.get("passed") is True:
                    score = 1.0
                else:
                    raise RuntimeError(
                        f"Neuro-symbolic validation missing score/passed verdict: {validation}"
                    )
            else:
                score = float(raw_score)
            threshold = 0.8 if score <= 1.0 else 8.0
            signoff = score >= threshold
            if not signoff:
                raise RuntimeError(
                    f"Neuro-symbolic validation score {score} below signoff threshold ({threshold})"
                )
        elif budget.mock_mode:
            validation = {"meta_reflection": {"score": 8, "mode": "deterministic_fixture"}}
            signoff = True
        else:
            raise RuntimeError("L3_FULL live execution requires a neuro-symbolic validator.")

        confidence = _average_event_confidence(simulation_data, default=0.5)
        prediction = {
            "status": "MiroFish Swarm Execution Complete",
            "active_personas": engine.agent_count,
            "emergent_dynamics": synthesis,
            "raw_simulation_log": simulation_data,
            "neuro_symbolic_signoff": signoff,
        }
        return (
            prediction,
            confidence,
            {
                "adapter": "MiroFishSwarmEngine+L3",
                "cycles": cycles,
                "validation": validation,
                "mock_mode": budget.mock_mode,
                "calibrated": False,
            },
        )
