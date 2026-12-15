import importlib
import sys

import pytest
import asyncio
from unittest.mock import MagicMock, patch


def _without_leaked_mocks():
    """Other test modules install MagicMock stand-ins in sys.modules at import time (e.g. for
    core.engine.meta_orchestrator); drop them, their submodules and core.* so this
    integration test exercises the real pipeline. patch.dict restores sys.modules afterwards."""
    stale = tuple({k for k, v in sys.modules.items() if isinstance(v, MagicMock)} | {"core"})
    return {k: v for k, v in sys.modules.items()
            if not any(k == s or k.startswith(s + ".") for s in stale)}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_deep_dive_pipeline():
    with patch.dict(sys.modules, _without_leaked_mocks(), clear=True):
        await _run_deep_dive_pipeline()


async def _run_deep_dive_pipeline():
    MetaOrchestrator = importlib.import_module("core.engine.meta_orchestrator").MetaOrchestrator
    # Mock LLMPlugin to avoid API key requirements and AgentOrchestrator initialization issues
    with patch('core.system.agent_orchestrator.LLMPlugin') as MockLLM:
        orchestrator = MetaOrchestrator()

        # We trigger the "Deep Dive" path
        query = "Perform a deep dive analysis on TestCorp"
        context = {"simulation_depth": "Deep"}

        result = await orchestrator.route_request(query, context)

        assert result is not None
        if "error" in result:
            pytest.fail(f"Pipeline returned error: {result['error']}")

        assert "v26_knowledge_graph" in result

        kg = result["v26_knowledge_graph"]
        # The mock logic in MetaOrchestrator defaults to AAPL if not specified
        # or uses the query. Let's check what it actually does.
        # In _run_deep_dive_flow: ticker = "AAPL" by default.
        # init_omniscient_state uses this ticker as the target.
        # Fallback uses query or extracted name.
        target = kg["meta"]["target"]
        assert target in ["AAPL", "TestCorp", query, "MockString", "SPY"]

        nodes = kg["nodes"]
        assert "entity_ecosystem" in nodes
        assert "equity_analysis" in nodes
        assert "credit_analysis" in nodes
        assert "simulation_engine" in nodes
        assert "strategic_synthesis" in nodes

        # Check specific deep dive values (mocked)
        assert isinstance(nodes["simulation_engine"]["monte_carlo_default_prob"], str)
        assert nodes["strategic_synthesis"]["final_verdict"]["conviction_level"] >= 1
