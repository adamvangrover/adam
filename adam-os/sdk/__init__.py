"""Thin umbrella re-export of the ADAM Jules SDK (src/jules)."""

from __future__ import annotations

from src.jules import (
    BaseLLMProvider,
    JulesAgent,
    JulesConfig,
    JulesEngine,
    JulesMemoryManager,
    JulesToolRegistry,
    get_llm_provider,
)

__version__ = "1.0.0"

__all__ = [
    "BaseLLMProvider",
    "JulesAgent",
    "JulesConfig",
    "JulesEngine",
    "JulesMemoryManager",
    "JulesToolRegistry",
    "get_llm_provider",
]
