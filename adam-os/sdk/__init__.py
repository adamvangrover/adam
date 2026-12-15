"""ADAM OS Umbrella SDK — thin re-export of src/jules/."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.jules import (  # noqa: E402
    BaseLLMProvider,
    JulesAgent,
    JulesConfig,
    JulesEngine,
    JulesMemoryManager,
    JulesToolRegistry,
    __version__,
    get_llm_provider,
)

__all__ = [
    "BaseLLMProvider",
    "JulesAgent",
    "JulesConfig",
    "JulesEngine",
    "JulesMemoryManager",
    "JulesToolRegistry",
    "__version__",
    "get_llm_provider",
]
