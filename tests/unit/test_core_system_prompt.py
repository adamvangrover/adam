"""prompt_library/core_system.md (CORE-SYS-001) is the single runtime root every prompt inherits."""
import re
from pathlib import Path

import pytest

from backend.intelligence.prompt_engine import PromptEngine

LIB = Path(__file__).resolve().parents[2] / "prompt_library"
ROOT = "prompt_library/core_system.md"
INHERITS = re.compile(r"^# INHERITS:\s*(\S+)", re.MULTILINE)
TASKS = sorted((LIB / "tasks").glob("*.md"))


def _parents():
    return {p.relative_to(LIB).as_posix(): m.group(1)
            for p in LIB.rglob("*.md") if (m := INHERITS.search(p.read_text(encoding="utf-8")))}


def test_every_inherited_parent_is_the_core_system_root():
    parents = _parents()
    assert parents, "expected prompts with an INHERITS header"
    assert set(parents.values()) == {ROOT}


@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_task_prompts_render_with_core_system_prepended(task):
    rendered = PromptEngine(prompt_library_root=str(LIB)).load_prompt(
        f"tasks/{task.name}", {"input": "i", "context": "c", "memory": "m", "tools": "t", "code_context": "x"})
    assert rendered.startswith("# ADAM v30.1 — Core System Prompt")
    assert "provenance_trace" in rendered and "prov_o_audit_trail" in rendered
    assert "OUTPUT FORMAT" in rendered


def test_core_system_prompt_uses_canonical_output_fields():
    from core.schemas.agent_schema import AgentOutput

    text = (LIB / "core_system.md").read_text(encoding="utf-8")
    for field in ("answer", "sources", "confidence", "metadata", "provenance_trace"):
        assert field in AgentOutput.model_fields and f'"{field}"' in text
