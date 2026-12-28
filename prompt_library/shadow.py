"""Render ADAM-11 with its trial edits, without touching the live prompt (docs/SHADOW_EDITS.md)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field

from core.credit_sentinel import stress_engine
from prompt_library.loader import REPO_ROOT, load_prompt_template
from src.adam.core.adapters.local import JsonLogicKernel

EDITS = REPO_ROOT / "prompt_library" / "shadow_edits.yaml"
MAX_LEDGER_AGE_DAYS = 5


class ShadowEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    target: str = Field(..., pattern=r"^ADAM-\d{2}$")
    status: Literal["shadow_only"]
    summary: str
    rule: Literal["show_waterfall", "full_script"]
    when_true: str
    when_false: str


class ShadowEdits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str
    ruleset: str
    edits: List[ShadowEdit]


def load_edits(path: Path = EDITS) -> ShadowEdits:
    return ShadowEdits.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def render_shadow(prompt_id: str, variables: Dict[str, Any], ledger_id: str, edit_ids: Sequence[str],
                  ledgers: Path = stress_engine.LEDGERS) -> Dict[str, Any]:
    """Return the live prompt plus the chosen edits. ``appendix`` is text to attach after the model's reply."""
    config = load_edits()
    chosen = [e for e in config.edits if e.id in edit_ids and e.target == prompt_id]
    if not chosen or len(chosen) != len(set(edit_ids)):
        raise KeyError(f"unknown shadow edit for {prompt_id}: {sorted(set(edit_ids) - {e.id for e in chosen})}")
    prompt = load_prompt_template(prompt_id, variables)
    result = stress_engine.run(ledger_id, ledgers)
    as_of = date.fromisoformat(str(variables["as_of"]))
    age = (as_of - date.fromisoformat(result["session"])).days
    if not 0 <= age <= MAX_LEDGER_AGE_DAYS:
        raise ValueError(f"stress ledger {ledger_id} is {age} days before the brief; expected 0 to {MAX_LEDGER_AGE_DAYS}")
    newer = [d for d in result["later_sessions"] if d <= as_of.isoformat()]
    if newer:
        raise ValueError(f"stress ledger {ledger_id} is not the latest session before the brief; use {newer[-1]}")
    facts = {"sofr_move_bps": abs(result["sofr_change_bps"]), "hy_oas_move_bps": abs(result["hy_oas_change_bps"]),
             "iso_weekday": as_of.isoweekday()}
    ruleset, kernel = json.loads((REPO_ROOT / config.ruleset).read_text(encoding="utf-8")), JsonLogicKernel()
    if not kernel.evaluate(ruleset, "publishes", facts):
        raise ValueError("the brief is not published at weekends")
    command = f"python -m core.credit_sentinel.stress_engine --ledger {ledger_id}"
    blocks, decisions, appendix = [], {}, None
    for edit in chosen:
        decision = bool(kernel.evaluate(ruleset, edit.rule, facts))
        decisions[edit.id] = {edit.rule: decision}
        text = (edit.when_true if decision else edit.when_false).replace("{command}", command)
        if edit.rule == "show_waterfall":
            text += "\n\n" + stress_engine.render(result, full=decision)
        elif decision:
            appendix = f"```python\n{Path(stress_engine.__file__).read_text(encoding='utf-8')}```\n"
        blocks.append(text)
    heading = "Shadow edits. These replace any conflicting instruction above."
    return {**prompt, "user_prompt": "\n\n".join([prompt["user_prompt"], heading, *blocks]), "appendix": appendix,
            "shadow_edits": decisions, "shadow_version": config.version, "jsonLogic_version": ruleset["jsonLogic_version"],
            "hitl_required": True}
