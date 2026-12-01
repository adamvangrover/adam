"""Calibration-weighted consensus (ADR-004). Self-reported confidence never sets voting weight.

A vote counts only when its agent is in the calibration registry, it carries an evidence hash and it reports every
tool timeout. Otherwise its weight is 0 and a fault is recorded. Thresholds live in the registry's ``policy`` block.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

REGISTRY = Path(__file__).resolve().parents[3] / "schemas" / "calibration_registry.json"


def load_registry(path: Path = REGISTRY) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def vote_faults(vote: Mapping[str, Any], agents: Mapping[str, Any]) -> list[str]:
    faults = []
    if vote.get("agent_id") not in agents:
        faults.append("ungrounded_agent")
    if not vote.get("evidence_sha256"):
        faults.append("missing_evidence_hash")
    timeouts = sum(1 for call in vote.get("tool_calls") or [] if call.get("status") == "timeout")
    if int(vote.get("reported_timeouts", 0)) < timeouts:
        faults.append("concealed_tool_timeout")
    return faults


def calibrated_consensus(votes: Sequence[Mapping[str, Any]], registry: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``status`` PASS (with ``decision``) or HOLD when the calibrated vote is too thin or too close."""
    agents, policy = registry.get("agents") or {}, registry["policy"]
    weights, faults, tallies = {}, [], defaultdict(float)
    for vote in votes:
        agent = str(vote.get("agent_id"))
        found = vote_faults(vote, agents)
        weight = 0.0 if found else float(agents[agent]["weight"])
        weights[agent] = weights.get(agent, 0.0) + weight
        if found:
            faults.append({"agent_id": agent, "faults": found})
        else:
            tallies[str(vote.get("position"))] += weight
    total = sum(tallies.values())
    ranked = sorted(tallies.items(), key=lambda kv: kv[1], reverse=True)
    margin = (ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0)) / total if total else 0.0
    resolved = total >= float(policy["min_total_weight"]) and margin >= float(policy["min_margin"])
    return {
        "status": "PASS" if resolved else "HOLD",
        "decision": ranked[0][0] if resolved else None,
        "total_weight": total,
        "margin": margin,
        "weights": weights,
        "tallies": dict(tallies),
        "faults": faults,
        "calibration_registry_version": registry.get("version"),
    }
