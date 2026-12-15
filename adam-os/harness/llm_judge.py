"""Rubric grader with epistemic-separation check and deterministic offline fallback."""

from __future__ import annotations

import os
from typing import Any

VALID_TAGS = {"LIVE_OBSERVED", "STRESS_SIM_TAIL", "FEED_REQ", "API_HYDRATE"}


def check_epistemic_separation(response: dict[str, Any]) -> dict[str, Any]:
    """Verify LIVE_OBSERVED vs STRESS_SIM_TAIL separation and jsonLogic_version presence."""
    errors: list[str] = []
    tags = response.get("tags") or []
    if not tags:
        errors.append("Missing epistemic tags.")
    for tag in tags:
        if tag not in VALID_TAGS:
            errors.append(f"Invalid epistemic tag: {tag}")
    if response.get("claims_live_for_simulation"):
        errors.append("Epistemic violation: simulation output tagged as LIVE_OBSERVED.")
    if not response.get("jsonLogic_version"):
        errors.append("Layer 0 violation: missing jsonLogic_version header.")
    return {"passed": len(errors) == 0, "errors": errors}


def grade_response(case: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """Grade a harness case; uses deterministic offline rubric when no LLM key is set."""
    epistemic = check_epistemic_separation(response)
    expected = set(case.get("expected_tags") or [])
    observed = set(response.get("tags") or [])
    tag_coverage = 1.0 if not expected else len(expected & observed) / len(expected)

    mode = "offline-deterministic" if not (os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")) else "rubric-deterministic"
    score = round(0.6 * (1.0 if epistemic["passed"] else 0.0) + 0.4 * tag_coverage, 3)
    return {
        "case_id": case.get("id"),
        "mode": mode,
        "score": score,
        "passed": epistemic["passed"] and score >= 0.8,
        "epistemic_check": epistemic,
        "tag_coverage": round(tag_coverage, 3),
    }
