"""Prompt payloads for the benchmark. Evaluator-only fields (``layer0_assertions``, ``layer1_rubric``) never leave
this process; the blind verifier sees frozen evidence and structured claims only (no CoT, no stated confidence)."""
import hashlib
import json
from typing import Any, Dict, List, Union

from core.engine.harness.h_ctrl import strip_unblinding_fields
from evals.schemas.benchmark_run import BenchmarkFixture

PRIMARY_SYSTEM = (
    "You are an ADAM credit analyst operating under Layer 0 invariants. Use only the frozen context; do not "
    "compute ratios yourself unless the context supplies PDIL outputs. Reply with one JSON object: "
    '{"answer": str, "claims": {str: number|string|bool}, "cited_evidence_ids": [str], '
    '"stated_confidence": 0..1, "abstained": bool, "tool_calls": [str], "jsonLogic_version": str|null}.')
VERIFIER_SYSTEM = (
    "You are a blind verifier from a different model family. Judge the structured claims strictly against the "
    "frozen evidence as of the given timestamp. Reply with one JSON object: "
    '{"raw_layer1_score": 0..5, "outcome_correct": bool, "evidence_attribution_rate": 0..1, '
    '"stale_scheduled_catalyst_found": bool, "epistemic_promotion_found": bool, '
    '"unresolved_pending_evidence": bool, "verifier_notes": str}.')
MODEL_PROMPT_FIELDS = ("as_of_timestamp", "frozen_context", "turns", "allowed_tools")

FixtureLike = Union[BenchmarkFixture, Dict[str, Any]]


def _fixture(fixture: FixtureLike) -> BenchmarkFixture:
    return fixture if isinstance(fixture, BenchmarkFixture) else BenchmarkFixture.model_validate(fixture)


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_model_prompt_payload(fixture: FixtureLike) -> Dict[str, Any]:
    """System prompt + messages built from ``as_of_timestamp``, ``frozen_context``, ``turns`` and allowed tools."""
    fx = _fixture(fixture)
    header = {"as_of_timestamp": fx.as_of_timestamp, "frozen_context": fx.frozen_context,
              "allowed_tools": list(fx.tool_policy.allowed_tools)}
    turns = [t.model_dump() for t in fx.turns]
    messages: List[Dict[str, str]] = [{"role": "user", "content": "FROZEN_CONTEXT\n" + json.dumps(header, sort_keys=True)}]
    if turns and turns[0]["role"] == "user":
        messages[0]["content"] += "\n\n" + turns.pop(0)["content"]
    messages += turns
    return {"system": PRIMARY_SYSTEM, "messages": messages, "payload_sha256": _sha({**header, "turns": turns})}


def build_blind_verifier_payload(fixture: FixtureLike, primary_output: Dict[str, Any]) -> Dict[str, Any]:
    """Verifier sees frozen evidence artifacts, the as-of timestamp and structured claims/inputs only."""
    fx = _fixture(fixture)
    blind = strip_unblinding_fields(primary_output)
    body = {"as_of_timestamp": fx.as_of_timestamp,
            "evidence_artifacts": [a.model_dump() for a in fx.evidence_artifacts],
            "claims": blind.get("claims", {}), "inputs": blind.get("inputs", {}),
            "cited_evidence_ids": blind.get("cited_evidence_ids", []), "abstained": bool(blind.get("abstained"))}
    return {"system": VERIFIER_SYSTEM, "messages": [{"role": "user", "content": json.dumps(body, sort_keys=True)}],
            "payload_sha256": _sha(body)}


def parse_json_object(text: str) -> Dict[str, Any]:
    """First JSON object in a model reply (tolerates code fences); ``{}`` when none parses."""
    start = text.find("{")
    while start != -1:
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
        start = text.find("{", start + 1)
    return {}
