"""Run-scoped message envelopes and frozen seed snapshots for the MiroFish PheromoneBoard.

Every board message carries ``kind`` and ``run_id``; only ``kind == "action"`` messages from the
current run vote in consensus or feed the report. Older runs stay on the board but never vote.
"""
import hashlib
import json
import random
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional

GLOBAL_EVENTS = "simulation.events.global"
AGENT_ACTIONS = "simulation.actions.agent"
SEED, ACTION = "seed", "action"
KINDS = (SEED, ACTION, "intervention", "latch_event")
SENTIMENTS = ("Bullish", "Bearish", "Neutral")


@dataclass(frozen=True)
class RunScope:
    """Identity of one swarm run: who may vote, which seeds are visible, which RNG drives personas."""
    run_id: Optional[str]
    rng: Any = random
    seed_watermark: Optional[int] = None


LEGACY_SCOPE = RunScope(run_id=None)


def canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def envelope(kind: str, scope: RunScope, valid_time: Any = None, **data: Any) -> Dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"unknown board message kind {kind!r}")
    return {"kind": kind, "run_id": scope.run_id, "valid_time": valid_time, **data}


def in_run(pheromones: Iterable[Any], scope: RunScope, kind: str) -> List[Any]:
    """Messages of ``kind`` from ``scope``'s run; untagged legacy messages belong to no run."""
    picked = [p for p in pheromones if p.data.get("kind", kind) == kind and p.data.get("run_id") == scope.run_id]
    if kind == SEED and scope.seed_watermark is not None:
        picked = [p for p in picked if getattr(p, "sequence_no", 0) <= scope.seed_watermark]
    return picked


def derive_sentiment(context: Any) -> Dict[str, Any]:
    """Directional prior from the request context only; ``None`` when the context carries none."""
    sentiment = context.get("sentiment") if isinstance(context, Mapping) else None
    if sentiment not in SENTIMENTS:
        return {"derived_sentiment": None, "sentiment_source": None, "epistemic_tag": None}
    ref = context.get("sentiment_source_ref")
    return {
        "derived_sentiment": sentiment,
        "sentiment_source": ref or "context.sentiment",
        "epistemic_tag": "[VERIFIED]" if ref else "[MODEL_EST]",
    }


def environment_seed(target: str, context: Any) -> Dict[str, Any]:
    return {"target": target, "context": context, "context_ref": canonical_sha256(context), **derive_sentiment(context)}


def new_scope(run_id: Optional[str] = None, rng_seed: Optional[int] = None) -> tuple[str, int]:
    return run_id or uuid.uuid4().hex, rng_seed if rng_seed is not None else secrets.randbits(64)


def seed_snapshot(scope: RunScope, rng_seed: int, seeds: Mapping[str, Any]) -> Dict[str, Any]:
    frozen = json.loads(json.dumps(dict(seeds), sort_keys=True, default=str))
    return {
        "run_id": scope.run_id,
        "rng_seed": rng_seed,
        "seed_watermark": scope.seed_watermark,
        "seed_digest": canonical_sha256(frozen),
        "seeded_at": time.time(),
        "seeds": frozen,
    }
