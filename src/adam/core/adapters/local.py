"""In-memory / local adapters for the ``core`` profile. No network, no external services."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml
from json_logic import jsonLogic

Payload = Mapping[str, Any]


class JsonLogicKernel:
    """ComputeKernelPort: evaluates a rule from a versioned PDIL ruleset with the in-repo JSONLogic engine."""

    def evaluate(self, ruleset: Payload, rule: str, data: Payload) -> Any:
        if not ruleset.get("jsonLogic_version"):
            raise ValueError("PDIL ruleset has no jsonLogic_version")
        rules = ruleset.get("rules") or {}
        if rule not in rules:
            raise KeyError(f"rule not in ruleset {ruleset['jsonLogic_version']}: {rule}")
        missing = sorted(_missing_vars(rules[rule], data))
        if missing:
            raise KeyError(f"{rule}: missing input variable(s) {missing}")
        try:
            result = jsonLogic(rules[rule], dict(data))
        except (ArithmeticError, TypeError) as exc:
            raise ValueError(f"{rule}: {type(exc).__name__}: {exc}") from exc
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError(f"{rule}: non-finite result {result}")
        return result


_SCOPED_OPS = {"map", "filter", "reduce", "all", "some", "none"}


def _missing_vars(expr: Any, data: Any) -> set[str]:
    """``var`` names a rule reads without a default that are absent or null (fail closed).

    Scoped array operators check their inner logic against every item (``reduce``: ``current``/``accumulator``)."""
    if isinstance(expr, list):
        return set().union(*(_missing_vars(e, data) for e in expr)) if expr else set()
    if not isinstance(expr, dict):
        return set()
    missing: set[str] = set()
    for op, args in expr.items():
        if op == "var":
            ref = args[0] if isinstance(args, list) and len(args) == 1 else args
            if isinstance(ref, str) and ref and _resolve(data, ref) is None:
                missing.add(ref)
        elif op in _SCOPED_OPS and isinstance(args, list) and len(args) >= 2:
            missing |= _missing_vars(args[0], data)
            try:
                items = jsonLogic(args[0], dict(data) if isinstance(data, Mapping) else data)
            except Exception:  # noqa: BLE001 - evaluation errors surface from the main jsonLogic call
                items = None
            for i, item in enumerate(items if isinstance(items, list) else []):
                scope = {"current": item, "accumulator": 0} if op == "reduce" else item
                missing |= {f"{op}[{i}].{name}" for name in _missing_vars(args[1], scope) if name != "accumulator"}
            missing |= _missing_vars(args[2:], data)
        else:
            missing |= _missing_vars(args, data)
    return missing


def _resolve(data: Any, name: str) -> Any:
    """Dotted-path lookup matching JSONLogic ``var`` (``a.b``, ``items.0``)."""
    value: Any = data
    for part in name.split("."):
        if isinstance(value, Mapping):
            value = value.get(part)
        elif isinstance(value, Sequence) and not isinstance(value, str) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return None
    return value


class InMemoryMessageBus:
    """MessageBusPort: synchronous topic fan-out; keeps every published message for inspection."""

    def __init__(self) -> None:
        self._handlers: dict[str, list[Callable[[Payload], None]]] = {}
        self.published: list[tuple[str, Payload]] = []

    def publish(self, topic: str, payload: Payload) -> None:
        self.published.append((topic, payload))
        for handler in self._handlers.get(topic, []):
            handler(payload)

    def subscribe(self, topic: str, handler: Callable[[Payload], None]) -> None:
        self._handlers.setdefault(topic, []).append(handler)


class InlineWorkflowOrchestrator:
    """WorkflowOrchestratorPort: runs registered workflows inline, in-process."""

    def __init__(self) -> None:
        self._workflows: dict[str, Callable[[Payload], Any]] = {}
        self._runs: dict[str, str] = {}

    def register(self, name: str, fn: Callable[[Payload], Any]) -> None:
        self._workflows[name] = fn

    def start(self, workflow: str, payload: Payload) -> str:
        run_id = f"{workflow}-{len(self._runs) + 1}"
        if workflow not in self._workflows:
            self._runs[run_id] = "UNKNOWN_WORKFLOW"
            return run_id
        try:
            self._workflows[workflow](payload)
            self._runs[run_id] = "COMPLETED"
        except Exception:  # noqa: BLE001 — status is the contract; callers inspect it
            self._runs[run_id] = "FAILED"
        return run_id

    def status(self, run_id: str) -> str:
        return self._runs.get(run_id, "UNKNOWN_RUN")


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class InMemoryVectorContext:
    """VectorContextPort: token-overlap (Jaccard) retrieval; a stand-in for Qdrant."""

    def __init__(self) -> None:
        self._docs: dict[str, tuple[str, Payload]] = {}

    def upsert(self, doc_id: str, text: str, metadata: Payload | None = None) -> None:
        self._docs[doc_id] = (text, dict(metadata or {}))

    def query(self, text: str, k: int = 5) -> Sequence[Payload]:
        q = _tokens(text)
        scored = []
        for doc_id, (body, meta) in self._docs.items():
            t = _tokens(body)
            score = len(q & t) / len(q | t) if q | t else 0.0
            scored.append({"id": doc_id, "score": score, "text": body, "metadata": meta})
        scored.sort(key=lambda d: (-d["score"], d["id"]))
        return scored[:k]


class LocalFileDataIngestion:
    """DataIngestionPort: reads ``<root>/<source_id>`` JSON files; refuses paths outside ``root``."""

    def __init__(self, root: str | os.PathLike[str] = "reports", sources_config: str | None = None) -> None:
        self.root = Path(root)
        self.sources_config = sources_config  # reference only (config/data_sources.yaml)

    def fetch(self, source_id: str) -> Payload:
        root = self.root.resolve(strict=True)
        path = (root / source_id).resolve(strict=True)
        if not path.is_relative_to(root):
            raise PermissionError(f"source escapes ingestion root: {source_id}")
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"expected a JSON object: {source_id}")
        return value


class StaticToolRegistry:
    """ToolRegistryPort: in-process callables keyed by tool id."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable[[Payload, Payload], Payload]] = {}

    def register(self, tool_id: str, fn: Callable[[Payload, Payload], Payload]) -> None:
        self._tools[tool_id] = fn

    def list_tools(self) -> Sequence[str]:
        return sorted(self._tools)

    def call(self, tool_id: str, payload: Payload, user_context: Payload) -> Payload:
        if tool_id not in self._tools:
            return {"status": "error", "error": f"unknown tool: {tool_id}"}
        return self._tools[tool_id](payload, user_context)


class InMemoryAuditSink:
    """AuditSinkPort: append-only list; optionally mirrored to a JSONL file."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.records: list[Payload] = []
        self.path = Path(path) if path else None

    def append(self, record: Payload) -> None:
        self.records.append(dict(record))
        if self.path:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")


class FileHaltLatch:
    """HaltLatchPort: halted while ``$ADAM_HALT_FILE`` (default ``<repo>/.adam_halt``) exists."""

    def __init__(self, path: str | os.PathLike[str] = ".adam_halt") -> None:
        self.path = Path(os.environ.get("ADAM_HALT_FILE") or path)

    def is_halted(self) -> bool:
        return self.path.exists()

    def reason(self) -> str | None:
        if not self.is_halted():
            return None
        try:
            text = self.path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            text = ""
        return text or f"kill latch present: {self.path}"


class StaticLlmRouter:
    """LlmRouterPort: picks a tier from ``config/llm_routing.yaml`` by capability; never calls a model."""

    def __init__(self, routing_config: str | os.PathLike[str] = "config/llm_routing.yaml") -> None:
        self.routing_config = Path(routing_config)
        self._tiers: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._tiers is None:
            doc = yaml.safe_load(self.routing_config.read_text(encoding="utf-8")) or {}
            self._tiers = doc.get("routing_tiers") or {}
        return self._tiers

    def route(self, task: str) -> Payload:
        tiers = self._load()
        if not tiers:
            return {"status": "no_route", "task": task}
        name = next((n for n, t in tiers.items() if task in (t or {}).get("capabilities", [])), next(iter(tiers)))
        tier = tiers[name] or {}
        return {"status": "routed", "task": task, "tier": name, "provider": tier.get("provider"),
                "model_id": tier.get("model_id")}
