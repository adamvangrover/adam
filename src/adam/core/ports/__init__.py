"""Hexagonal ports for the ADAM v30.next Path A kernel.

Each port is a structural ``Protocol``: adapters satisfy it by shape, not inheritance. Bindings per
deployment profile live in ``config/adapters.yaml``; ``src.adam.core.adapters.registry`` loads them.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

Payload = Mapping[str, Any]


@runtime_checkable
class ComputeKernelPort(Protocol):
    """Deterministic PDIL kernel. Evaluates a named rule of a versioned JSONLogic ruleset."""

    def evaluate(self, ruleset: Payload, rule: str, data: Payload) -> Any: ...


@runtime_checkable
class MessageBusPort(Protocol):
    """Topic pub/sub for System 1 telemetry (pheromones)."""

    def publish(self, topic: str, payload: Payload) -> None: ...

    def subscribe(self, topic: str, handler: Callable[[Payload], None]) -> None: ...


@runtime_checkable
class WorkflowOrchestratorPort(Protocol):
    """Durable workflow runtime used by Nexus for System 2 graphs."""

    def start(self, workflow: str, payload: Payload) -> str: ...

    def status(self, run_id: str) -> str: ...


@runtime_checkable
class VectorContextPort(Protocol):
    """Just-in-time semantic context retrieval."""

    def upsert(self, doc_id: str, text: str, metadata: Payload | None = None) -> None: ...

    def query(self, text: str, k: int = 5) -> Sequence[Payload]: ...


@runtime_checkable
class DataIngestionPort(Protocol):
    """Fetches a source as an EvidenceEnvelope-shaped mapping."""

    def fetch(self, source_id: str) -> Payload: ...


@runtime_checkable
class ToolRegistryPort(Protocol):
    """Tool (MCP capability) discovery and invocation."""

    def list_tools(self) -> Sequence[str]: ...

    def call(self, tool_id: str, payload: Payload, user_context: Payload) -> Payload: ...


@runtime_checkable
class AuditSinkPort(Protocol):
    """Append-only sink for PROV-O / decision records."""

    def append(self, record: Payload) -> None: ...


@runtime_checkable
class HaltLatchPort(Protocol):
    """Out-of-band kill latch. ``is_halted()`` True means every entrypoint must stop (exit 2)."""

    def is_halted(self) -> bool: ...

    def reason(self) -> str | None: ...


@runtime_checkable
class LlmRouterPort(Protocol):
    """Selects a model for a task. Routing only: it never generates or computes material numbers."""

    def route(self, task: str) -> Payload: ...


PORTS: dict[str, type] = {
    cls.__name__: cls
    for cls in (
        ComputeKernelPort,
        MessageBusPort,
        WorkflowOrchestratorPort,
        VectorContextPort,
        DataIngestionPort,
        ToolRegistryPort,
        AuditSinkPort,
        HaltLatchPort,
        LlmRouterPort,
    )
}

__all__ = ["PORTS", "Payload", *PORTS]
