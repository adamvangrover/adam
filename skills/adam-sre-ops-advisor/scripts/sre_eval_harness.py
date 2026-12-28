#!/usr/bin/env python3
"""
sre_eval_harness.py
Deterministic SRE Latency & Concurrency Benchmark Harness for adamvangrover/adam (/core_kernel).
Compares Baseline (Naive DAG fan-out + double JSON deserialization + sync PROV-O I/O)
against Hardened (Bounded Semaphore + Zero-Copy Validation + Async Batch PROV-O + Layer0xLayer1 Gate).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class KernelRPCEnvelope:
    trace_id: str
    agent_id: str
    domain: str
    epoch_ms: int
    layer0_policy_ok: int
    layer1_runtime_ok: int
    payload_vector: list[float]

    @classmethod
    def from_raw_fast(cls, raw_bytes: bytes) -> KernelRPCEnvelope:
        data = json.loads(raw_bytes.decode("utf-8"))
        return cls(
            trace_id=str(data["trace_id"]),
            agent_id=str(data["agent_id"]),
            domain=str(data["domain"]),
            epoch_ms=int(data["epoch_ms"]),
            layer0_policy_ok=int(data["layer0_policy_ok"]),
            layer1_runtime_ok=int(data["layer1_runtime_ok"]),
            payload_vector=list(data["payload_vector"]),
        )


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = (len(sorted_values) - 1) * (pct / 100.0)
    lower = math.floor(idx)
    upper = math.ceil(idx)
    if lower == upper:
        return sorted_values[int(idx)]
    weight = idx - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


class AsyncProvOBatchLedger:
    """Bounded non-blocking W3C PROV-O JSONL writer with Multiplicative Safety Gate."""

    def __init__(self, path: Path, max_queue: int = 2048, flush_batch_size: int = 32) -> None:
        self.path = path
        self.queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=max_queue)
        self.flush_batch_size = flush_batch_size
        self._worker_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self._worker_task = asyncio.create_task(self._flush_loop())

    async def stop(self) -> None:
        await self.queue.put(None)
        if self._worker_task:
            await self._worker_task

    async def commit_event(self, env: KernelRPCEnvelope) -> str:
        # Multiplicative safety gate: Layer 0 x Layer 1
        if (env.layer0_policy_ok * env.layer1_runtime_ok) == 0:
            raise PermissionError(f"Safety gate tripped for trace_id={env.trace_id}")
        canonical = json.dumps(asdict(env), sort_keys=True, separators=(",", ":")).encode("utf-8")
        sha256_hex = hashlib.sha256(canonical).hexdigest()
        record = json.dumps(
            {
                "prov_type": "prov:Activity",
                "trace_id": env.trace_id,
                "agent_id": env.agent_id,
                "domain": env.domain,
                "sha256": sha256_hex,
                "safety_gate": env.layer0_policy_ok * env.layer1_runtime_ok,
            },
            separators=(",", ":"),
        )
        await asyncio.wait_for(self.queue.put(record), timeout=0.05)
        return sha256_hex

    async def _flush_loop(self) -> None:
        batch: list[str] = []
        with self.path.open("a", encoding="utf-8") as fh:
            while True:
                item = await self.queue.get()
                if item is None:
                    if batch:
                        fh.write("\n".join(batch) + "\n")
                        fh.flush()
                    break
                batch.append(item)
                if len(batch) >= self.flush_batch_size or self.queue.empty():
                    fh.write("\n".join(batch) + "\n")
                    fh.flush()
                    batch.clear()


async def run_naive_dag_wave(raw_messages: list[bytes], ledger_path: Path) -> list[float]:
    """Simulates un-throttled fan-out with synchronous disk I/O contention."""
    latencies_ms: list[float] = []

    async def _naive_worker(raw: bytes) -> None:
        t0 = time.perf_counter()
        intermediate = json.loads(raw.decode("utf-8"))
        re_encoded = json.dumps(intermediate)
        parsed = json.loads(re_encoded)
        digest = hashlib.sha256(re_encoded.encode("utf-8")).hexdigest()
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"trace_id": parsed["trace_id"], "sha256": digest}) + "\n")
            fh.flush()
        await asyncio.sleep(0.001)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    await asyncio.gather(*(_naive_worker(m) for m in raw_messages))
    return sorted(latencies_ms)


async def run_hardened_dag_wave(
    raw_messages: list[bytes], ledger_path: Path, max_concurrency: int = 32
) -> list[float]:
    """Simulates bounded DAG scheduler with async batch PROV-O ledger and safety gate."""
    latencies_ms: list[float] = []
    sem = asyncio.Semaphore(max_concurrency)
    ledger = AsyncProvOBatchLedger(ledger_path)
    await ledger.start()

    async def _hardened_worker(raw: bytes) -> None:
        t0 = time.perf_counter()
        async with sem:
            env = KernelRPCEnvelope.from_raw_fast(raw)
            await ledger.commit_event(env)
            await asyncio.sleep(0.001)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    try:
        async with asyncio.TaskGroup() as tg:
            for m in raw_messages:
                tg.create_task(_hardened_worker(m))
    finally:
        await ledger.stop()

    return sorted(latencies_ms)


async def main(agent_count: int = 80) -> dict[str, Any]:
    raw_messages: list[bytes] = [
        json.dumps(
            {
                "trace_id": f"trc-20261106-{i:04d}",
                "agent_id": f"agent-node-{i:03d}",
                "domain": ("enterprise" if i % 3 == 0 else "research" if i % 3 == 1 else "governance"),
                "epoch_ms": 1794010000000 + i,
                "layer0_policy_ok": 1,
                "layer1_runtime_ok": 1,
                "payload_vector": [float(x) * 0.015 for x in range(32)],
            }
        ).encode("utf-8")
        for i in range(agent_count)
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        naive_ledger = Path(tmpdir) / "naive_prov.jsonl"
        hardened_ledger = Path(tmpdir) / "hardened_prov.jsonl"

        naive_lat = await run_naive_dag_wave(raw_messages, naive_ledger)
        hardened_lat = await run_hardened_dag_wave(raw_messages, hardened_ledger, max_concurrency=32)

    report = {
        "agent_count": agent_count,
        "naive_ms": {
            "p50": round(percentile(naive_lat, 50), 3),
            "p95": round(percentile(naive_lat, 95), 3),
            "p99": round(percentile(naive_lat, 99), 3),
            "p99_9": round(percentile(naive_lat, 99.9), 3),
            "mean": round(statistics.mean(naive_lat), 3),
        },
        "hardened_ms": {
            "p50": round(percentile(hardened_lat, 50), 3),
            "p95": round(percentile(hardened_lat, 95), 3),
            "p99": round(percentile(hardened_lat, 99), 3),
            "p99_9": round(percentile(hardened_lat, 99.9), 3),
            "mean": round(statistics.mean(hardened_lat), 3),
        },
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    asyncio.run(main())
