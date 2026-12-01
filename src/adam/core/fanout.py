"""Bounded async fan-out: concurrency cap (backpressure), per-attempt timeout and bounded retries."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Sequence

Call = Callable[[], Awaitable[Any]]


async def bounded_fanout(calls: Sequence[Call], *, concurrency: int, timeout_s: float, retries: int) -> dict[str, Any]:
    """Run every call; never raises for a failing call. Returns per-call results plus latency/in-flight stats."""
    if concurrency < 1 or timeout_s <= 0 or retries < 0:
        raise ValueError("concurrency >= 1, timeout_s > 0 and retries >= 0 are required")
    sem = asyncio.Semaphore(concurrency)
    in_flight = {"now": 0, "max": 0}

    async def run(index: int, call: Call) -> dict[str, Any]:
        async with sem:
            in_flight["now"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["now"])
            started, error = time.perf_counter(), "unknown"
            try:
                for attempt in range(1, retries + 2):
                    try:
                        value = await asyncio.wait_for(call(), timeout_s)
                        return {"index": index, "ok": True, "result": value, "attempts": attempt,
                                "latency_s": time.perf_counter() - started}
                    except asyncio.TimeoutError:
                        error = "timeout"
                    except Exception as exc:  # noqa: BLE001 — every failure is recorded, none propagates
                        error = type(exc).__name__
                return {"index": index, "ok": False, "error": error, "attempts": retries + 1,
                        "latency_s": time.perf_counter() - started}
            finally:
                in_flight["now"] -= 1

    started = time.perf_counter()
    results = await asyncio.gather(*(run(i, call) for i, call in enumerate(calls)))
    return {"results": results, "ok": sum(r["ok"] for r in results), "failed": sum(not r["ok"] for r in results),
            "elapsed_s": time.perf_counter() - started, "max_in_flight": in_flight["max"]}
