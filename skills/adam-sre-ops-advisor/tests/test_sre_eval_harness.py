#!/usr/bin/env python3
"""
tests/test_sre_eval_harness.py
PyTest & Unittest dual-compatible benchmark, W3C PROV-O durability, and Multiplicative
Safety Gate (Layer 0 x Layer 1) regression suite for adamvangrover/adam (/core_kernel).

Enforces:
1. DAG Node Scheduling Overhead SLOs at >= 64 concurrent agents (p50 <= 8ms, p95 <= 22ms, p99 <= 45ms).
2. Multiplicative Safety Gate (Layer 0 x Layer 1 == 0) deterministic tripwire and zero ledger leakage.
3. W3C PROV-O canonical SHA-256 hash integrity and non-blocking ring-buffer enqueue SLO (p99 <= 3.0ms).
4. Percentile interpolation and fast deserialization boundary invariants.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import sys
import tempfile
import time
import unittest
from dataclasses import asdict
from pathlib import Path

# Allow drop-in execution whether located in repo root `tests/` or alongside `sre_eval_harness.py`
_CURRENT_DIR = Path(__file__).resolve().parent
_CANDIDATE_PATHS = [
    _CURRENT_DIR,
    _CURRENT_DIR.parent / "scripts",
    _CURRENT_DIR.parent,
]
for _p in _CANDIDATE_PATHS:
    if (_p / "sre_eval_harness.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sre_eval_harness import (  # noqa: E402
    AsyncProvOBatchLedger,
    KernelRPCEnvelope,
    main,
    percentile,
    run_hardened_dag_wave,
)


def _make_raw_envelope(
    idx: int = 0,
    layer0_policy_ok: int = 1,
    layer1_runtime_ok: int = 1,
    domain: str = "enterprise",
) -> bytes:
    return json.dumps(
        {
            "trace_id": f"trc-20261106-{idx:04d}",
            "agent_id": f"agent-node-{idx:03d}",
            "domain": domain,
            "epoch_ms": 1794010000000 + idx,
            "layer0_policy_ok": layer0_policy_ok,
            "layer1_runtime_ok": layer1_runtime_ok,
            "payload_vector": [float(x) * 0.015 for x in range(32)],
        }
    ).encode("utf-8")


class TestSREHarnessSLOsAndSafetyGate(unittest.TestCase):
    """CI regression suite discoverable by both `pytest` and `python3 -m unittest`."""

    def test_percentile_interpolation_invariants(self) -> None:
        """Verifies boundary conditions and linear interpolation on sorted latency arrays."""
        self.assertEqual(percentile([], 50.0), 0.0)
        self.assertEqual(percentile([4.2], 99.0), 4.2)
        sample = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertEqual(percentile(sample, 0.0), 1.0)
        self.assertEqual(percentile(sample, 50.0), 3.0)
        self.assertEqual(percentile(sample, 100.0), 5.0)
        self.assertTrue(math.isclose(percentile(sample, 25.0), 2.0))
        self.assertTrue(math.isclose(percentile(sample, 75.0), 4.0))

    def test_kernel_rpc_envelope_fast_deserialization(self) -> None:
        """Verifies single-pass bytes-to-envelope deserialization preserves schema types."""
        raw = _make_raw_envelope(idx=7, layer0_policy_ok=1, layer1_runtime_ok=1, domain="governance")
        env = KernelRPCEnvelope.from_raw_fast(raw)
        self.assertEqual(env.trace_id, "trc-20261106-0007")
        self.assertEqual(env.agent_id, "agent-node-007")
        self.assertEqual(env.domain, "governance")
        self.assertEqual(env.epoch_ms, 1794010000007)
        self.assertEqual(env.layer0_policy_ok, 1)
        self.assertEqual(env.layer1_runtime_ok, 1)
        self.assertEqual(len(env.payload_vector), 32)

    def test_multiplicative_safety_gate_tripwire_blocks_untrusted_mutation(self) -> None:
        """
        SR 11-7 2LoD Guardrail: If Layer 0 x Layer 1 == 0 across any failure permutation
        ((0, 1), (1, 0), (0, 0)), commit_event MUST raise PermissionError immediately
        and write zero records to the W3C PROV-O JSONL ledger.
        """
        failure_modes = [
            (0, 1),  # Layer 0 policy tripwire breached
            (1, 0),  # Layer 1 runtime invariant breached
            (0, 0),  # Dual-layer failure
        ]

        async def _run_case(ledger_file: Path, layer0: int, layer1: int) -> None:
            ledger = AsyncProvOBatchLedger(ledger_file, flush_batch_size=4)
            await ledger.start()
            try:
                env = KernelRPCEnvelope.from_raw_fast(
                    _make_raw_envelope(idx=99, layer0_policy_ok=layer0, layer1_runtime_ok=layer1)
                )
                with self.assertRaisesRegex(
                    PermissionError, "Safety gate tripped for trace_id=trc-20261106-0099"
                ):
                    await ledger.commit_event(env)
            finally:
                await ledger.stop()

            content = ledger_file.read_text(encoding="utf-8").strip() if ledger_file.exists() else ""
            self.assertEqual(content, "", f"Untrusted record leaked for mode ({layer0}, {layer1})")

        for idx, (l0, l1) in enumerate(failure_modes):
            with self.subTest(layer0=l0, layer1=l1):
                with tempfile.TemporaryDirectory() as tmpdir:
                    asyncio.run(_run_case(Path(tmpdir) / f"tripwire_{idx}.jsonl", l0, l1))

    def test_w3c_provo_sha256_integrity_and_enqueue_slo(self) -> None:
        """
        Verifies W3C PROV-O JSONL batch persistence, canonical SHA-256 digest matching,
        and async ring-buffer enqueue latency SLO (p99 <= 3.0 ms, hard ceiling <= 10.0 ms).
        """

        async def _run(ledger_file: Path) -> None:
            ledger = AsyncProvOBatchLedger(ledger_file, max_queue=2048, flush_batch_size=16)
            await ledger.start()

            enqueue_latencies_ms: list[float] = []
            expected_hashes: dict[str, str] = {}

            try:
                for i in range(64):
                    env = KernelRPCEnvelope.from_raw_fast(_make_raw_envelope(idx=i))
                    canonical = json.dumps(asdict(env), sort_keys=True, separators=(",", ":")).encode("utf-8")
                    expected_hashes[env.trace_id] = hashlib.sha256(canonical).hexdigest()

                    t0 = time.perf_counter()
                    digest = await ledger.commit_event(env)
                    enqueue_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    self.assertEqual(digest, expected_hashes[env.trace_id])
            finally:
                await ledger.stop()

            sorted_enq = sorted(enqueue_latencies_ms)
            p50_enq = percentile(sorted_enq, 50.0)
            p95_enq = percentile(sorted_enq, 95.0)
            p99_enq = percentile(sorted_enq, 99.0)
            self.assertLessEqual(p50_enq, 0.5, f"PROV-O enqueue p50={p50_enq:.3f}ms breached 0.5ms SLO")
            self.assertLessEqual(p95_enq, 1.5, f"PROV-O enqueue p95={p95_enq:.3f}ms breached 1.5ms SLO")
            self.assertLessEqual(p99_enq, 3.0, f"PROV-O enqueue p99={p99_enq:.3f}ms breached 3.0ms SLO")

            lines = ledger_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 64)
            for line in lines:
                rec = json.loads(line)
                self.assertEqual(rec["prov_type"], "prov:Activity")
                self.assertEqual(rec["safety_gate"], 1)
                self.assertEqual(rec["sha256"], expected_hashes[rec["trace_id"]])

        with tempfile.TemporaryDirectory() as tmpdir:
            asyncio.run(_run(Path(tmpdir) / "provo_audit.jsonl"))

    def test_hardened_dag_wave_meets_slo_at_80_concurrent_agents(self) -> None:
        """
        Enforces /core_kernel DAG scheduling + PROV-O SLOs at >= 64 concurrent agents (80 agents):
        - Hardened p50 <= 8.0 ms, p95 <= 22.0 ms, p99 <= 45.0 ms (Hard ceiling: 100.0 ms)
        - All 80 agent events deterministically committed to W3C PROV-O ledger.
        """

        async def _run(ledger_path: Path) -> None:
            agent_count = 80
            raw_messages = [_make_raw_envelope(idx=i) for i in range(agent_count)]

            hardened_lat = await run_hardened_dag_wave(
                raw_messages=raw_messages,
                ledger_path=ledger_path,
                max_concurrency=32,
            )

            self.assertEqual(len(hardened_lat), agent_count)
            p50 = percentile(hardened_lat, 50.0)
            p95 = percentile(hardened_lat, 95.0)
            p99 = percentile(hardened_lat, 99.0)

            self.assertLessEqual(p50, 8.0, f"Hardened p50 ({p50:.3f}ms) breached 8.0ms SLO")
            self.assertLessEqual(p95, 22.0, f"Hardened p95 ({p95:.3f}ms) breached 22.0ms SLO")
            self.assertLessEqual(p99, 45.0, f"Hardened p99 ({p99:.3f}ms) breached 45.0ms SLO ceiling")

            flushed_lines = ledger_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(flushed_lines), agent_count)

        with tempfile.TemporaryDirectory() as tmpdir:
            asyncio.run(_run(Path(tmpdir) / "hardened_wave.jsonl"))

    def test_main_benchmark_harness_report_contract(self) -> None:
        """Verifies main() returns well-formed telemetry dictionary satisfying p99 <= 45ms."""
        report = asyncio.run(main(agent_count=80))
        self.assertEqual(report["agent_count"], 80)
        self.assertIn("naive_ms", report)
        self.assertIn("hardened_ms", report)
        self.assertLessEqual(report["hardened_ms"]["p99"], 45.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
