# `adamvangrover/adam` Reference Architecture & SRE SLO Baseline

## 1. Monorepo Topology

- `/core_kernel`: Multi-agent Directed Acyclic Graph (DAG) scheduler, Kernel RPC message bus, bounded worker semaphores, `jsonLogic` policy evaluator, Multiplicative Safety Gate (`Layer 0 x Layer 1`), and bitemporal W3C PROV-O JSONL audit ledger writer.
- `/domains/enterprise`: Institutional credit risk control, BSL/private credit covenant monitoring, LMT/APR recovery waterfalls, and front-office model tie-outs.
- `/domains/research`: Autonomous quantitative research, WhaleScanner SEC EDGAR (13F/13D/13G/10-K/10-Q/Form 4) ingestion pipelines, Market Mayhem cross-asset synthesis, and QMC tail PD simulation kernels.
- `/domains/governance`: SR 11-7 2nd-Line-of-Defense (2LoD) model risk validation, LLM-as-Judge neuro-symbolic arbitration, PD backtesting calibration, and pre-mutation materiality gating.
- `/skills` & `/prompts`: Modular agent skill manifests (`SKILL.md`), evaluation harnesses, and domain-specific system prompts.

## 2. Service Level Objectives (SLOs) at >= 64 Concurrent Agents

| Metric / Component | Target p50 | Target p95 | Target p99 | Hard Timeout / Ceiling |
| :--- | :--- | :--- | :--- | :--- |
| `/core_kernel` RPC Dispatch & Schema Validation | <= 4 ms | <= 12 ms | <= 25 ms | 50 ms |
| DAG Node Scheduling Overhead (64-128 Agents) | <= 8 ms | <= 22 ms | <= 45 ms | 100 ms |
| Rust/Maturin (`PyO3`) QMC Stress Kernel (100k paths) | <= 15 ms | <= 30 ms | <= 55 ms | 150 ms |
| W3C PROV-O Async Ring-Buffer Enqueue + SHA-256 | <= 0.5 ms | <= 1.5 ms | <= 3.0 ms | 10 ms |
| Event-Loop Callback Duration (`asyncio`) | <= 2 ms | <= 10 ms | <= 20 ms | 50 ms (Zero slow callbacks) |

## 3. High-Frequency Bottleneck Signatures & Fixes

1. **Double Deserialization in Kernel RPC:**
   - *Anti-pattern:* `payload = json.loads(raw_bytes); msg = KernelRPCMessage(**payload)` allocates intermediate Python dicts across every DAG edge (`O(E * K)` allocations).
   - *Fix:* Pre-compile a module-level `TypeAdapter(KernelRPCMessage)` in Pydantic v2 and invoke `.validate_json(raw_bytes)` directly in Rust (`pydantic-core`), cutting p99 validation latency by 65-78%.
2. **Unbounded `asyncio.gather` Fan-Out:**
   - *Anti-pattern:* Spawning >50 agent coroutines simultaneously via raw `asyncio.gather(*tasks)` causes socket/FD exhaustion, memory spikes, and tail-latency amplification.
   - *Fix:* Gate DAG layer execution through a priority-weighted `asyncio.Semaphore(max_concurrency)` paired with `asyncio.TaskGroup` and per-task deadline budgets.
3. **PyO3 FFI GIL Starvation:**
   - *Anti-pattern:* Running Monte Carlo, matrix factorizations, or SEC filing regex parsers inside Rust `#[pyfunction]` without releasing the GIL freezes the Python `asyncio` event loop on the calling OS thread.
   - *Fix:* Wrap compute blocks in `py.allow_threads(|| ...)` and pass contiguous NumPy/Arrow zero-copy slices (`PyReadonlyArray1<f64>`).
4. **Synchronous W3C PROV-O Disk Flushes:**
   - *Anti-pattern:* Opening and `fsync`-ing the `.jsonl` audit ledger on every agent state transition serializes all concurrent coroutines behind OS filesystem locks.
   - *Fix:* Hash canonical JSON in memory (`SHA-256`), verify `Layer 0 x Layer 1 == 1`, push to a bounded `asyncio.Queue`, and flush batches asynchronously via a dedicated background committer coroutine with pre-mutation barrier guarantees.

## 4. Continuous Institutional Learning (`EXPERIENCE.md` Schema)

Every completed SRE audit appends a structured lesson entry to prevent recurring operational regressions:

```markdown
### [YYYY-MM-DD] INCIDENT/AUDIT ID: <slug>
- **Component:** `/core_kernel` | `/domains/<name>` | `CI/CD`
- **Symptom & Telemetry:** <p99 spike, error code, or SAST failure>
- **Root Cause:** <exact algorithmic or systems fault>
- **Verified Remediation:** <code/config fix + commit/file reference>
- **Regression Guardrail:** <unit test, benchmark threshold, or jsonLogic tripwire added>
```
