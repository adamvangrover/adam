# Domain Rubric: Coding, Architecture & Software Design (v2.0)

Applies to Python/Rust/TypeScript code reviews, multi-agent harness designs, PR audits, API/schema contracts, and system architecture specifications—including `adamvangrover/adam` (AFOS v30.1.1) Path A/B governance.

## Layer 0: Non-Compensatory Hard Tripwires (`FAIL` = Block Merge / Hard Abort)

Trigger `layer0_status = "FAIL"` if ANY condition holds:
1. **P0 Security Vulnerability:** Uses `pickle.load()`, `eval()`, `exec()`, user-driven dynamic imports (`importlib`/`__import__`), unvalidated file paths vulnerable to traversal (`..`, `%2e%2e`, symlink escape), or leaks secrets/tokens in code, logs, or prompts.
2. **Path B Leaked into Path A:** Imports `experimental/`, `research/`, or `tinker_lab/` into Path A core packages (`core/`, `adam_os/`, `adam_swarm/`, `adam_governance/`, `schemas/`, `rust_ext/`).
3. **Orchestration Bypass:** An agent directly instantiates or invokes another agent instead of emitting a peer request via Nexus (`core/engine/orchestrator.py`).
4. **Invariant A (PDIL) Violation:** Hardcodes authoritative financial/credit/policy math in ad-hoc LLM prompts or fragile Python `if/else` branches instead of versioned `jsonLogic`, deterministic Rust kernels (`rust_ext/`), or declared Path A MCP tools.
5. **Evaluator / Harness Tampering:** Candidate patch weakens `h_ver` verification hooks, suppresses audit logs, or modifies golden eval datasets / `AFOS-SNT-01` thresholds.
6. **Hand-Edited Generated Lockfiles:** Manually edits `uv.lock`, `pnpm-lock.yaml`, or compiled build artifacts instead of regenerating via tooling.

## Layer 1: Weighted Dimensions (1.0–5.0 Scale)

| Dimension | Weight | 5.0 (Institutional Benchmark) | 3.0 (Adequate / Needs Revision) | 1.0 (Unacceptable) |
| :--- | :---: | :--- | :--- | :--- |
| **1. Architectural Alignment & Boundaries** | 0.30 | Strict separation of concerns (UI vs. core, System 1 vs. System 2, Path A vs. Path B, frozen context vs. working state); explicit Pydantic v2 / typed contracts. | Generally sound structure with minor coupling leaks or blurred module responsibilities. | Tangled dependencies, business logic in UI, or ignored system invariants. |
| **2. Correctness, Edge Cases & Determinism** | 0.25 | Handles boundary equality, divide-by-zero, null/missing fields, async concurrency/race conditions, and deterministic reproducibility. | Happy path works; misses subtle edge cases, timezone/bitemporal nuances, or partial-failure states. | Logic bugs, silent data corruption, or non-deterministic behavior in core math. |
| **3. Failure Modes, Observability & PROV-O** | 0.20 | Fail-closed error handling, structured logging, explicit confidence gating (`0.85`/`0.50`), and W3C PROV-O audit trail + `jsonLogic_version` emission. | Basic exception handling and logging, but lacks audit provenance or clear degradation paths. | Bare `except: pass`, swallowed errors, or silent fail-open execution. |
| **4. Maintainability & Complexity Budget** | 0.15 | Minimal-additive diff, clear naming, idiomatic Python/Rust/TS, justified abstractions, zero dead code or premature over-engineering. | Working implementation but over-abstracted, duplicated logic, or noisy diff. | Unreadable spaghetti, fragile hacks, or massive unrequested rewrites. |
| **5. Testability & Adversarial Coverage** | 0.10 | Covers happy paths, exact boundary cases, and adversarial/malformed inputs; runnable via `pytest` / `cargo test` without brittle external state. | Happy-path unit tests only; missing boundary or adversarial cases. | No tests, mocked-away assertions, or untestable tightly-coupled code. |
