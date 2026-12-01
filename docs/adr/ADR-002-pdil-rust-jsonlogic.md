# ADR-002: PDIL — Deterministic Financial Computation in Rust and JSONLogic

* **Status:** Proposed (Sprint 0, `release/v30.next`) — becomes Accepted on Tier 2 human merge
* **Date:** 2026-11-29
* **Constitution:** Invariant 3 (PDIL), Invariant 6 (multiplicative gate), Invariant 7 (provenance)

## Context

LLMs are non-deterministic and cannot be audited as calculators. Earlier iterations let generated Python
compute ratios and thresholds inline, which made results irreproducible and covenant logic untestable.

## Decision

1. **Boundary.** LLMs may extract, classify, hypothesize and narrate. Ratios, leverage, coverage, covenants,
   waterfalls, dual obligor PDs, thresholds and capital/credit constraints execute only through
   `ComputeKernelPort` (`src/adam/core/ports/`).
2. **Two kernels, one port.**
   * **JSONLogic** rule sets (versioned JSON, e.g. `reports/market_mayhem/2026-11-25/pdil_v30_next.json`,
     `assets/`) evaluated by the existing local evaluator (`core/utils/json_logic.py`) — `core` profile.
   * **Rust kernel** `rust/adam_core/` (moved unchanged from `rust_ext/`; PyO3 module name `rust_ext`):
     `RustPDILGatekeeper.evaluate_gate` (`pdil_gate.rs`), `risk.rs`, `stress.rs`, `statistics.rs`,
     `portfolio.rs` — `full_stack` profile, built by Maturin from `rust/adam_core/Cargo.toml`.
3. **Versioning.** Every applicable output carries `jsonLogic_version` / `pdil_ruleset_version`; missing →
   Layer 0 `FAIL`. Inputs are hashed (canonical JSON, SHA-256) so a result can be replayed bit-for-bit.
4. **Immutability.** Rule files and golden fixtures are protected evaluator assets (Invariant 8); changes
   need Tier 2 approval. Decisions are emitted as immutable, hash-chained events through `AuditSinkPort`.
5. **Fail closed.** Non-finite or out-of-range inputs, unknown operators, or a kernel error yield Layer 0
   `FAIL` (exit `4`), never a default score.

## Consequences

* (+) Financial results are reproducible, testable (`cargo test`, pytest) and attributable to a rule version.
* (+) The same rule set runs in-memory (`core`) or in Rust (`full_stack`) behind one contract.
* (−) Rule authors must express logic as JSONLogic or Rust; LLM-proposed formulas need a review step.

## Supersedes / Prior Art

| Archived ADR | Learning carried forward |
|:-------------|:-------------------------|
| [`legacy/ADR-0001-deterministic-policy-engine.md`](legacy/ADR-0001-deterministic-policy-engine.md) | Extract covenant evaluation from workflow code into **JSONLogic** ASTs evaluated by a stateless engine that receives an immutable `FinancialContext` → decision points 1–2; the stateless engine is the `core` binding of `ComputeKernelPort`. |
| [`legacy/ADR-0002-event-sourcing-core.md`](legacy/ADR-0002-event-sourcing-core.md) | State transitions are immutable events in an append-only ledger with a deterministic hash per event; state is rebuilt by replay → decision points 3–4 (input hashing, hash-chained `AuditSinkPort`; existing `src/core/event_sourcing/ledger.py` is the reference implementation). |
| [`legacy/ADR-0002-temporal-workflow-hardening.md`](legacy/ADR-0002-temporal-workflow-hardening.md) | Non-deterministic side effects (LLM calls, DB writes) belong in retried activities, keeping workflow code deterministic and replayable → PDIL evaluation is a pure function invoked from activities via `WorkflowOrchestratorPort`. |
