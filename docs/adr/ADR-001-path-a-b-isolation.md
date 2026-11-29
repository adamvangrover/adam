# ADR-001: Path A / Path B Isolation and Canonical Namespace

* **Status:** Proposed (Sprint 0, `release/v30.next`) — becomes Accepted on Tier 2 human merge
* **Date:** 2026-11-29
* **Constitution:** Invariant 1 (Path A/B isolation), Invariant 8 (P0 security)

## Context

The repository has ~50 legacy top-level roots with overlapping kernels (`core/`, `core_kernel/`, `adam_v3/`,
`afos/`, `adam-os/`, `adam-core/`, `rust_ext/`, ...). Agents cannot tell production code from experiments, and
research code has leaked into runtime paths in the past (see `docs/AGENTS_KNOWLEDGE_BASE.md` §2).

## Decision

1. **Canonical tree.** New Path A work lands in `src/adam/core/`, `src/adam/domains/` and `rust/adam_core/`;
   Path B in `lab/`; presentation in `apps/studio/`; deployment in `deploy/`. The tree and the mapping of every
   legacy root to its canonical target live in `config/canonical_tree.yaml` and are rendered into
   `machine_index.json` (`canonical_tree`, `legacy_root_map`) and `llms.txt` by `scripts/build_machine_index.py`.
2. **Firewall.** Path A never imports Path B (`lab/`, `research/`, `experimental/`, `tinker_lab/`,
   `core/experimental/`) — directly, lazily or via `importlib`. Path B may consume Path A ports.
   Promotion is copy + test.
3. **Enforcement.** `tests/unit/test_architecture_boundaries.py` (AST import firewall driven by
   `machine_index.json` → `directory_map`), `scripts/build_machine_index.py --verify` (zero unmapped legacy
   roots) and `scripts/boot_sec_check.sh` (canonical tree present, exit `4` otherwise).
4. **Ports, not rewrites.** Canonical code reaches legacy implementations only through
   `src/adam/core/ports/` with bindings in `config/adapters.yaml`. Legacy code is not migrated in Sprint 0;
   Sprint 1 harvests it root by root following `legacy_root_map`.
5. **Generated code is a proposal.** Machine-generated changes (including this ADR) are proposed state
   transitions; they become binding only through the Tier 2 human merge gate.

## Consequences

* (+) One place to look for any concept; deterministic, machine-checkable boundaries.
* (+) Legacy roots keep working; nothing is deleted.
* (−) Two trees coexist until Sprint 1 finishes; `legacy_root_map` must be kept current (enforced by `--verify`).

## Supersedes / Prior Art

| Archived ADR | Learning carried forward |
|:-------------|:-------------------------|
| [`legacy/ADR-0001-Decision-Centric-Architecture.md`](legacy/ADR-0001-Decision-Centric-Architecture.md) | Execution kernels are replaceable implementation details behind stable abstractions (evidence, policies, events, decisions) → realised as hexagonal ports in `src/adam/core/ports/`. The seven-kernel split informs the port list (Policy→ComputeKernel, Integration→MessageBus, Governance→AuditSink, Execution→WorkflowOrchestrator, Knowledge→VectorContext). |
| [`legacy/ADR-0001-core-orchestration-decoupling.md`](legacy/ADR-0001-core-orchestration-decoupling.md) | Tight UI/backend coupling and monolithic context windows degrade reasoning → presentation is isolated in `apps/studio/` (UI tag) and may not hold business logic; JIT context retrieval stays behind `VectorContextPort`. |
| [`legacy/ADR-0007-dynamic-in-context-code-evolution.md`](legacy/ADR-0007-dynamic-in-context-code-evolution.md) | "Generative model output is never itself an authorization to modify the repository"; changes pass a policy/scope gate before deterministic verification → decision point 5 and the Tier 2 merge gate. |
| [`legacy/adam_v30_next_genesis_capsule_adr_0001.md`](legacy/adam_v30_next_genesis_capsule_adr_0001.md) | §1.3 canonical namespace consolidation table and migration rules (inventory first, preserve history, log in `docs/DEPRECATIONS.md`, never auto-delete) → `config/canonical_tree.yaml`. The maintained copy of the capsule remains `docs/ADAM_V30_NEXT_GENESIS_CAPSULE.md`. |
