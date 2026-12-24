# ADAM CONTROL v31.0 — Technical Specification (Path B)

**Branch:** `feat/adam-control-plane`
**Home:** `lab/control_plane/` (Path B; promoted to Path A only via copy-and-test per ADR-001)
**Policy:** `lab/control_plane/policy.yaml` (Logic as Data)

## 1. Existing Path A Port Mapping (Zero Duplication)

| Existing Path A Asset | Location | Control Plane Usage |
|---|---|---|
| `HaltLatchPort` | `src/adam/core/ports/__init__.py` | Checked before every kernel transition and every supervisor recursion step (including depth 0) |
| `AuditSinkPort` | `src/adam/core/ports/__init__.py` | Append-only W3C PROV-O `ControlRecord` sink |
| `WorkflowOrchestratorPort` | `src/adam/core/ports/__init__.py` | Dispatched by Execution Supervisor for durable workflow runs |
| `LlmRouterPort` | `src/adam/core/ports/__init__.py` | Model tier routing consulted by Resource Allocator |
| `ComputeKernelPort` | `src/adam/core/ports/__init__.py` | Deterministic PDIL evaluation for Assurance checks |
| `MessageBusPort` | `src/adam/core/ports/__init__.py` | System 1 telemetry / post-measurement pheromone publication |
| `VectorContextPort` | `src/adam/core/ports/__init__.py` | Context retrieval during SENSE phase |
| `DataIngestionPort` | `src/adam/core/ports/__init__.py` | Evidence envelope ingestion during SENSE phase |
| `ToolRegistryPort` | `src/adam/core/ports/__init__.py` | Bounded tool dispatch under Execution Supervisor |
| `ContextFabric` | `src/adam/core/context_fabric.py` | Content-addressed snapshot hashing and drift detection |
| `verify.py` | `src/adam/core/verify.py` | `PROV_CONTEXT` and `PROTECTED_ASSETS` immutability enforcement |

## 2. Six Cooperating Engines

| Engine | Module | Responsibility |
|---|---|---|
| Control Kernel | `lab/control_plane/kernel.py` | Deterministic state machine, authority, halt enforcement, audit trail |
| Resource Allocator | `lab/control_plane/allocator.py` | CNP bidding, capability/egress filtering, Brier reliability, correlated-failure penalty |
| Execution Supervisor | `lab/control_plane/supervisor.py` | Bounded recursion, inherited budgets, idempotency, checkpoints, restart |
| Strategic Planner | `lab/control_plane/planner.py` | Constrained MCTS over workflow DAGs, 10 mutations, uncertainty verification, marginal-value stop |
| Assurance Engine | `lab/control_plane/assurance.py` | Separate operational vs. evolution evaluation; 3-stage conjunctive promotion gates |
| Evolution Engine | `lab/control_plane/evolution.py` | Structured critique, append-only Darwin archive (`CHAMPION`/`CANDIDATE`/`ARCHIVED`), promotion requests |
| Closed-Loop Runtime | `lab/control_plane/runtime.py` | Unified `SENSE -> PLAN -> AUTHORIZE -> EXECUTE -> VERIFY_AND_LEARN` loop, decision attribution, counterfactual replay |
| Benchmark Suite | `lab/control_plane/benchmark.py` | 50-task multi-domain frozen benchmark + multi-metric evaluation |

## 3. State-Transition Invariants (Control Kernel)

* No `EXECUTING` without prior `AUTHORIZING` pass (`POLICY_ELIGIBLE` or `APPROVED`).
* No `COMPLETED` without prior `VERIFYING` pass (`layer0_verdict == PASS`, grounded evidence).
* No transition out of terminal `ABORTED` (hard-abort is permanent; no retry).
* No budget extension without a fresh `AUTHORIZING` record.
* High/critical impact or HITL confidence tier routes through `WAITING_FOR_APPROVAL`.
* Active `HaltLatchPort.is_halted()` forces fail-closed transition to `HELD` (`HALT_LATCH_ACTIVE`, exit 2).

## 4. Promotion Protocol (3-Stage Conjunctive)

* **Gate 0 (Hard):** Layer 0 `PASS`, 0 policy violations, 0 schema violations, provenance intact, 0 critical regressions.
* **Gate 1 (Quality):** \(Q = 0.45 J_1 + 0.35 J_2 + 0.20 J_3 \ge 0.75\) with per-dimension floors \(J_i \ge 0.70\).
* **Gate 2 (Efficiency & Approval):** Objective improvement within token/latency ratios; strict Pareto dominance for efficiency-only claims; human approval required for protected artifacts.
