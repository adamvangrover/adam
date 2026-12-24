# ADR-005: Bounded Recursive Self-Improvement, Human Operator Harness, and Studio UI

* **Status:** Proposed (v30.next) — becomes Accepted on Tier 2 human merge
* **Date:** 2026-12-24
* **Constitution:** Invariant 1 (Path A/B isolation), Invariant 4 (four-module harness), Invariant 5 (evidence gate), Invariant 6 (multiplicative safety gating), Invariant 7 (W3C PROV-O), Invariant 8 (evaluator isolation)
* **Extends:** [ADR-001](ADR-001-path-a-b-isolation.md), [ADR-003](ADR-003-evidence-envelope-v2-epistemic-gate.md), [ADR-004](ADR-004-calibration-weighted-consensus-and-human-bottleneck.md), [`docs/HARNESS_V3.md`](../HARNESS_V3.md)

---

## 1. Context

ADAM already implements the core components of a safe autonomous system, but they are not yet connected into a closed human-in-the-loop improvement cycle:

1. **Harness v3.0** (`core/engine/harness/`) enforces six fail-closed Layer 0 gates (`layer0.py`), deterministic 5-rule JSONLogic arbitration (`arbitration.py`, `assets/rules/arbitration_decision_v30.1.2.json`), single-line `TurnTelemetry` headers (`telemetry.py`), `EXECUTE | BLUEPRINT | HYBRID` modes, and a hash-chained W3C PROV-O `AuditLedger` (`schemas/audit_record.schema.json`).
2. **Out-of-sample calibration & assurance** exist in `lab/calibration/replay.py` (Brier/CRPS replay over `SHA256SUMS`-pinned `OBSERVED` cases), `evals/runner/eval_assurance_gate.py`, `evals/runner/run_benchmark.py` (EVG/FIN/DEC/AUTH/CAL/ADV), and the staged rulebook in `EXPERIENCE.md`.
3. **ADAM Studio** (`apps/studio/`) is the canonical presentation-only UI root (`owner: UI`), currently rendering two published static JSON artifacts via `scripts/publish_studio_artifacts.py`.

Without a unified operator contract, `ESCALATE_HITL` and `HYBRID` pauses end in ad-hoc terminal inspection rather than structured provenance, human overrides are lost instead of feeding calibration, and `apps/studio/` does not yet serve as the daily operator workbench. Conversely, allowing unconstrained runtime self-modification would violate Invariant 1 (Path A/B firewall), Invariant 6 (Safety Over Reward), and Invariant 8 (protected evaluator isolation).

---

## 2. Decision

ADAM adopts a **Bounded Recursive Self-Improvement (RSI) Operator Harness** with three strictly decoupled planes:

```text
  [Path A: Harness v3.0 Runtime]
    INIT -> CLARIFY -> ROUTE -> PROVISION -> EXECUTE -> VERIFY -> ARBITRATE -> CLOSE
                                                                      │
                                  HOLD / HYBRID / Tier 2 pause        ▼
                        [OperatorDecision (W3C PROV-O, hash-chained)] ◄── [UI: apps/studio/]
                                                                      │     (read-only artifacts +
                                  Harvest frozen OBSERVED cases       ▼      signed decision port)
                        [Path B: lab/rsi/ Offline Improvement Loop]
                          Harvest -> Propose (mutable assets only) -> Evaluate (G0 x L1) -> PR Packet
                                                                      │
                                  Tier 2 human review + CI gate       ▼
                                     [Promotion PR into Path A / EXPERIENCE.md]
```

### 2.1 Operator Decision Contract (`schemas/operator_decision.schema.json`)

Every human intervention on a `CLARIFY`, `ESCALATE_HITL`, `HYBRID` pause, or Tier 2 promotion is recorded as an immutable, hash-chained W3C PROV-O `OperatorDecision` linked to the triggering `AuditRecord`:

| Field | Type / Constraint | Purpose |
| :--- | :--- | :--- |
| `decision_id` | `string` (UUID/ULID) | Unique decision identifier |
| `audit_record_sha256` | `^sha256:[a-f0-9]{64}$` | Cryptographic link to `AuditRecord.record_sha256` |
| `task_id` | `string` | Correlates with `TurnTelemetry.task_id` |
| `operator_id` | `string` | Authenticated human operator identity |
| `action` | `APPROVE \| REJECT \| EDIT_WITH_REASON \| REQUEST_REPAIR \| PROMOTE_RULE` | Bounded operator verdict |
| `rationale` | `string` (required on `REJECT` / `EDIT_WITH_REASON`) | Structured failure reason for RSI harvesting |
| `failure_tags` | `array<enum>` (`EVG \| FIN \| DEC \| AUTH \| CAL \| ADV \| UX`) | Maps directly to Harness v3.0 benchmark anchors |
| `layer0_status_at_review` | `PASS \| HOLD \| FAIL` | Enforces invariant: `APPROVE` is rejected if `FAIL` |
| `prev_decision_sha256` / `decision_sha256` | `^sha256:[a-f0-9]{64}$` | Append-only chain integrity |

**Hard Rule:** `OperatorDecision` cannot override a Layer 0 `FAIL` (Constitution Part II). On `FAIL`, the only valid operator actions are `REJECT` or `REQUEST_REPAIR` (after root-cause remediation).

### 2.2 Bounded Path B RSI Pipeline (`lab/rsi/`)

All recursive self-improvement executes **offline in Path B (`lab/rsi/`)**. Path A never imports `lab/rsi/`. Each cycle runs four deterministic stages:

1. **Harvest (`lab/rsi/harvest.py`):**
   * Reads append-only `AuditLedger` records, `OperatorDecision` overrides, and `evals/runner/eval_assurance_gate.py` failures.
   * Materializes bitemporal regression/calibration case sets under `lab/calibration/cases/` with a sibling `SHA256SUMS` digest file.
   * Enforces Invariant 5: only `OBSERVED` cases with an `https://` `canonical_uri` are eligible to update `schemas/calibration_registry.json`; synthetic or fixture cases are tagged `STATIC_FIXTURE` / `SYNTHETIC_CALIBRATED` and restricted to benchmark testing.

2. **Propose (`lab/rsi/propose.py`):**
   * Groups harvested failures by `failure_tags` (EVG/FIN/DEC/AUTH/CAL/ADV) and generates bounded candidate diffs.
   * **Strict Surface Boundary:**

| Surface | RSI May Propose Diff? | Promotion Path |
| :--- | :---: | :--- |
| External prompt & skill markdown/JSON assets | Yes | Automated Path B eval → Tier 2 PR |
| `EXPERIENCE.md` Section 2 (Staged Candidates) | Yes | Automated Path B eval → Tier 2 PR |
| Non-protected routing preferences (`config/model_registry_v3.yaml` weights/fallbacks within compliant tiers) | Yes | Automated Path B eval → Tier 2 PR |
| `schemas/calibration_registry.json` (via `lab/calibration/replay.py --write`) | Replay-only | Tier 2 PR + `adam verify --write-manifest` |
| Protected evaluators (`core/engine/harness/h_ver.py`, `h_ctrl.py`, `policy.py`, `layer0.py`), PDIL JSONLogic rulesets, `config/trusted_manifest.json`, `.adam_halt` logic | **No (Forbidden)** | Human-authored PR only (Invariant 8) |

3. **Evaluate (`lab/rsi/evaluate.py`):**
   * Runs the candidate against:
     * **Layer 0 gate suite:** `pytest tests/unit/test_architecture_boundaries.py`, `test_arbitration_decision.py`, `test_studio_boundary.py`, and `evals/runner/eval_assurance_gate.py`. Any Layer 0 `FAIL` sets \(G_0 = 0 \implies C_{\text{eff}} = 0.0\) and immediately discards the candidate.
     * **Benchmark suite:** `evals/runner/run_benchmark.py` across EVG/FIN/DEC/AUTH/CAL/ADV; requires zero anchor regression.
     * **Out-of-sample calibration:** `lab/calibration/replay.py` (Brier skill for binary, ensemble CRPS skill for continuous); requires \(\Delta S^{\text{hist}} \ge 0\) and positive improvement on the targeted failure cluster.

4. **Promote (`lab/rsi/promote.py`):**
   * Emits a self-contained `RsiProposalPacket` JSON artifact (diff summary, harvested case IDs, before/after \(G_0 \times L_1\) and Brier/CRPS deltas, provenance hashes) for `apps/studio/`.
   * Opens a single, additive, non-breaking PR for Tier 2 human review. Never pushes to `main` or auto-merges.

### 2.3 Presentation-Only Operator UI (`apps/studio/`)

`apps/studio/` remains strictly presentation-only (`owner: UI`; no financial math, no Path A imports, verified by `tests/unit/test_studio_boundary.py`). It consumes published JSON artifacts from `scripts/publish_studio_artifacts.py` (extended additively in `studio_artifacts.v2`) and submits operator verdicts through a thin, schema-validated local decision endpoint or CLI handoff.

`apps/studio/` is organized into four canonical operator views:

1. **HITL Approval Queue:** Lists pending `ESCALATE_HITL` and `HYBRID` packets with their `TurnTelemetry` header (`[STATE:... | MODE:... | L0:...]`), 6-gate Layer 0 status matrix, PDIL deterministic math vs. LLM narrative side-by-side, and `Approve / Reject / Edit / Request Repair` actions emitting `OperatorDecision` records.
2. **Execution & Provenance Inspector:** Renders the `INIT → CLOSE` state trace, W3C PROV-O lineage chain (`prev_record_sha256 → record_sha256`), epistemic class badges (`OBSERVED`, `CALCULATED`, `MODEL_EST`, `PENDING`) with clickable `canonical_uri` links, and `.adam_halt` kill-latch status.
3. **RSI & Calibration Workbench:** Displays `EXPERIENCE.md` Section 2 staged candidates and `RsiProposalPacket` artifacts with before/after EVG/FIN/DEC/AUTH/CAL/ADV and Brier/CRPS deltas, linking directly to the candidate PR for Tier 2 sign-off.
4. **Legacy Showcase Bridge:** Surfaces high-value `showcase/` consoles (e.g., `mission_control.html`, `unified_credit_console.html`) as linked/framed modules without deleting legacy files or breaking `showcase/manifest.json`.

---

## 3. Phased Rollout & Acceptance Criteria

Each phase lands as a self-contained, additive PR off `main`:

| Phase | Scope | Deliverables | Verification Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Operator Decision Contract & HITL Queue | `schemas/operator_decision.schema.json`; `core/provenance/operator_ledger.py` (hash-chained append-only writer); additive `hitl_queue` export in `scripts/publish_studio_artifacts.py`; HITL Queue + Provenance Inspector views in `apps/studio/` | Unit tests enforcing `FAIL` non-override & hash-chain integrity; `scripts/publish_studio_artifacts.py --check`; `tests/unit/test_studio_boundary.py`; `tests/unit/test_architecture_boundaries.py` |
| **Phase 2** | Path B RSI Runner (`lab/rsi/`) | `lab/rsi/{harvest,propose,evaluate,promote}.py`; protected-asset guard refusing edits to `src/adam/core/verify.py` `PROTECTED_ASSETS` / `PDIL_RULESETS`; `RsiProposalPacket` schema | End-to-end Path B dry-run test over fixture `OperatorDecision` + `AuditLedger` records verifying `G0=0` rejection and zero Path A imports |
| **Phase 3** | Studio RSI Workbench & Scheduled Cadence | RSI & Calibration Workbench tab in `apps/studio/`; Legacy Showcase Bridge; optional scheduled CI / Devin Automation running `lab/rsi/` to queue benchmark-verified PRs | Playwright CDP smoke test on `apps/studio/` (`0` `pageerror`); `scripts/build_dashboard_manifest.py` clean; CI green |

---

## 4. Consequences

* **(+)** Human attention is concentrated on high-leverage `HOLD` / `HYBRID` decisions and evidence-backed RSI PRs rather than raw agent transcripts.
* **(+)** Every human override compounds into frozen, auditable regression and calibration cases instead of disappearing in chat history.
* **(+)** Protected evaluators, PDIL math, and Layer 0 gates remain physically isolated from self-modification (Invariant 1 & Invariant 8).
* **(−)** Improvement velocity is intentionally bounded by Tier 2 human review and out-of-sample `OBSERVED` case availability; cold-start workflows default to conservative `HOLD` routing until calibration history accumulates.

---

## 5. References

* [`CONSTITUTION.md`](../../CONSTITUTION.md) — Part I (Eight Layer 0 Invariants) & Part II (Multiplicative Gate)
* [`docs/HARNESS_V3.md`](../HARNESS_V3.md) — Harness v3.0 routing, Layer 0 gates, delegation envelope, arbitration chain, and `TurnTelemetry`
* [`EXPERIENCE.md`](../../EXPERIENCE.md) — Section 1 (Promoted Policy) & Section 2 (Staged Candidates)
* [`lab/calibration/README.md`](../../lab/calibration/README.md) — Layer 3 Brier/CRPS replay harness
* [`apps/studio/README.md`](../../apps/studio/README.md) — Presentation-only UI boundary and artifact publishing
