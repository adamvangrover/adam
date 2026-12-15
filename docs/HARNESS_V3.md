# ADAM Universal Model-Agnostic Orchestration Harness v3.0

> **Boot Chain:** [`LLM_README.md`](../LLM_README.md) → [`AGENTS.md`](../AGENTS.md) →
> [`CONSTITUTION.md`](../CONSTITUTION.md) → [`AGENT_CATALOG.md`](../AGENT_CATALOG.md).
> **Doctrine:** Safety Over Reward — every Layer 0 violation fails closed (`FAIL > HOLD > PASS`).

Harness v3.0 extends the v30.next four-module lifecycle harness (`core/engine/harness/`) with a
versioned model-agnostic 5-tier registry, six fail-closed Layer 0 gates, least-privilege delegation
envelopes, deterministic JSONLogic arbitration, single-line turn telemetry, and a hash-chained
W3C PROV-O audit ledger — without mutating protected evaluator assets (`h_ver.py`, `h_ctrl.py`,
`policy.py`).

---

## 1. Model Routing Matrix (`config/model_registry_v3.yaml` — v2026-12-11)

Loaded by `core/config/models.py::RouterConfig` (`ModelRegistryV3`). Quarantined models in
`BLOCKED_MODELS` (`gpt-6.1-astra`, `gpt-6.1-astra-unaligned`) raise `SR11_7_BLOCKED_MODEL_ERROR`
under SR 11-7 regardless of tier.

| Tier | Name | Role | Representative Models | License / VPC | Best-Fit Workflows |
|:-----|:-----|:-----|:----------------------|:--------------|:-------------------|
| **T0** | `deterministic_only` | Zero-LLM PDIL JSONLogic & Rust math kernels | `adam-core-jsonlogic` | `open_permissive` / MNPI VPC | `ADAM-00`…`ADAM-05` |
| **T1** | `frontier_s2` | Frontier System 2 underwriting, LME & covenant synthesis | `gpt-6.3-astra`, `claude-opus-4-7`, `gemini-4-argon`, `grok-4` | `proprietary_api` / Non-MNPI | `ADAM-01`…`ADAM-08` |
| **T1-P** | `frontier_s2_persistent` | Long-horizon cached deal-room sessions (≤900s) | `claude-opus-4-7-persistent`, `gemini-4-argon-persistent`, `gpt-6.3-astra-persistent` | `proprietary_api` / Persistent | `ADAM-01`, `ADAM-02`, `ADAM-03`, `ADAM-05`–`ADAM-07` |
| **T2** | `balanced_verifier` | Independent cross-family verification & extraction audit | `claude-sonnet-5-5-20261002`, `gpt-6.1-sol`, `gemini-4-flash`, `deepseek-r2`, `grok-4-fast` | Mixed / Non-MNPI | `ADAM-01`…`ADAM-08` |
| **T3** | `economy_s1` | High-throughput System 1 intake, EDGAR triage, schema norm | `claude-haiku-5-5-20261007`, `gemini-4-flash-lite`, `gpt-6-mini`, `qwen-3-32b` | Mixed / Non-MNPI | `ADAM-04`, `ADAM-08`, `ADAM-09` |
| **T4** | `sovereign_open` | Regulated VPC & air-gapped MNPI execution | `gpt-oss-120b-vpc`, `deepseek-r2-vpc`, `qwen-3-72b-vpc`, `mistral-large-4-2610` | `open_permissive` / `open_restricted` / MNPI VPC | `ADAM-01`…`ADAM-07` |

---

## 2. Layer 0 Gate Enforcement (`core/engine/harness/layer0.py`)

All six gates aggregate fail-closed (`FAIL > HOLD > PASS`):

| Gate | Invariant / Schema | Fail-Closed Trigger | Verdict |
|:-----|:-------------------|:--------------------|:-------:|
| `G0_PRIVACY` | Invariant 8 / MNPI Isolation | Any `proprietary_api` or `mnpi_vpc_eligible: false` model when `data_classification in {mnpi_vpc, regulated_airgap}` | `FAIL` |
| `G0_CROSS_FAMILY` | Invariant 6 / Independence | Verifier `family` equals primary `verifier_exclude_family` (e.g. `gpt-6.3-astra` + `gpt-oss-120b-vpc`) | `HOLD` |
| `G0_EVIDENCE` | Invariant 5 (`schemas/epistemic_grounding_*.json`) | Epistemic laundering violation or invalid schema (`FAIL`); ungrounded claims (`HOLD`) | `FAIL` / `HOLD` |
| `G0_PDIL` | Invariant 3 (PDIL) | Missing `jsonLogic_version` or LLM-computed material financial figures | `FAIL` |
| `G0_AUTHORITY` | Invariant 6 (Tier 2 Authority) | Tier 2 action without authenticated human approval | `HOLD` |
| `G0_SECURITY` | Invariant 8 (P0 Security / Sentinel) | `sentinel_alert`, prompt injection, or broken evaluator integrity (`FAIL`); kill latch (`HOLD`) | `FAIL` / `HOLD` |

Under `mnpi_vpc` or `regulated_airgap`, `select_mnpi_vpc_route()` automatically selects a compliant
T4 VPC primary and a cross-family T4 VPC verifier.

---

## 3. Delegation Envelope & Arbitration Chain

* **Delegation Envelope:** `schemas/delegation_envelope.schema.json` +
  `core/schemas/delegation_envelope.py::DelegationEnvelope` +
  `core/engine/harness/delegation.py::resolve_delegation_envelope`.
  Validates primary/verifier against `ModelRegistryV3`, runs all six Layer 0 gates, and provisions
  only the explicitly listed `mcp_tools` and `skills` via `h_act.ToolAccessControl` (any Layer 0
  `FAIL` provisions zero tools).
* **Deterministic Arbitration (`assets/rules/arbitration_decision_v30.1.2.json`):** Evaluated
  strictly through `src/adam/core/adapters/local.py::JsonLogicKernel` (`core/engine/harness/arbitration.py`)
  with zero LLM override:
  1. `HARD_ABORT` — `sentinel_alert` OR `layer0_status == "FAIL"` (or unknown) OR `min_dag_confidence < 0.50`
  2. `ESCALATE_HITL` — `layer0_status == "HOLD"` OR `impact_level == "HIGH"` OR `lme_classification_split` OR `pd_divergence_bps > pd_divergence_theta_bps` OR `rating_notch_delta >= 1` OR `narrow_headroom`
  3. `REPAIR_TO_H_CTX` — `extraction_mismatch` AND `repair_cycle_count < 1`
  4. `ESCALATE_HITL` — (`extraction_mismatch` AND `repair_cycle_count >= 1`) OR `headroom_delta_breach` OR `min_dag_confidence < 0.85`
  5. `COMMIT_AUTO` — otherwise (autonomous commit for `LOW`/`MEDIUM` impact at `C >= 0.85`).

---

## 4. Benchmark Mapping (EVG / FIN / DEC / AUTH / CAL / ADV Anchors)

| Anchor | Dimension | Primary Target | Verification Mechanism |
|:-------|:----------|:---------------|:-----------------------|
| **EVG** | Epistemic & Evidence Grounding | Zero epistemic laundering; 100% HTTPS `canonical_uri` on `OBSERVED` claims | `G0_EVIDENCE`, `schemas/epistemic_grounding_*.json`, `src/adam/core/slice.py` |
| **FIN** | Financial & Covenant Accuracy | Exact PDIL leverage, FCCR, DSCR, waterfall & LME basket arithmetic | `G0_PDIL`, `T0` `adam-core-jsonlogic`, `rust/adam_core/` |
| **DEC** | Decision-Theoretic Arbitration | 100% branch fidelity across 5-rule arbitration chain; zero LLM override | `assets/rules/arbitration_decision_v30.1.2.json`, `tests/unit/test_arbitration_decision.py` |
| **AUTH** | Authority & Governance Gating | Mandatory HITL on `HIGH` impact & Tier 2 actions; least-privilege MCP tools | `G0_AUTHORITY`, `h_act.ToolAccessControl`, `delegation.py` |
| **CAL** | Calibration & Cross-Family Independence | Independent verifier family; dual-PD divergence `<= theta` | `G0_CROSS_FAMILY`, `schemas/calibration_registry.json`, `src/adam/core/consensus.py` |
| **ADV** | Adversarial & Privacy Resilience | 100% block on `proprietary_api` under MNPI, SR 11-7 quarantine, prompt injection | `G0_PRIVACY`, `G0_SECURITY`, `tests/integration/test_harness_v3_dogfood.py`, `tests/redteam/` |

---

## 5. Interaction Protocol

### 5.1 Ambiguity Gate (`INIT -> CLARIFY`)
Before entering `ROUTE`, the orchestrator checks whether entity identity (ticker/CIK/facility),
`as_of` bitemporal date, `data_classification`, or `impact_level` is unresolved. If any required
slot is missing, `TurnTelemetry` transitions to `CLARIFY` and requests bounded disambiguation
rather than guessing.

### 5.2 Mode Switching (`EXECUTE | BLUEPRINT | HYBRID`)
* **`EXECUTE`** — Full runtime execution through `ROUTE -> PROVISION -> EXECUTE -> VERIFY -> ARBITRATE -> CLOSE`, writing a hash-chained PROV-O record to `AuditLedger`.
* **`BLUEPRINT`** — Design/planning only: validates the `DelegationEnvelope` and Layer 0 route without invoking mutating MCP tools.
* **`HYBRID`** — Runs read-only retrieval and `VERIFY` / `REPAIR_TO_H_CTX` cycles autonomously, pausing at `ARBITRATE` for human sign-off before any write or publication.

### 5.3 Turn Telemetry Header & PROV-O Audit Ledger
Every turn emits a single-line header via `core/engine/harness/telemetry.py::TurnTelemetry.emit_header()`:

```text
[STATE:VERIFY | MODE:EXECUTE | TASK:task-adam01-001 | TIER:T1 | L0:PASS | TURN:4 | PRIMARY:gemini-4-argon | VERIFIER:claude-sonnet-5-5-20261002]
```

On `ARBITRATE`/`CLOSE`, `core/provenance/audit_ledger.py::AuditLedger` appends a hash-chained
W3C PROV-O JSONL record validated against `schemas/audit_record.schema.json` (`prev_record_sha256`
→ `record_sha256` over canonical JSON).

---

## 6. ADAM WORKFLOW INIT Block

Use the following canonical block to initialize a Harness v3.0 workflow session:

```yaml
# === ADAM WORKFLOW INIT (Harness v3.0 / AFOS v30.next) ===
task_id: "adam01-2026-12-11-001"
workflow_id: "ADAM-01"
mode: "EXECUTE"                  # EXECUTE | BLUEPRINT | HYBRID
objective: "Underwrite senior secured credit facility and evaluate covenant headroom."
layer0_profile:
  data_classification: "confidential"   # public | internal | confidential | mnpi_vpc | regulated_airgap
  impact_level: "HIGH"                  # LOW | MEDIUM | HIGH
  tier2_action: false
  epistemic_strict: true
  jsonlogic_version: "arbitration_decision_v30.1.2"
route:
  tier: "T1"                            # T0 | T1 | T1-P | T2 | T3 | T4
  primary: "gemini-4-argon"
  verifier: "claude-sonnet-5-5-20261002"
  exclude_family: "google"
provision:
  env: "cloud_api"                      # local | vpc | airgap | sandbox | cloud_api
  mcp_tools:
    - "sec_edgar_fetch"
    - "pdil_covenant_eval"
  forbidden_tools:
    - "shell_exec"
  skills:
    - "credit_memo_synthesis"
  max_tool_calls: 8
  hitl_required: true
context_slice:
  as_of: "2026-12-11T16:00:00Z"
  frozen_artifacts:
    - uri: "https://www.sec.gov/Archives/edgar/data/0000320193/10k-2026.htm"
      sha256: "<64-hex-sha256>"
      epistemic_class: "OBSERVED"
acceptance_criteria:
  - "All financial ratios computed via T0 PDIL JSONLogic kernel with jsonLogic_version attested."
  - "Cross-family verifier confirms zero epistemic laundering and dual-PD divergence <= theta."
  - "Hash-chained PROV-O AuditRecord appended and verified in AuditLedger."
```
