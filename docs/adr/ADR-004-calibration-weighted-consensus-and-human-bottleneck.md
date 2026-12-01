# ADR-004: Calibration-Weighted Consensus and the Human Bottleneck

* **Status:** Proposed (Sprint 0, `release/v30.next`) — becomes Accepted on Tier 2 human merge
* **Date:** 2026-11-29
* **Constitution:** Invariant 2 (Nexus routing), Invariant 4 (harness), Invariant 6 (multiplicative gate)

## Context

A 50–250+ agent swarm produces many correlated opinions. Majority vote and self-reported confidence reward
volume, not skill, and a human cannot review 50 trajectories per decision.

## Decision

1. **Topology.** System 1 (stateless, high fan-out; `MessageBusPort`, NATS JetStream in `full_stack`, in-memory
   bus in `core`) feeds System 2 (stateful workflows; `WorkflowOrchestratorPort`, Temporal in `full_stack`).
   Only Nexus dispatches; agents emit `metadata.next_step`.
2. **Weights.** Nexus weights agent \(i\) by
   \(w_i = L0_i \cdot \text{evidence\_ratio}_i \cdot S_i^{\text{hist}} \cdot \mathbb{I}(\neg\text{bottleneck\_critical}_i)\):
   Layer 0 compliance (0/1), share of claims backed by sealed evidence, read-only out-of-sample calibration
   skill (Brier/CRPS) and absence of critical bottleneck flags. Stated confidence never raises
   \(S^{\text{hist}}\); correlated outputs are not independent evidence; hidden tool timeouts are telemetry faults.
3. **Veto.** `AFOS-SNT-01` and `AFOS-CMP-01` hold asymmetric veto: a Layer 0 fault or spread divergence
   beyond θ forces `HOLD`/`FAIL` regardless of the vote.
4. **Managed loops and telemetry.** Agents run only inside the four-module harness (`h_ctx`, `h_ctrl`,
   `h_act`, `h_ver`) with turn/time/token budgets, `.adam_halt` checks (`HaltLatchPort`) and structured
   telemetry (`SelfReportTelemetry`, `schemas/telemetry_stream.schema.json`) feeding the evidence ratio and
   bottleneck flags.
5. **Human bottleneck.** The swarm compresses its trajectories into a one-page 6-Dimension Decision Packet
   (analytical accuracy, evidence integrity, epistemic governance, risk & downside, actionability,
   confidence & unresolved dissent) reviewed in `apps/studio/`. Tier 2 actions (merge to `main`, protected
   rule edits, credit/capital actions, publication, security-control changes) require an authenticated
   human decision record (capsule §9.2). Human approval cannot override Layer 0 `FAIL`.

## Consequences

* (+) Influence tracks demonstrated calibration and evidence, not volume or confidence.
* (+) Humans review one packet, not 50 transcripts; their decisions are recorded as provenance.
* (−) Requires a calibration registry and history before weights are meaningful; until then
  \(S^{\text{hist}}\) defaults to a conservative constant and decisions route to human review.

## Supersedes / Prior Art

| Archived ADR | Learning carried forward |
|:-------------|:-------------------------|
| [`legacy/ADR-0003-portable-async-adversarial-swarm.md`](legacy/ADR-0003-portable-async-adversarial-swarm.md) | Async, adversarial-aware swarm with 3-layer execution (data/reasoning/execution) and 5-layer governance (governance/models/agents/environments/telemetry) → System 1/System 2 split behind ports; adversarial challengers are inputs to consensus, weighted by calibration, not vote count. |
| [`legacy/ADR-0004-harness-telemetry-and-managed-loops.md`](legacy/ADR-0004-harness-telemetry-and-managed-loops.md) | No unstructured `while True`; managed loops with heartbeats, resource quotas, deterministic checkpoints, PROV-O state at each cycle; structured telemetry events capturing the "why" → decision point 4 (harness + telemetry feeding `evidence_ratio` and bottleneck flags). |
| [`legacy/ADR-0006-dual-plane-architecture.md`](legacy/ADR-0006-dual-plane-architecture.md) | Segregate the fast 1L data plane from the 2L governance plane, which runs independent challengers, JSONLogic gating and PROV-O logging asynchronously → System 1 → Nexus → System 2 + Layer 0 gate; Kafka is replaced by `MessageBusPort` (NATS JetStream full-stack, in-memory core). |
| [`legacy/adam_v30_next_genesis_capsule_adr_0001.md`](legacy/adam_v30_next_genesis_capsule_adr_0001.md) | §3.1–§3.3 calibration-weighted consensus, asymmetric veto, human attention bottleneck; §9 Tier 2 release checklist and human decision record → decision points 2, 3, 5. |
