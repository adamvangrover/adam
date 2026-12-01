# ADR-003: EvidenceEnvelope v2 and the Epistemic Gate

* **Status:** Proposed (Sprint 0, `release/v30.next`) — becomes Accepted on Tier 2 human merge
* **Date:** 2026-11-29
* **Constitution:** Invariant 5 (evidence gate), Invariant 7 (PROV-O)

## Context

Swarm outputs mix live observations, calibrated synthetic twins, static fixtures and model estimates. When
these share a field without a label, consensus "launders" estimates into facts — the most dangerous failure
mode for a credit system.

## Decision

1. **One envelope.** Static fixtures, synthetic twins and live observations share `EvidenceEnvelope.v2.0`
   (capsule §4 / §4.1): `envelope_id`, immutable `epistemic_class`, `canonical_uri`, bitemporal `valid_time` /
   `publication_time` / `retrieval_time`, `payload`, `artifact_sha256`. Artifacts wrap envelopes with
   `artifact_type`, `pdil_ruleset_version`, `epistemic_summary`, `governance_gate`, `provenance`.
2. **Closed class set.** `OBSERVED`, `CALCULATED`, `SYNTHETIC_CALIBRATED`, `STATIC_FIXTURE`, `MODEL_EST`,
   `PENDING`, `REJECTED`. Unknown classes are rejected.
3. **No promotion by consensus.** Agreement, confidence or repetition never upgrades a class. Moving
   `STATIC_FIXTURE → SYNTHETIC_CALIBRATED → OBSERVED` is an evidence-state transition requiring independent
   validation and its own provenance record.
4. **`OBSERVED` requirements.** HTTPS `canonical_uri`, all three timestamps, immutable source reference,
   canonical digest and PROV-O lineage. Anything less is at most `MODEL_EST`; missing evidence stays `PENDING`.
5. **Gate.** Epistemic laundering or an `OBSERVED` claim without its requirements is Layer 0 `FAIL`;
   unsealed (`artifact_sha256: null`) Tier 2 artifacts are Layer 0 `HOLD`.
6. **Schemas.** Reuse `schemas/provenance.schema.json`, `schemas/epistemic_grounding_*.json` and
   `schemas/telemetry_stream.schema.json`; the envelope schema is added under `schemas/` in Sprint 1 rather
   than duplicated here.

## Consequences

* (+) Fixtures, twins and live data flow through one Path A interface (`DataIngestionPort`) — swapping data
  sources does not change agents.
* (+) Every number in a publication can be traced to its class and source.
* (−) Producers must label every claim; unlabeled legacy outputs are treated as `MODEL_EST`.

## Supersedes / Prior Art

| Archived ADR | Learning carried forward |
|:-------------|:-------------------------|
| [`legacy/ADR-0003-Swarm-Environment.md`](legacy/ADR-0003-Swarm-Environment.md) | Confidence bands around simulated world-model probabilities and tracked node-connection likelihoods are *model outputs* → they are carried as `MODEL_EST` / `SYNTHETIC_CALIBRATED` envelopes, never as `OBSERVED`. |
| [`legacy/ADR-0005-predictive-tail-scenarios-in-world-models.md`](legacy/ADR-0005-predictive-tail-scenarios-in-world-models.md) | Distributional (not point) forecasts and a registry of tail scenarios with reasoning paths → retained, with the rule that scenario outputs keep their synthetic class and are scored against later observations by `lab/` shadow reconciliation (CRPS/Brier), without relabelling history. |
| [`legacy/adam_v30_next_genesis_capsule_adr_0001.md`](legacy/adam_v30_next_genesis_capsule_adr_0001.md) | §2 Invariant 5, §3.4 isomorphic data plane, §4 polymorphic output contract and §4.1 envelope schema → decision points 1–5 (adopted verbatim). |
