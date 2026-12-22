# ADAM OS — Experience & Assurance Rulebook

This root `EXPERIENCE.md` captures durable operational lessons from live Market Mayhem dispatches and assurance gate runs. Rules graduate from Section 2 (Staged Candidates) to Section 1 (Promoted Production Policy) only after Tier 2 human review and CI verification.

## Section 1 — Promoted Baseline Principles

- **Safety Over Reward:** Any Layer 0 integrity, provenance, or epistemic-boundary violation triggers a non-compensatory hard abort (POSIX exit code `4`).
- **No Autonomous Capital Mutation:** Research dispatches, barbell weights, and trade triggers are advisory until explicit Tier 2 human sign-off.

## Section 2 — Staged Candidates

### `L0-SIM-01` — Reject `[Simulated]` & Unhashed Artifacts
- **Layer:** Layer 0 (Non-Compensatory Hard Abort, exit `4`)
- **Rule:** Hard-block any dispatch, ledger entry, or evidence bundle containing a `[Simulated` marker or referencing primary evidence without a verified SHA-256 digest in `manifest.sha256` and a `PASS_LOCAL_SEALED` W3C PROV-O `prov_audit.jsonld`.
- **Verification:** Enforced by `scripts/seal_vol4_no50.sh` (executed deterministically in CI with `ADAM_SEAL_APPEND=false` as well as locally), `evals/runner/eval_assurance_gate.py`, and `.github/workflows/adam_assurance_gate.yml`.

### `L0-CAT-02` — Catalyst Expiry State Machine
- **Layer:** Layer 0 (Non-Compensatory Hard Abort, exit `4`)
- **Rule:** Any catalyst whose `valid_time` (or `release_date`) is strictly earlier than `retrieval_time` cannot remain in `SCHEDULED` or `WATCH`; it must transition to `RESOLVED`, `EXPIRED`, or an explicit post-trigger state prior to sealing.
- **Verification:** `enforce_catalyst_state_machine()` and `transition_expired_catalysts()` in `evals/runner/eval_assurance_gate.py`.

### `L0-IPO-03` — Listing-Status Verification
- **Layer:** Layer 0 (Grounding & Entity Classification)
- **Rule:** Verify public vs. pre-IPO listing status against primary exchange/SEC EDGAR records before sizing or classifying issuers (e.g., 2026 AI IPO class: `ANT`, `SPCX`, `CRWV`, `CBRS`, `SKHY` public; OpenAI and Databricks pre-IPO).
- **Verification:** Cross-checked against immutable SEC EDGAR filings pinned in `manifest.sha256`.

### `L1-AI-SPV-04` — Vendor-Financing / SPV Cross-Check
- **Layer:** Layer 1 (Reasoning & Downside Rigor)
- **Rule:** Whenever an AI hardware supplier and a frontier-model customer share vendor-financing or off-balance-sheet SPV links (e.g., `AVGO`–`ANT`), adjust backlog quality, receivables concentration, and combined portfolio weight caps rather than double-counting demand.
- **Verification:** Explicit disclosure and combined-exposure cap in dispatch credit section.

### `L1-EQ-NORM-05` — One-Time Tariff Refund EPS Strip
- **Layer:** Layer 1 (Earnings Quality Normalization)
- **Rule:** Strip non-recurring tariff refunds or one-time policy windfalls from headline GAAP EPS before assessing valuation support or short-cover triggers (e.g., `LULU` normalized EPS vs. `<$95` cover trigger breach at `$90.66`).
- **Verification:** Separate `[OBSERVED]` headline figures from `[MODEL EST.]` normalized earnings in dispatch tables.

### `L2-RUBRIC-06` — Canonical Assurance Rubric Schema Lock
- **Layer:** Layer 2 (Meta-Governance / Rubric Integrity)
- **Rule:** Lock the Layer 1 assurance rubric in `config/assurance_rubric.json` to scale `1.0–5.0` and weights `{grounding: 0.45, reasoning: 0.35, learning_reusability: 0.20}` using canonical ledger keys (`grounding_evidence_45`, `reasoning_downside_35`, `learning_reusability_20`). Reject legacy or forbidden aliases (including `compliance`) and verify deterministic rounded weighted math within `0.01`.
- **Verification:** Enforced by `load_rubric()`, `compute_layer1_score()`, and `validate_ledger_entry()` in `evals/runner/eval_assurance_gate.py`.

### `L0-SIG-07` — Verified Ed25519 Manifest Signature & Tier 2 Attestation
- **Layer:** Layer 0 (Non-Compensatory Hard Abort, exit `4`)
- **Rule:** Tier 2 publish requires a verified Ed25519 signature (`manifest.sha256.sig`, or optional keyless Sigstore Fulcio/Rekor bundle via `--sigstore`) over `sha256(canonical_manifest || schema_version || ruleset_version)` against the pinned public key in `config/seal_pubkey.pem`, plus a cryptographically bound `tier2_approval` ledger attestation (`{approved_by, approval_sig, ts_utc, manifest_digest, schema_version, ruleset_version}`). Unsigned, tampered, wrong-key, or schema/ruleset-mismatched seals hard-abort before digest verification.
- **Verification:** Enforced by `verify_manifest_signature()` (running before `verify_manifest_digests()`) and `verify_tier2_approval()` in `evals/runner/eval_assurance_gate.py`, `scripts/seal_vol4_no50.sh`, `scripts/apply_loop_bundle.py`, and `.github/workflows/drift_monitor.yml`.
