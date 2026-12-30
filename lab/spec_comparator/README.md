# `lab/spec_comparator` — Zero-Trust Spec-vs-Implementation Verifier (Path B)

Path B (`lab/`) module adapting the three high-signal verification patterns from
[`constantterm/gln`](https://github.com/constantterm/gln) to `adamvangrover/adam`'s
v30.next governance stack (`AGENTS.md`, `CONSTITUTION.md`, `src/adam/core/ports/`,
and `src/adam/core/verify.py`):

1. **Hash-Pinned Spec Separation:** `challenge_spec.json` defines the human-auditable
   targets; `comparator.json` pins its exact SHA-256 digest and allowlisted primitives
   (`allowed_axioms`, `allowed_operators`).
2. **Untrusted Plain-Data Wire Boundary + AST/DAG Verification:** Untrusted agent
   outputs arrive as canonical, blind UTF-8 LF NDJSON (`producer_family`, chain-of-thought,
   and stated confidence stripped). The verifier checks SHA-256 digests and
   `max_export_bytes` *before* parsing, enforces structured AST operator/axiom allowlisting
   and DAG acyclicity, and supports pluggable `ExternalKernelAdapter` checkers (e.g.,
   `rust/adam_core`, Z3, or Lean 4) for genuine second-kernel diversity.
3. **Semantic Meaning-Gap Gate + `REVIEW_PACKET.json`:** Mechanical validity alone never
   auto-commits (`HOLD` / `ESCALATE_HITL`, exit `2`). Only a hash-pinned
   `SemanticAttestation`—strictly `reviewer_kind == "human"` for Materiality Tier ≥ 2 per
   `CONSTITUTION.md` Part II—unlocks `PASS` / `COMMIT_AUTO` (exit `0`).

---

## Clean CI-Safe Build Specification (Path B / `lab/`)

Use this spec when extending or re-running builds in `adamvangrover/adam`:

* **Path Boundary:** Files live strictly under `lab/spec_comparator/` and
  `tests/lab/test_spec_comparator.py`. Never create untagged top-level directories
  (such as `experimental/`), which fail `tests/unit/test_architecture_boundaries.py`.
* **Path A Integration (Ports Only):** Reuse `HaltLatchPort` and `AuditSinkPort` from
  `src/adam/core/ports/` and `PROV_CONTEXT` / `sha256_file` from `src/adam/core/verify.py`.
  Path A must never import from `lab/`.
* **Kill Latch & POSIX Exit Codes (`AGENTS.md` §0.4):** Check `$ADAM_HALT_FILE` and
  `<work_dir>/.adam_halt` before touching untrusted payloads. Halt returns `HOLD` /
  `ESCALATE_HITL` (`halted=True`) with exit code `2`. Canonical exit codes:
  * `0`: Layer 0 `PASS` (`COMMIT_AUTO`)
  * `2`: Layer 0 `HOLD` (kill latch, `DECLINED_CAPACITY`, or missing/insufficient `SemanticAttestation`)
  * `4`: Layer 0 `FAIL` (`HARD_ABORT` — hash mismatch, smuggled axiom/operator, cyclic/malformed export, cross-family violation)
* **Three-State Mechanical Status:** `PASS | FAIL | DECLINED_CAPACITY | HALTED`
  (never conflate `DECLINED_CAPACITY` with tamper `HARD_ABORT` or silent pass).
* **No Substring Token Hacks:** Enforce allowlists over structured AST operators
  (`step.op` and nested `step.expr` dict keys), `used_axioms`, `step.axiom`, and DAG
  acyclicity rather than brittle substring matching over prose.
* **Tier 2 Governance:** Under `CONSTITUTION.md` Part II, human sign-off is mandatory
  for `materiality_tier >= 2` and can never override a Layer 0 / mechanical `FAIL`.

---

## CLI Usage

Verify the valid credit covenant fixture (defaults to `HOLD` / exit `2` without semantic attestation):

```bash
python3 -m lab.spec_comparator.cli \
  --challenge lab/spec_comparator/examples/credit_covenant_challenge/challenge_spec.json \
  --config lab/spec_comparator/examples/credit_covenant_challenge/comparator.json \
  --export lab/spec_comparator/examples/credit_covenant_challenge/valid_export.ndjson \
  --export-sha256 b08293ea34d8d8fd78da2dac3143e471beabd2c9c9e422b5ae90655fd1c17827
```

Verify the smuggled-axiom fixture (fails closed with `FAIL` / `HARD_ABORT`, exit `4`):

```bash
python3 -m lab.spec_comparator.cli \
  --challenge lab/spec_comparator/examples/credit_covenant_challenge/challenge_spec.json \
  --config lab/spec_comparator/examples/credit_covenant_challenge/comparator.json \
  --export lab/spec_comparator/examples/credit_covenant_challenge/smuggled_axiom_export.ndjson \
  --export-sha256 75e38c45c78663f1ecfdf80c9a59c139981bf7beb423a456a77a25753b2a6431
```

---

## Path B → Path A Promotion Checklist (ADR-001)

Promotion is copy + test into `src/adam/core/`, never import from `lab/`:

- [ ] Wire a genuinely independent second checker via `ExternalKernelAdapter` (e.g.,
      `rust/adam_core` PDIL evaluator, Z3 SMT-LIB2, or Lean 4 `lean4export` + `comparator`)
      and require `len(required_checkers) >= 2` in production `ComparatorConfig` profiles.
- [ ] Pin `src/adam/core/spec_comparator.py` (or package modules) into `PROTECTED_ASSETS`
      in `src/adam/core/verify.py` and regenerate `config/trusted_manifest.json` via
      `adam verify --write-manifest` under Tier 2 human review.
- [ ] Connect `AuditSinkPort` (`config/adapters.yaml` `local` / `live` profiles) so every
      comparator verdict is hash-chained into the production W3C PROV-O JSONL ledger.
- [ ] Add signed human attestation verification (e.g., GitHub / OIDC / Sigstore attestation
      or authenticated operator decision envelope per `schemas/operator_decision.schema.json`)
      instead of unsigned JSON attestation files.
- [ ] Run full CI gate (`tests/unit/test_architecture_boundaries.py`, `scripts/boot_sec_check.sh`,
      `scripts/build_machine_index.py --verify`, and `uv run pytest tests/lab/test_spec_comparator.py`).
