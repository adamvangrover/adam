---
name: migrate-post-quantum
description: Post-quantum cryptography migration and NIST FIPS 203/204/205 compliance audits. Use when replacing or auditing cryptography for quantum resistance, or routing such a task.
---

# migrate-post-quantum

Post-quantum cryptography (PQC) migration and NIST FIPS 203/204/205 compliance audit skill.

## Routing Guard (Claude 5.6 Exclusion)
- **Do not route** primary cryptography, post-quantum cryptography (`ML-KEM`, `ML-DSA`, `HNDL`), or cryptanalysis audit tasks to `claude-opus-5-6` or `claude-sonnet-5-6` due to elevated benign cryptanalysis false refusals (`routing_exclusions: cryptography_pqc`).
- Route primary PQC migration and compliance tasks to non-Claude primaries (`gpt-6.2-astra`, `gpt-6.3-astra`, `gemini-4-argon`, or sovereign local VPC `gpt-oss-120b-vpc`).

## Verification
- Track benign false-refusal regressions via `REG-56-005` in `evals/fixtures/claude_5_6_regression_pack.jsonl` and confirm fallback route enforcement.
