---
name: math-proof-auditor
description: Audits formal mathematics, number theory and symbolic proofs, and says which models may do it. Use when checking a proof or routing a proof task.
---

# math-proof-auditor

Formal mathematics, number theory, and symbolic proof auditing skill.

## Routing Guard (Claude 5.6 Exclusion)
- **Do not route** primary number theory, formal proof verification, or pure math proof tasks to `claude-opus-5-6` or `claude-sonnet-5-6` due to elevated benign false-refusal rates (`routing_exclusions: pure_math_proofs`).
- Route primary proof-auditing workloads to non-Claude primaries (`gpt-6.2-astra`, `gpt-6.3-astra`, `gemini-4-argon`, or sovereign local VPC `gpt-oss-120b-vpc`).

## Determinism Invariant
- All numerical ratio, covenant, and statistical computations remain strictly delegated to deterministic PDIL JSONLogic and Rust kernels (`ComputeKernelPort`).
