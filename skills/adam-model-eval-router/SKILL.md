---
name: adam-model-eval-router
description: Gates for evaluating, routing and promoting models in ADAM. Use when adding a model to the registry, running model regression gates or changing routing.
---

# adam-model-eval-router

Governed multi-family model evaluation and routing skill for ADAM (Path B staging → Path A promotion).

## Shadow Staging & Promotion Gates
- Register `claude-opus-5-6` and `claude-sonnet-5-6` strictly as `status: shadow_only` with `mnpi_vpc_eligible: false` in `config/model_registry_v3.yaml` and `evals/model_registry.yaml`.
- Gate all candidate runs through `tests/evals/test_model_regression_gates.py` anchored to `logs/model_regression_ledger.jsonl` and `evals/fixtures/manifest.sha256`.
- Require Tier 2 HITL sign-off before promoting any Claude 5.6 arm from Path B to Path A.

## Fail-Closed Routing Invariants
- **Hard Rule:** Never enable provider auto-fallback (`auto_fallback_enabled: false`) on safeguard or classifier triggers. Fail closed and log `fallback_triggered_count`; any non-zero count triggers Tier 0 `HARD_ABORT`.
- Enforce cross-family blind verification (`assert_cross_family_verifier`) before any API spend.
- Respect domain routing exclusions (`cryptography_pqc`, `pure_math_proofs`, `untrusted_web_ingestion` for Sonnet 5.6, and `mnpi_private_credit`).

## Anti-Evaluation-Awareness Protocol
- Always pair frozen benchmark suites (`evals/fixtures/adam_v1_smoke.jsonl`, `evals/fixtures/claude_5_6_regression_pack.jsonl`) with unannounced deployment-replay fixtures to counter Claude 5.6 evaluation awareness.
