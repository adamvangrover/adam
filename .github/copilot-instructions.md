# Copilot instructions for ADAM

These repository-scoped instructions supplement `AGENTS.md` and the constitutional boot chain; they do
not replace them.

## Interaction pattern

- For review-only requests, do not edit files. Give a short, ranked set of evidence-based recommendations
  with confidence and reasoning.
- For implementation requests, state a compact plan, make the smallest focused change, and verify it with
  the narrowest relevant check. Keep observed repository facts separate from proposals.
- Preserve the additive Path A/Path B boundaries, provenance, and human approval requirements in `AGENTS.md`.
- Do not claim that a capability or validation exists unless the repository or a completed check supports it.

## Repository alignment

- `config/canonical_tree.yaml` is the generated index's source of truth. The v30.next canonical Python
  kernel is `src/adam/core/`; `core/` remains live transitional code mapped for harvest. Describe both
  accurately rather than calling both canonical.
- `uv.lock` is the root workspace lockfile. Prefer the locked `uv` developer workflow in `docs/setup_guide.md`.
  The current Python CI workflows still install with `pip`; do not describe those environments as lock-equivalent.
- Live pulses may add sourced, time-stamped observations and emit early warnings. They must not update
  canonical policy, model weights, patterns, rubrics, evaluator seals, versions, or gates.
- Canonical changes belong to supervised releases: agents may prepare proposals and evidence, but Tier 2
  changes require the human approval and verification gates defined by `CONSTITUTION.md`.
- Treat worker/judge expansion as future scope unless explicitly requested; prefer the current ports,
  orchestrator, and deterministic evaluators.
