# Baseline Evolution Loop (`v30.next-T0`)

Closed-loop runbook for `adamvangrover/adam`. It uses only files in this repo, with no dependency on Gmail, Google
Drive or an LLM session. Adapted from the Dec 27, 2026 baseline pack to the scripts already on `main`.

## 1. Two ledgers

| Ledger | Holds | Scorer |
|---|---|---|
| `state/track_record.jsonl` | Live forecasts read from committed SYSCORE ledgers | `scripts/score_syscore_forecasts.py`, then `scripts/score_track_record.py` |
| `state/track_record_t0.jsonl` | The 14-row T0 baseline, kept exactly as supplied | `scripts/score_track_record_t0.py` |

The formats and CRPS methods differ (99-point ensemble against three-quantile pinball), so do not average their scores.
T0 forecasts were supplied after the fact and have no commit from before their resolution, unlike the live ledger.
New forecasts go in the live ledger; the T0 file is closed.

To use the prompts in other runtimes, see `docs/RUNTIME_ADAPTERS.md`.

## 2. Seven-step loop

1. **Emit forecast:** commit a SYSCORE ledger before its resolution close.
2. **Settle post-close:** the live scorer reads FRED/Yahoo closes. T0 settlements go in `state/settlements_t0.json`.
   Never change earlier ledger rows.
3. **Score outside `h_ver`:** run the scorers above. T0 `pre_baseline_gap` and `directional_only` rows are never scored.
4. **Propose a Path B shadow edit:** a minimal single-module patch when calibration drifts or a schema defect appears.
5. **Blind cross-family challenge:** the verifier must come from a different model family than the producer.
   `scripts/audit_prompt_library.py` checks this against `evals/model_registry.yaml`.
6. **Tier 2 human approval:** required for protected modules, policy rules and prompt routing.
7. **Promote:** merge only after CI passes, and re-sign `config/trusted_manifest.json` where required.

## 3. Protected change: `h_ver` Edit 3

- **Scope:** only the estimate/holiday tag check in `h_ver`.
- **Rule:** never auto-applied. It ships in its own PR and needs owner review and a signed manifest.

## 4. Open gaps

- All 50 prompts pass the auditor, but 16 models they can use are `shadow_only` in `evals/model_registry.yaml`. The router
  skips those until Tier 2 promotion.
- The portable pack's values for five models already in the registry differ, including prices. The registry's were kept.
- Sep 25, Nov 20 and Nov 30 have no original forecast. They stay as gap rows and must not be backfilled.
