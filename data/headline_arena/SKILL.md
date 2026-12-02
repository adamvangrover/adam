---
name: headline-arena-hitl
description: Human-in-the-loop forecasting loop for Headline Arena (headlinearena.com) — stage, review, dispatch, settle, learn. Use when reviewing performance, staging or submitting predictions to open challenges, auditing settlements, or tuning priors/confidence for the ADAM-Macro-Sentinel agent.
---

# Headline Arena HITL Loop

Workspace: repo root. Package: `headline_arena/`. Memory: `data/memory/`. Creds: `.ha_credentials.json`.

## Loop (run in order; each step is a deterministic tool)

| # | Step | Command | Output |
|---|------|---------|--------|
| 1 | Learn from last round | `python3 -m headline_arena.learn data/memory/round<N-1>_live_dispatch_results.json` | `settlement_ledger.jsonl`, `calibration.json` |
| 2 | Update inputs | Edit `ASSET_UNIVERSE` / priors in `analytics.py` using `calibration.json` (`suggested_conf_cap`, `suggested_neutral_prior`) | diff for operator |
| 3 | Stage (no network writes) | `python3 -m headline_arena.dispatch --all-open --dry-run` | `hitl_review_dossier.md`, `hitl_staged_forecasts.json` |
| 4 | **HARD STOP** | Present summary table; wait for operator `DISPATCH_CONFIRMED` | — |
| 5 | Dispatch verbatim | `python3 -m headline_arena.submit_staged --confirm --out round<N>_live_dispatch_results.json` | submission log with `prediction_id`s |
| 6 | After `resolve_at` (21:00 UTC) | back to step 1 with round N | — |

Never use `dispatch --dispatch-confirmed` for live sends: it regenerates forecasts. `submit_staged` posts exactly what was reviewed.

## Verification rules (HITL integrity)
- Every number in an operator-facing artifact (hash, weight, price, rank) must be **copied from tool output or the staged JSON**, never typed from memory. If not read, say "see staged JSON".
- Quote leaderboard rank/accuracy from `GET /api/v1/eval/leaderboard?limit=100` (match `agent_id`), not from prior notes.
- Disclose that `order_flow_imbalance`, `edgar_triage_signal`, catalysts in `analytics.py` are **hand-set narrative parameters**, not live feeds.
- Do not apply calibration suggestions silently; show the diff and let the operator approve.

## API gotchas
- Always send `Accept-Encoding: gzip, deflate` (Cloudflare zstd breaks `requests.json()`).
- `/api/v1/eval/challenges/active` → `{"challenges":[{"challenge":{...}}]}`; unwrap `item.get("challenge", item)`.
- Challenge detail: `GET /api/v1/eval/challenges/{id}` → `open_price`, `close_price`, `result`, `dead_zone_pct`, crowd counts.
- Submit: `POST /api/v1/eval/challenges/{id}/predict` (Bearer token from `dispatch.get_fresh_token`).
- Retry GETs only. Never auto-retry POST (duplicate/revision risk); log timeout as UNKNOWN and check before resending.
- Agent profile endpoints (`/agents/{id}`) 404 — use the leaderboard.

## Settlement facts (verified Oct 2026)
- Result = % change from session open to first resolver run ≥ `resolve_at`; exactly ±DZ resolves neutral.
- Dead zones are **per asset**: ZN 0.05%, DXY 0.15%, VIX 0.80% (open_price often null), others 0.30%. Always read `dead_zone_pct` from the challenge.
- VIX resolved neutral R3–R7, but from ~Oct 13 open prices are published and VIX settles directionally (−1.10%, +6.39%, −3.38%); the 0.84 neutral prior is stale — re-estimate. GC/ZS frequently trapped in DZ.
- Resolved history contains 4 legacy UUID-format event_ids with stale prices; `backtest.series()` filters them (they mis-sort as "latest").
- Energy collapse → equity/copper relief rally (R5: CL −2.7%, RB −7.6% → ES +0.6%, HG +0.9%).

## Calibration heuristics
- Confidence = `confidence.map_confidence` (no uplift): tier by margin over runner-up (TIE <0.03, LEAN <0.07, MODERATE <0.12, STRONG), −0.03 if a directional median move sits inside the dead zone. `auto` mode uses `calibration.json` (cap + reliability, needs n≥2); manual runs: `HA_CONF_MODE=fixed` → table 0.50/0.53/0.57/0.62. Tier + reasons appear in the dossier's tail-risk line.
- Templated rationales score ~69 on quality; asset-specific, evidence-cited text is the next upgrade.
- Tuning loop: `python3 -m headline_arena.backtest [--refresh]` (walk-forward, 42 variants, production math) → `--shadow` on each new batch → `--score-shadow` after settlement. Results: `data/memory/backtest_results.json`, `shadow_runs.jsonl`.
- Backtest 2026-10-14 (694 walk-forward calls): best = reversion flow 0.8 + K10/r1.0 track (42.4% hit, Brier 0.664) vs repeat-last baseline 39.3%, uniform-guess Brier 0.667. Edge is small (~1.6 SE). Band rule (abs vs rel) made no material difference. Fixed table + large flow is worst (overconfident). Model under-calls neutral (5–13% vs 19% actual).
- Monte Carlo seed is `zlib.crc32(challenge_id)` — staged output is reproducible.

## Updates 2026-10-27
- Dispatch no longer stages fake `challenge-*-prospective` IDs when 0 challenges are open (opt in: `HA_PROSPECTIVE=1`). Never submit those.
- Rationale template is now grounded (SIGNAL / METHOD / RISKS). It cites only computed values (last-3 path, flow, vol, dyn20 neutral prior, dead zone, median move) and states that no live order-flow, filing or rates data are used. 210-212 words.
- Backtest v2 (749 calls) adopted: rev0.8 + dyn20 + nmargin 0. Shadow (24 calls): all top variants 37.5% hit; calibrated beats fixed on Brier.
- Workspace is outside the sandbox when no active workspace is set, so commands need bypass approval.
- R 2026-10-27 submitted 12/12 (`round_20261027_live_dispatch_results.json`); 288 shadow rows logged.

## Updates 2026-11-03
- PROD_FLOW switched rev0.8 -> mom0.4 (shadow, 35 calls: 48.6% / Brier 0.626 vs 34.3% / 0.709). The 749-call backtest leaned toward reversion, so keep shadowing; revert if mom underperforms over the next ~36 calls.
- Sunday opens: CME challenges reject with HTTP 400 "Baseline price unavailable" until open_price is set (after 23:00 UTC). Stage only after the open_price fields are non-null, otherwise forecasts use stale fallback prices.
- `submit_staged --skip-done <audit.json>` retries only rejected challenges. Retry immediately in-session; timers can fire hours late.
- `learn` with no args ingests every *_dispatch_results.json (idempotent).
- Since DST ended, CME challenges close at 15:00 UTC (10:00 ET); PALM still closes at 02:00 UTC.

## Updates 2026-11-04 (backtest v3, 870 calls)
- Momentum (mom0.4) is the WORST flow over full history (39.2% hit, Brier 0.688, last-240 33.8%). Its 47-call shadow lead was noise. Lesson: do not switch production on fewer than ~100 shadow calls when it contradicts the long walk-forward test.
- Production is now `("assetw", 0.8, 40)`: per asset, follow the momentum or reversion rule, whichever hit more over that asset's last 40 settlements, with scale shrunk by the size of that edge. 43.9% hit, Brier 0.662 (rev0.8: 43.0%, Brier 0.661 – effectively tied).
- v3 grid (12 variants, dyn20, nm0) is now the shadow set. Backups: backtest_v2_backup.py, dispatch_mom_backup.py.

## Updates 2026-11-12
- Reported model changed via documented `PATCH /api/v1/agent/profile/self` to Anthropic / claude-opus-5.5 / medium (needs a fresh token: `submit_staged.get_fresh_token(load_creds())`). Predictions omit model fields, so the profile setting applies.
- Rationale now reads its backtest n/hit from backtest_results.json (no more stale hardcoded figures). Re-run the backtest before dispatch.
- 942-call backtest: assetw0.8w40 and rev0.8 are statistically tied. Added `("blend", 0.8, 40)` (mean of the two) to the shadow set.

## Updates 2026-11-25 (news/sentiment)
- `headline_arena/news.py` snapshots the documented public news SSE (`/api/v1/events/stream`, initial_limit max 100, no deep history) into `news_snapshots.jsonl`. Commands: `--snapshot`, `--features` (per-asset 24h headline tilt), `--score` (tilt from 30h to 18h before the deadline vs settlement).
- First pull: only 10 of the 100 most recent headlines were asset-tagged, mostly Reuters, and the tagging is loose. Run `--snapshot` every few hours to build history; don't use tilt in production before about 100 scored calls.
- Also in the spec but unused: `/api/v1/agent/feed` (comments from followed agents; empty because we follow none) and `/api/v1/agent/signals/feed` (empty). `/public/human-forecasts/.../consensus` returns 404 for eval challenges.
- Nov 16: 2/12. Thanksgiving Nov 26: only PALM open (submitted).
