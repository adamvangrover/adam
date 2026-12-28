# Provenance Convention

One page. Applies to agent outputs, config values and data files.

## 1. Agent outputs — `provenance_trace`

`AgentOutput.provenance_trace: List[ProvenanceHeader]` (`core/schemas/agent_schema.py`).

| Field (`src/pdil/models.py::ProvenanceHeader`) | PROV-O | Meaning |
|---|---|---|
| `source_data_object` | `hadPrimarySource` | URI/path of the data the output came from. Required for grounding. |
| `derivation_path` | `wasDerivedFrom` | How the answer was reached (e.g. `TemplateAgentV30.analyze`). |
| `content_hash` | `value` | SHA-256 of the canonical JSON payload. |
| `jsonLogic_version` | — | Version of the rule set applied. |
| `git_commit_hash`, `timestamp` | `wasGeneratedBy`, `generatedAtTime` | Code version and time. |
| `confidence_score` | — | Conviction, 0.0–1.0. |

Rules:

- Empty list (the default) means **ungrounded**. `AgentOutput.check_grounding()` is True only when the list
  is non-empty and every header has a `source_data_object`.
- Build headers with `src/pdil/models.py::build_provenance_header(data, ...)`; it computes `content_hash`.
- A material decision (rating, sizing, capital, trade) with an empty trace must not run autonomously.
- One header per source. A single header or dict passed in is wrapped into a list.

## 2. Values — `source` or `_estimated: true`

Every hand-entered value in `config/` or `data/` is either sourced or flagged:

```yaml
AAPL:
  sector: Technology
  rating: AA+
  source: "S&P issuer rating, 2026-06"   # where the values come from

HYG:
  sector: Credit
  rating: BB
  _estimated: true                       # hand-picked proxy, not sourced data
```

- Code that fabricates a default at runtime sets `_estimated: True` on the produced dict.
- Missing data is skipped and logged, not filled with an unflagged default
  (e.g. `MetaOrchestrator._positions_from_allocation` lists them in `_skipped_symbols`).
- This is a convention, not a lint rule. Reviewers check it.

### 2a. Synthetic scenario path (publication backfill)

`data/scenarios/2026H2_path.json` is a **synthetic** daily path (business days 2026-04-01 → 2026-11-24)
for S&P 500, Nasdaq 100, UST 2Y/10Y, VIX, HY OAS, Brent, gold, DXY and Bitcoin. It is not market data.

- Built by `scripts/publications/build_scenario_path.py` from `config/scenarios/2026H2_path.yaml`
  (seeded `random.Random(seed)` Brownian bridge; rerunning reproduces the file byte-for-byte).
- Pinned to the levels quoted in the committed `newsletters/market_mayhem_2026*.md` narratives (e.g.
  S&P 500 7,592.40 and UST 10Y 5.102% on 2026-11-12), so backfilled editions agree with them. Those
  narratives are themselves unverified; their anchors are not treated as real prices.
- The file and every record derived from it carry `_estimated: true`; rendered pages show
  "Illustrative scenario — not investment advice". Editions never attribute quotes to real people and
  never describe events that are not in the path.
- Price targets (`showcase/data/publications/price_targets_latest.json`) are computed by
  `core/engine/valuation_utils.py` from the illustrative inputs in `config/valuation/coverage_2026.yaml`
  (also `_estimated: true`) with the path's 10Y as the risk-free rate.

### 2b. Observed market path (default publication source)

`data/observed/2026H2_observed.json` holds **published daily closes** for the same ten series, on the S&P 500
trading days 2025-12-01 → latest print. It has the same shape as the synthetic path and `_estimated: false`.

- Built by `scripts/publications/build_observed_path.py` from `config/observed/2026H2_observed.yaml`: FRED
  (`SP500`, `DGS10`, `DGS2`, `VIXCLS`, `BAMLH0A0HYM2` x100 → bp, `DCOILBRENTEU`, `CBBTCUSD`) and Yahoo
  Finance chart closes (`^NDX`, `GC=F`, `DX-Y.NYB`). Each series records its source URL, last observation
  date and `filled` (calendar days carried forward from the previous print); the provenance header records
  the fetch time and a SHA-256 of `dates` + `series`. Rerunning refetches, so the file is committed and
  tests never call the network.
- `config/publications.yaml` → `default_source: observed` selects it; `backfill_editions.py --source
  synthetic` rebuilds from §2a instead. With the observed source, snapshot levels drop `_estimated` and cite
  the file; calls, scenarios, risks and price targets are rule/assumption outputs and keep `_estimated: true`,
  so every edition still shows the illustrative label.
- Agents read it through `core/market_data/observed_path.py`: a ticker maps to a series via `symbols`
  (same instrument) or `proxies` (e.g. SPY → S&P 500 index). `MarketRegimeAgent` falls back to it when
  `yfinance` is missing or returns nothing. Its result carries `data_source`, `provenance` (source URL,
  fetch time, hash, `as_of` = last analyzed row, `latest_provider_observation`, `proxy`) and
  `close_only: true`; a proxy result is `_estimated: true` (`allow_proxy: false` returns an error instead).

### 2c. `Observation` — one record per value (`src/adam/core/observation.py`)

Every price, rate, fill, quote, estimate, forecast or synthetic value can be expressed as one immutable
`Observation`: `instrument_id`, `field`, `kind` (`executed`, `quoted`, `observed`, `reported`, `scraped`,
`derived`, `estimated`, `synthetic`, `forecast`, `proxy`), `unit`, `currency`, `adjustment_basis`, a value
(`Decimal`, forecast `quantiles` or `samples_ref`, or `missing=True`), a `SourceRef` and `TimeAxes`.

- **Time axes:** `valid_time`/`valid_to`, `event_time`, `first_tradable_time`, `publication_time` with
  `publication_basis` (`source`, `upper_bound` = fetch time, `inferred`), `reported_time`, `retrieval_time`,
  `recorded_time`, `committed_time`/`commit_sha`, `vintage`, `issued_time`/`horizon`, `model_cutoff`. All are
  timezone-aware; publication ≤ retrieval ≤ recorded.
- **Evidence class** (ADR-003, capsule Invariant 5) is computed, not claimed. `executed`/`quoted`/`observed`/
  `reported` are `OBSERVED` only with an `https://` upstream `canonical_uri`, `artifact_sha256`, retrieval
  time and a non-inferred publication time; otherwise `PENDING` (so own fills and manual quotes stay
  `PENDING` until matched to a hashed broker confirm). `derived` is `CALCULATED` with a `formula` and
  `input_refs`. Everything else is at most `MODEL_EST` until the calibration registry can certify
  `SYNTHETIC_CALIBRATED`. A caller may claim the computed class or a lower one (`MODEL_EST`,
  `STATIC_FIXTURE`, `PENDING`, `REJECTED`); a higher claim is a validation error. `storage_uri` (ADAM's copy,
  e.g. a Release asset) never counts as evidence. `legacy_label_class()` maps `[VERIFIED]`, `[CONTESTED]`,
  `UNVERIFIED`, ... without ever raising the computed class.
- **`observation_id`** hashes instrument, field, valid time(s), kind, source, vintage, issue time, horizon,
  canonical value (`100` = `100.0`; `NaN`/`Inf` rejected), unit, currency, adjustment basis and, for a
  correction, `supersedes`. Re-ingesting the same
  value gives the same id; fetch/record times are not part of it.
- `to_envelope(as_of=...)` returns the EvidenceEnvelope v2 mapping that `adam slice` gates; with the report
  date it fills `lag_business_days`, which the freshness gate reads.
- `src/adam/core/adapters/observation_snapshots.py` converts §2b (`kind=observed`, `publication_basis=
  upper_bound`; carried-forward or possibly carried-forward rows, including the first row of a series with fills, are
  `PENDING` with a flag) and §2a
  (`kind=synthetic`, `MODEL_EST`). Because the publication time of §2b rows is the fetch time, a
  point-in-time backtest only sees them from that date; real release times arrive with the FRED/ALFRED
  connector.

### 2d. `ObservationStore` — append-only, "as known at" lookups (`src/adam/core/observation_store.py`)

- **Append-only and hash-chained.** Each row is a `core.provenance.ledger.ProvenanceRecord` linked to the
  previous one; `verify()` reports edited, deleted, reordered or truncated rows, and `head` is the hash to pin
  in a publication's provenance. Backends: JSONL (`ObservationStore.open("x.jsonl")`) and SQLite
  (`.sqlite`/`.db`), with the same query engine and tests. One writer per file.
- **Idempotent.** A row whose `observation_id` is already stored is skipped, so connectors can rerun.
- **Corrections** are new rows naming `supersedes` (same instrument and field). The superseded row is hidden
  only once the correction is known; a `REJECTED` correction retracts its target. History keeps every row.
- **`as_of(instrument, field, valid_at, known_at, axis=...)`** returns the latest row with
  `valid_time <= valid_at` known at `known_at`. `axis="publication"` (backtests) uses `publication_time`
  (`issued_time` for forecasts), hides rows with no publication time, and hides `inferred` publication times
  unless `allow_inferred=True`. `axis="system"` (audit/replay) uses `recorded_time`. Later vintages win once
  published. `series()` gives one row per `valid_time`; `kinds=` filters by value kind.

### 2e. Daily rates (`scripts/ingest_fred_rates.py`)

`.github/workflows/fred-daily-rates.yml` runs it at 23:30 UTC on weekdays and commits new rows of
`state/observations.jsonl` to `main`.

- **Series:** SOFR (`SOFR_SPOT_PCT`), HY OAS (`US_HY_OAS`) and the 10-year yield (`US_10Y_YIELD`), all in percent. Add others
  in `config/market_rates/fred_daily.yaml`.
- **Timing:** FRED posts SOFR and HY OAS the next morning, so each run gets the prior day's. DGS10 is usually same-day.
- **Revisions:** each run rechecks 45 days. A changed value is a new row that names the row it `supersedes`. Both stay in the
  file, and `as_of()` returns whichever was known at the time you ask about.
- **Missed runs:** the next run fills the gap. If any series fails, nothing is written.
- **Conflicts:** rows are hash-chained. If your branch also adds rows, take `main`'s file and rerun your command.

## 3. Ledgers

- Immutable decision events: `core/governance/` (hash-chained ledger).
- Bitemporal schema for storage backends: `data/schemas/unified_ledger_bitemporal.sql`.
- Value observations with publication/system `as_of`: `src/adam/core/observation_store.py` (§2d).
- PROV-O corroboration across disjoint sources: `core/engine/prov_o_consensus.py`.
