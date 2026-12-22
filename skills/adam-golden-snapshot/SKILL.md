---
name: adam-golden-snapshot

description: >
  Captures, reconciles, and cryptographically seals bitemporal point-in-time
  golden market snapshots (schema_version: afos-bitemporal-v1.0) across equity,
  rates, credit, FX, commodities, crypto, and catalyst feeds. Enforces a
  closed-loop capture -> operator feedback -> Pass-2 settlement firewall ->
  assurance-gated seal workflow with exact SHA-256 parity between the browser
  workbench and Python CLI. Trigger whenever capturing point-in-time market
  baselines, reconciling lagged/intraday feeds (FRED H.15, T+1/T+3 settlement),
  applying operator loop bundles, or sealing immutable market evidence packs.

allowed-tools:
  - web.search
  - python
---

# ADAM Golden Snapshot (`afos-bitemporal-v1.0`)

## Mission

`adam-golden-snapshot` maintains an immutable, bitemporal point-in-time market
record across seven asset classes:

- `equity`
- `rates`
- `credit`
- `fx`
- `commodities`
- `crypto`
- `catalyst`

Every observation carries **two independent timestamps**:

- `ts_event` — when the market print, release, or catalyst actually occurred (valid time).
- `ts_recv` — when ADAM observed and ingested the value (transaction / system time, UTC ISO-8601).

Pass-1 raw archives (`snapshots/<snapshot_id>/v1/`) are **strictly immutable**.
All operator corrections and lagged-feed reconciliations land as new revisions
(`snapshots/<snapshot_id>/v{N}/`, `N >= 2`) verified by the Layer 0 assurance
gate (`evals/runner/eval_assurance_gate.py`).

---

## Invocation Modes

### 1. `CAPTURE_PASS1`

Captures an initial point-in-time snapshot from public market feeds (FRED,
Stooq/yfinance, Coinbase/CoinGecko, RSS catalysts) or deterministic CI fixtures.

- Entry point: `scripts/capture_golden_snapshot.py`
- Output directory: `snapshots/<snapshot_id>/v1/`
- Artifacts written: `snapshot.jsonl`, `manifest.sha256`
- Rules:
  - Tags each record with its exact `ts_event`, `ts_recv`, and Pass-1 `settlement` tag.
  - Lagged or intraday prints MUST carry a quarantined settlement tag rather than `FINAL`.
  - Refuses to overwrite an existing `v1/` archive.
  - CI runs in `--fixture` / `--dry-run` mode only; live network capture requires explicit `--live`.

### 2. `OPERATOR_LOOP`

Interactive human-in-the-loop review and annotation in the standalone browser
workbench (`showcase/adam_golden_snapshot_showcase.html`).

- Load any `afos-bitemporal-v1.0` NDJSON payload via `loadJsonlPayload()`.
- Use the **06 // LLM HARNESS** panel to record structured feedback tagged as:
  - `THESIS` — macro or cross-asset regime interpretation.
  - `DATA_FIX` — price, yield, spread, or timestamp correction for a specific `symbol`.
  - `SIGNAL_CONFIRM` — operator confirmation of an observed market signal or catalyst.
- Apply inline record patches or paste single-line JSONL patches via **Ingest LLM Patch** (`mergePatchLines()`), upserting on `symbol` with visual diff highlighting.
- Export the session state via **Export Loop Bundle** (`adam-loop-bundle-v{N}.json`) or copy the structured LLM prompt via **Copy Prompt Bundle**.

### 3. `RECONCILE_PASS2`

Ingests an exported `adam-loop-bundle-v{N}.json` and produces the next immutable
revision (`snapshots/<snapshot_id>/v{N}/`, `N >= 2`).

- Entry point: `scripts/apply_loop_bundle.py`
- Actions:
  1. Validates every header and market feed record against `schemas/afos_bitemporal_v1.0.schema.json`.
  2. Enforces the Pass-2 Settlement Firewall (see below).
  3. Writes the updated canonical `snapshot.jsonl` and `manifest.sha256` to `snapshots/<snapshot_id>/v{N}/`.
  4. Prints a fenced single-line JSONL patch block (` ```jsonl ... ``` `) for pasting back into the UI's **Ingest LLM Patch** panel.

### 4. `PUBLISH_SEAL`

Performs final fail-closed cryptographic sealing and Layer 0 verification by
reusing `evals/runner/eval_assurance_gate.py`:

- Calls `verify_manifest_digests()` to verify `manifest.sha256` against on-disk bytes.
- Calls `check_no_simulated_tags()` to hard-abort (`exit 4`) if `[Simulated` appears in any artifact.
- Rejects sealing if any record still carries a quarantined settlement tag.
- Never duplicates seal logic outside `evals/runner/eval_assurance_gate.py`.

---

## Bitemporal NDJSON Record Schema (`afos-bitemporal-v1.0`)

Single source of truth: `schemas/afos_bitemporal_v1.0.schema.json`.

An NDJSON snapshot consists of:

1. **Line 1 — Header Record** (`record_type: "header"`):
   - Required keys: `record_type`, `schema_version` (`"afos-bitemporal-v1.0"`), `snapshot_id`, `revision`, `mode`, `ts_recv`.
   - Optional keys: `pass_stage`, `parent_revision`, `parent_sha256`, `operator`, `notes`, `provenance`.

2. **Lines 2..N — Market Feed & Catalyst Records**:
   - Required keys:
     - `symbol` (string, unique upsert key within a snapshot)
     - `asset_class` (enum: `equity`, `rates`, `credit`, `fx`, `commodities`, `crypto`, `catalyst`)
     - `value` (number or string)
     - `ts_event` (ISO-8601 date or UTC datetime — valid time)
     - `ts_recv` (ISO-8601 UTC datetime — observation time)
     - `settlement` (enum: `FINAL`, `PASS2_FINAL`, `INTRADAY_PENDING_H15`, `LAG_FRED_H15`, `LAG_FRED_T3`, `SETTLED_T1`, `STALE_T1`, `STALE_T2`)
     - `source` (non-empty provenance string, e.g., `FRED:DGS10`, `STOOQ:SPY.US`, `COINBASE:BTC-USD`, `RSS:FED`)

---

## Pass-2 Settlement Firewall Rules

### Quarantined Settlement Tags

Records carrying any of the following tags are **quarantined** from final sealing
until reconciled in Pass-2:

| Tag | Meaning |
|---|---|
| `INTRADAY_PENDING_H15` | Intraday Treasury/rates print awaiting Federal Reserve H.15 release |
| `LAG_FRED_H15` | FRED H.15 series lagged relative to snapshot cutoff |
| `LAG_FRED_T3` | FRED credit/macro series with T+3 publication lag |
| `SETTLED_T1` | T+1 settled close pending Pass-2 confirmation |
| `STALE_T1` | Prior-session close (T-1) carried forward |
| `STALE_T2` | Two-session stale observation (T-2) |

### Immutability & Promotion Invariants

1. **No Pass-1 Overwrites:** Any attempt to write into `snapshots/<snapshot_id>/v1/` (or any existing revision directory) is hard-rejected.
2. **Revision-Only Promotion:** Reconciled records transition from a quarantined tag to `PASS2_FINAL` or `FINAL` **only** in a new revision directory `snapshots/<snapshot_id>/v{N}/` (`N >= 2`), preserving the prior `ts_recv` in `supersedes_ts_recv` when applicable.
3. **Fail-Closed Seal Gate:** `PUBLISH_SEAL` aborts if any quarantined tag remains in the target revision or if `evals/runner/eval_assurance_gate.py` (`verify_manifest_digests`, `check_no_simulated_tags`) fails.

---

## Canonical SHA-256 Parity Contract

Both the browser Provenance Seal panel and Python scripts compute the exact same
SHA-256 hex digest over the canonicalized NDJSON text:

1. Normalize line endings: replace `\r\n` and `\r` with `\n`.
2. Trim leading and trailing whitespace (no trailing newline).
3. Encode as UTF-8 bytes and compute SHA-256 lowercase hex digest:
   - **Browser:** `crypto.subtle.digest("SHA-256", new TextEncoder().encode(text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim()))`
   - **Python:** `hashlib.sha256(text.replace("\r\n", "\n").replace("\r", "\n").strip().encode("utf-8")).hexdigest()`

On-disk `snapshot.jsonl` files are written using this exact canonical string so
`manifest.sha256` matches both `sha256sum` / `verify_manifest_digests()` and the
browser Provenance Seal panel byte-for-byte.

---

## Artifacts & Entry Points

- Schema: `schemas/afos_bitemporal_v1.0.schema.json`
- Capture (Pass-1): `scripts/capture_golden_snapshot.py`
- Reconcile & Seal (Pass-2): `scripts/apply_loop_bundle.py`
- Browser Workbench: `showcase/adam_golden_snapshot_showcase.html`
- Assurance Gate: `evals/runner/eval_assurance_gate.py`
- Parity & Firewall Tests: `tests/unit/test_golden_snapshot_parity.py`
