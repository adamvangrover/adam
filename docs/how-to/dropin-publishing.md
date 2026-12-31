# Manual Root Drop-In Publishing Workflow

Drop any standalone Sovereign HTML terminal (`.html`) or institutional coverage shard (`.json`) into the repository root (or an optional local `dropin/` folder) and seal, archive, and register it into GitHub Pages in **3 steps**—with zero Path A kernel mutations and zero external dependencies.

---

## Step 1 — Drop the Artifact

Place your standalone `.html` terminal snapshot or `.json` shard into the repo root (or `dropin/`):

```bash
# Example A: drop a standalone HTML terminal snapshot
cp ~/Downloads/ai-ipos-2026-sovereign-terminal.html ./

# Example B: drop a fresh JSON coverage shard
cp ~/Downloads/ai_ipos_2026.json ./
```

**Safety & Epistemic Rules (enforced automatically):**
- HTML files must be self-contained (zero external `<script src="http...">`, zero external stylesheets, zero `<iframe>`/`<object>`/`<embed>`, zero inline `on*` handlers, zero `javascript:` URIs, zero `eval(`/`new Function(`/`document.write(`) and include `<title>` and `<main>`.
- JSON shards must be valid UTF-8 objects containing `shard_id`, `schema_version`, ISO-8601 `as_of_time` and `known_at_time`, and at least one non-empty data collection (`listed_2026`, `issuers`, `items`, `records`, `pipeline_2027`, or `stack_benchmarks`).
- Canonical `data-afos-tag` / `canonical_epistemic_tag` values are strictly confined to `LIVE_OBSERVED`, `STRESS_SIM_TAIL`, `FEED_REQ`, `API_HYDRATE`; editorial labels (`[OBSERVED]`, `[CALCULATED]`, `[MODEL EST.]`, `[PENDING]`, `[REJECTED]`) stay strictly in `data-editorial-tag`.

---

## Step 2 — Run `scripts/ingest_dropin.py`

Run one command specifying the target publication cadence (`daily`, `weekly`, or `quarterly`):

```bash
python3 scripts/ingest_dropin.py --cadence weekly ai-ipos-2026-sovereign-terminal.html
```

Or scan all dropped `.html` / `.json` files in the repo root and `dropin/` automatically:

```bash
python3 scripts/ingest_dropin.py --cadence weekly
```

**What this command does:**
1. Checks the Layer 0 kill latch (`.adam_halt` / `ADAM_HALT_FILE` → exit `2` `HOLD`).
2. Confines every path inside the repository root (`is_relative_to`) and validates HTML safety via Python stdlib `html.parser` (no regex stripping) or JSON shard schema.
3. Computes both **POSIX SHA-256** (`sha256sum`) and **AFOS parity SHA-256** (LF-normalized, stripped) and stamps a **W3C PROV-O JSON-LD** sidecar (`as_of_time` vs `known_at_time`).
4. Archives `.json` shards into `workstation/shards/<name>.json` (updating `workstation/shards/manifest.sha256`) or `.html` terminals into `data/publications/html/<slug>.html` (published at `/adam/publications/<slug>.html`), registering the item in `data/publications/cadence_registry.json`.
5. Rebuilds `_site/` via `scripts/build_pages_site.py --out _site --skip-npm --deterministic` so `_site/site_map.json` reflects the updated cadence links, and prints a JSON **Layer 0 `PASS` / `HOLD` / `FAIL` receipt** (POSIX exit `0` / `2` / `4`).

*(Pass `--skip-build` if you want to validate, seal, and archive before rebuilding `_site/` separately, or `--keep-source` to copy instead of moving the drop-in file.)*

---

## Step 3 — Verify & Open a Tier 2 PR

Confirm the Pages QA gate and shard manifest are green, then commit to a feature branch and open a PR (never push directly to `main`):

```bash
(cd workstation/shards && sha256sum -c manifest.sha256)
python3 scripts/verify_pages_site.py --site _site --skip-playwright
git status
```
