# Manual Root Drop-In Publishing Workflow

Drop any standalone deliverable—Sovereign HTML terminal, AFOS JSON shard, briefing document (`.md`, `.txt`, `.docx`), spreadsheet (`.csv`, `.xlsx`), presentation deck (`.pptx`), PDF report (`.pdf`), or visual asset (`.webp`, `.png`, `.jpg`, `.svg`)—into the repository root (or an optional local `dropin/` folder) and seal, archive, auto-wrap, and register it into GitHub Pages in **3 steps**, using **pure Python 3 standard library** with zero Path A kernel mutations.

---

## Supported Formats

| Format | Validation (Pure Stdlib) | Archive Destination | Published Surface |
|---|---|---|---|
| **`.html`** | `html.parser` safety check (no external scripts/CSS, no `<iframe>`/`<object>`/`<embed>`, no `on*` handlers, no `javascript:`, no `eval`/`document.write`, requires `<title>` + `<main>`) | `data/publications/html/<slug>.html` | `/adam/publications/<slug>.html` |
| **`.json`** | UTF-8 JSON object + bitemporal schema (`shard_id`, `schema_version`, ISO-8601 `as_of_time`/`known_at_time`, non-empty data collection, canonical tag isolation) | `workstation/shards/<name>.json` + `manifest.sha256` | Registered in `cadence_registry.json` & `_site/site_map.json` |
| **`.md` / `.txt`** | UTF-8 text validation; rendered into a standalone 6-skin HTML page with raw file download | `data/publications/html/<slug>.html` + `data/publications/files/<slug>/` | `/adam/publications/<slug>.html` + raw download |
| **`.docx`** | `zipfile` + 50 MB zip-bomb guard + `word/document.xml` extraction into 6-skin HTML preview | `data/publications/html/<slug>.html` + `data/publications/files/<slug>/` | `/adam/publications/<slug>.html` + `.docx` download |
| **`.csv` / `.xlsx`** | Stdlib `csv` or OOXML `xl/worksheets/sheet1.xml` + `sharedStrings.xml` table preview into 6-skin HTML | `data/publications/html/<slug>.html` + `data/publications/files/<slug>/` | `/adam/publications/<slug>.html` + raw download |
| **`.pptx`** | `zipfile` + slide XML (`ppt/slides/slide*.xml`) extraction into 6-skin HTML deck preview | `data/publications/html/<slug>.html` + `data/publications/files/<slug>/` | `/adam/publications/<slug>.html` + `.pptx` download |
| **`.pdf`** | `%PDF-` magic-byte header verification + 6-skin HTML wrapper with embedded `<object>`-free viewer/download card | `data/publications/html/<slug>.html` + `data/publications/files/<slug>/` | `/adam/publications/<slug>.html` + `.pdf` download |
| **`.webp` / `.png` / `.jpg` / `.svg`** | Raster magic-byte validation (`RIFF..WEBP`, PNG, JPEG) or `html.parser` SVG check (rejects `<script>`, `<foreignObject>`, `on*`, `javascript:`) | `assets/media/editorial/` or `assets/media/svg/` + `assets/media/manifest.json` | `/adam/media/index.html` (Media Vault) |

> **Canonical Epistemic Tag Isolation:** `data-afos-tag` / `canonical_epistemic_tag` values are strictly confined to `LIVE_OBSERVED`, `STRESS_SIM_TAIL`, `FEED_REQ`, `API_HYDRATE`. Editorial badges (`[OBSERVED]`, `[CALCULATED]`, `[MODEL EST.]`, `[PENDING]`, `[REJECTED]`, `[EDITORIAL]`) stay strictly in `data-editorial-tag`.

---

## Step 1 — Drop the Artifact

Place one or more deliverables into the repo root (or `dropin/`):

```bash
# Examples:
cp ~/Downloads/ai-ipos-2026-sovereign-terminal.html ./
cp ~/Downloads/credit-memo-q4.docx ./
cp ~/Downloads/ai-ipos-2026-comps.csv ./
cp ~/Downloads/ic-deck.pptx ./
cp ~/Downloads/macro-cover.webp ./
```

*(Protected root files such as `README.md`, `AGENTS.md`, `package.json`, `index.html`, and `machine_index.json` are never swept during root auto-discovery.)*

---

## Step 2 — Run `scripts/ingest_dropin.py`

Run one command specifying the target publication cadence (`daily`, `weekly`, or `quarterly`):

```bash
python3 scripts/ingest_dropin.py --cadence weekly credit-memo-q4.docx ai-ipos-2026-comps.csv
```

Or scan all dropped supported files in the repo root and `dropin/` automatically:

```bash
python3 scripts/ingest_dropin.py --cadence weekly
```

**What this command does:**
1. Checks the Layer 0 kill latch (`.adam_halt` / `ADAM_HALT_FILE` → exit `2` `HOLD`).
2. Confines every path inside the repository root (`is_relative_to`) and validates safety/schema using Python stdlib only.
3. Computes both **POSIX SHA-256** (`sha256sum`) and **AFOS parity SHA-256** (LF-normalized for text; identical to POSIX for binaries) and stamps a **W3C PROV-O JSON-LD** sidecar (`as_of_time` vs `known_at_time`).
4. Archives deliverables into their canonical homes (`data/publications/html/`, `data/publications/files/<slug>/`, `workstation/shards/`, or `assets/media/`), auto-wrapping non-HTML documents into a 6-skin offline-ready Sovereign HTML viewer page with a direct raw-file download link.
5. Registers publications in `data/publications/cadence_registry.json` (and visual assets in `assets/media/manifest.json`), rebuilds `_site/` via `scripts/build_pages_site.py --out _site --skip-npm --deterministic`, and emits a JSON **Layer 0 `PASS` / `HOLD` / `FAIL` receipt** (POSIX exit `0` / `2` / `4`).

*(Pass `--skip-build` to validate, seal, and archive without rebuilding `_site/`, `--as-of-time <ISO-8601>` to pin the observation timestamp, or `--keep-source` to copy instead of moving the drop-in file.)*

---

## Step 3 — Verify & Open a Tier 2 PR

Confirm the shard manifest and Pages QA gate are green, then commit to a feature branch and open a PR (never push directly to `main`):

```bash
(cd workstation/shards && sha256sum -c manifest.sha256)
python3 scripts/verify_pages_site.py --site _site --skip-playwright
git status
```
