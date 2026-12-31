<p align="center">
  <img src="assets/media/editorial/adam-hero-v30-3.webp" alt="ADAM OS v30.3 Sovereign Institutional Architecture" width="100%" />
</p>

<div align="center">
  <a href="https://adamvangrover.github.io/adam/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/media/svg/adam-mark-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="assets/media/svg/adam-mark-light.svg">
      <img alt="//A: ADAM OS v30.3" src="assets/media/svg/adam-mark-dark.svg" width="320">
    </picture>
  </a>
  <h3>Autonomous Deterministic Alpha Matrix (AFOS v30.3)</h3>
  <p><em>Local-first, neuro-symbolic financial operating system for institutional credit underwriting, macro risk surveillance, and offline-capable sovereign publishing.</em></p>
</div>

<div align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-C8A24A.svg" alt="License: MIT"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12+-38BDF8.svg" alt="Python 3.12+"></a>
  <a href="rust/Cargo.toml"><img src="https://img.shields.io/badge/Rust-PDIL_Kernel-F59E0B.svg" alt="Rust PDIL Kernel"></a>
  <a href="CONSTITUTION.md"><img src="https://img.shields.io/badge/Architecture-v30.3-10B981.svg" alt="Architecture v30.3"></a>
  <a href="https://adamvangrover.github.io/adam/"><img src="https://img.shields.io/badge/Live_Pages-GitHub_Pages-C8A24A.svg" alt="Live GitHub Pages"></a>
</div>

---

> **Doctrine: Safety Over Reward.** LLMs extract, classify, and narrate; deterministic **PDIL** kernels (`rust/adam_core/` + versioned JSONLogic) compute and gate every ratio, covenant, rating, and waterfall. Any Layer 0 violation is a hard abort (`exit 4`).

## Live Institutional Surfaces (Zero Backend Required)

| Surface | Live URL | Purpose |
|---|---|---|
| **Unified Launchpad** | [adamvangrover.github.io/adam/](https://adamvangrover.github.io/adam/) | Live FRED macro tape, 122-issuer coverage gateway, 6-skin switcher, `⌘K` search |
| **AI IPOs 2026 Sovereign Terminal** | [/adam/publications/ai-ipos-2026-sovereign-terminal.html](https://adamvangrover.github.io/adam/publications/ai-ipos-2026-sovereign-terminal.html) | Standalone offline terminal: 9 listed IPOs + L0–L5 stack, Silicon Lineage, Power vs. AI Load, Circular Credit Loop |
| **AFOS Offline Workstation Suite** | [/adam/workstation/](https://adamvangrover.github.io/adam/workstation/) | Air-gapped PWA & single-file HTML terminals (`full`, `airgap`, `credit`, `portfolio`, `publishing`, `slm`) |
| **Publications Newsroom** | [/adam/publications.html](https://adamvangrover.github.io/adam/publications.html) | Daily, Weekly, and Quarterly institutional briefings, credit memos, and multi-format downloads |
| **Media & Visual Asset Vault** | [/adam/media/](https://adamvangrover.github.io/adam/media/) | Curated `.webp` editorial covers, native SVGs, and 1-click HTML/Markdown embed snippets |
| **Fortress & Hunt · Market Mayhem · Daily** | [/adam/fortress-hunt/](https://adamvangrover.github.io/adam/fortress-hunt/) · [/adam/market-mayhem/](https://adamvangrover.github.io/adam/market-mayhem/) · [/adam/daily/](https://adamvangrover.github.io/adam/daily/) | Sovereign credit desk, macro broadsheet, and automated daily market/DC pulse |

---

## Architecture in 30 Seconds

<p align="center">
  <img src="assets/media/svg/adam-architecture-v30-3.svg" alt="ADAM OS v30.3 Dual-Process Neuro-Symbolic Architecture" width="100%" />
</p>

- **Path A / Path B Firewall:** Production code (`src/adam/`, `rust/adam_core/`, `core/`, `config/`, `schemas/`) never imports experimental research (`lab/`, `research/`). Enforced by AST CI gate ([`tests/unit/test_architecture_boundaries.py`](tests/unit/test_architecture_boundaries.py)).
- **System 1 vs. System 2:** Stateless async telemetry (`NeuralMesh`) detects drift at sub-second latency; stateful reasoning DAGs (`TemplateAgentV30`) run through the 4-hook harness (`h_ctx`, `h_ctrl`, `h_act`, `h_ver`) and emit W3C PROV-O `provenance_trace`.
- **Multiplicative Safety Gate:** $C_{\text{eff}} = G_0 \times (0.45A + 0.35E + 0.20U)$. Layer 1 score can never override a Layer 0 `FAIL` (`exit 4`) or `HOLD` (`exit 2`, including `.adam_halt` kill latch).

<p align="center">
  <img src="assets/media/editorial/adam-6skin-showcase.webp" alt="ADAM OS 6-Skin Institutional Material System" width="88%" />
</p>

---

## Quickstart

```bash
# 1. Layer 0 preflight: kill latch, lockfiles (uv/Cargo/pnpm), canonical tree & manifest parity
bash scripts/boot_sec_check.sh

# 2. Install Python 3.12 workspace + build Rust PDIL kernel
uv sync

# 3. Run the deterministic vertical slice (expect exit 2 HOLD on unsealed Tier 2 fixture)
uv run adam slice --json

# 4. Run unit, regression, and Pages QA verification
.venv/bin/python -m pytest tests/unit/test_architecture_boundaries.py tests/regression/test_ci_release_gates.py -q
```

---

## Drop-In Publishing Workflow (Humans & Agents)

Drop any standalone `.html` terminal, `.json` shard, `.md`/`.txt`/`.docx` brief, `.pdf`, `.xlsx`/`.csv` model, `.pptx` deck, or editorial image into the repo root (or `dropin/`) and run one command:

```bash
python3 scripts/ingest_dropin.py --cadence weekly <file>
```

This validates HTML safety (stdlib `HTMLParser`) or JSON schema, computes **POSIX + AFOS parity SHA-256**, stamps **W3C PROV-O JSON-LD** (`as_of_time` vs `known_at_time`), archives into `data/publications/`, `workstation/shards/`, or `assets/media/`, updates `_site/site_map.json` under `daily` / `weekly` / `quarterly`, and emits a Layer 0 `PASS` / `HOLD` / `FAIL` receipt. Full guide: [`docs/how-to/dropin-publishing.md`](docs/how-to/dropin-publishing.md).

---

## Documentation & Agent Boot Chain

| Audience | Start Here |
|---|---|
| **AI Coding Agents & MCP Clients** | [`LLM_README.md`](LLM_README.md) → [`AGENTS.md`](AGENTS.md) → [`CONSTITUTION.md`](CONSTITUTION.md) → [`AGENT_CATALOG.md`](AGENT_CATALOG.md) · Machine index: [`llms.txt`](llms.txt), [`adam.manifest.json`](adam.manifest.json), [`machine_index.json`](machine_index.json) |
| **Deep System Reference & History** | [`docs/OVERVIEW.md`](docs/OVERVIEW.md) (full legacy reference), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/PROVENANCE.md`](docs/PROVENANCE.md), [`docs/DEPRECATIONS.md`](docs/DEPRECATIONS.md) |
| **Operations & Security** | [`docs/AGENTS_KNOWLEDGE_BASE.md`](docs/AGENTS_KNOWLEDGE_BASE.md), [`docs/setup_guide.md`](docs/setup_guide.md), [`SECURITY.md`](SECURITY.md) |
