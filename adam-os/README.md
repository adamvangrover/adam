# Adam OS

This is the Core Ontology & Schema for Adam Financial Operating System v1.0 (`@adam/core` TypeScript graph types in `src/`), and the unified **ADAM OS Distribution Umbrella** (`manifest.yaml`, CLI wrappers, MCP, SDK, training harness, trading benchmarks, Streamlit explorer, and interactive navigator).

It acts as the single entry point bundling every ADAM runtime surface without moving legacy code.

## Quick Install (Slices A–I)

```bash
# Linux / macOS
./adam-os/install.sh --slices A,B,F,I

# Windows (PowerShell)
./adam-os/install.ps1 -Slices A,B,F,I
```

Slices mirror [`docs/setup_guide.md`](../docs/setup_guide.md):
`A` Static showcase · `B` Orchestrator/evals · `C` `credit_sentinel` · `D` System 1 swarm · `E` Rust kernels · `F` Frontend (React/Streamlit/IDE) · `G` Docker full stack · `H` Custom bundles · `I` MCP servers.

## Operator Surface Registry (`adam-os/manifest.yaml`)

| Surface | Type | One-Line Run Command |
|---|---|---|
| Control Plane CLI | `cli` | `adam --help` / `adam doctor` / `adam list` |
| Trusted Manifest Check | `cli` | `adam verify` |
| Flask Web API | `cli` | `adam serve` |
| Cartridge MCP Server | `mcp` | `adam mcp --server cartridge` |
| Core FastMCP Server | `mcp` | `adam mcp --server core` |
| Legacy MCP Server | `mcp` | `adam mcp --server legacy` |
| Jules Python SDK | `sdk` | `from src.jules import JulesAgent, JulesEngine, JulesConfig, JulesMemoryManager, JulesToolRegistry` |
| Jules Web IDE (5-skin) | `ide` | `adam ide` |
| Zero-Build v31.1 Portal | `terminal` | `python3 -m http.server 8080 --bind 127.0.0.1` → `/adam_os_v31_1_portal.html` |
| Repo & Surface Navigator | `terminal` | `python3 -m http.server 8080 --bind 127.0.0.1` → `/adam-os/navigator.html` |
| Analytical OS (React) | `react-app` | `cd analytical-os-template && npm ci && npm run dev` |
| Studio Review Console | `react-app` | `node apps/studio/scripts/serve.mjs` |
| Streamlit Cartridge Explorer | `streamlit` | `adam streamlit --app explorer` |
| Streamlit Valuation App | `streamlit` | `adam streamlit --app valuation` |
| Streamlit Agent Frontend | `streamlit` | `adam streamlit --app frontend` |
| Training & Red-Team Harness | `harness` | `adam harness --suite smoke` |
| Trading & Market-Making Bench | `eval` | `adam benchmark` |
| Report Corpus Miner | `harness` | `adam mine-reports` |
| Routing Accuracy Eval | `eval` | `adam eval` |
| Deterministic Pages Build | `cli` | `adam build-site --deterministic --verify-hash` |
| Self-Contained Docker Bundle | `cli` | `adam bundle --profile frontend-os` |

## Safety Gates

Every `adam` CLI command and harness run honors the Layer 0 kill latch (`$ADAM_HALT_FILE` or `.adam_halt`, exit `2`) and `config/trusted_manifest.json` integrity verification (`adam verify`, exit `4` on drift).
