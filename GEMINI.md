# GEMINI.md

## 1. Canonical Boot Chain & Precedence
- **Read First:** Before editing, ingest `REPO_MAP.md`, `AGENTS.md`, `CONSTITUTION.md`, and `LLM_README.md`.
- **Conflict Resolution:** `AGENTS.md` is authoritative for agent contracts, state schemas, and Invariants A–J. If docs disagree with source code, source code wins—update the doc in the same PR.

## 2. Model Routing & Multi-Agent Architecture
- **Orchestrator / Planner (`gemini-4-neon` at `high`):** Map dependencies across `core/`, `src/pdil/`, and `rust_ext/`. Note that `MetaOrchestrator` defaults to `gemini-4-neon` (configured in `config/llm_routing.yaml`) and enforces SR 11-7 `BLOCKED_MODELS` at startup.
- **Executors (`gemini-4-hydrogen`):** Implement scoped modules, unit tests, and regression seams.
- **Swarm & Cross-Agent Rules:** Never instantiate one agent directly inside another. Route cross-domain calls back through `MetaOrchestrator` via `AgentOutput.metadata` (`next_step` + `query`). Use `/swarm` only on independent slices (e.g., separate agents under `core/agents/` or isolated showcase dashboards).

## 3. Core Architectural Invariants & Constraints
- **Stack:** Python 3.12 (`uv` workspace), Rust (`adam-core/`, `rust_ext/`, `core/rust_pricing/`), Pydantic v2, LangGraph, JSONLogic/YAML (`assets/`, `config/`), and static HTML/React/Three.js (`showcase/`, `services/webapp/`).
- **Invariant A (Zero LLM Math):** LLMs only parse text and orchestrate. All financial math (PD, LGD, VaR, DCF, Monte Carlo) must execute in deterministic Python or Rust engines (`core/credit_sentinel/`, `rust_ext/`, `core/rust_pricing/`).
- **PDIL & Provenance:** Route unstructured System 1 telemetry through `core/zero_trust/` and the Probabilistic-to-Deterministic Integration Layer (`src/pdil/` / `rust/adam_core/src/pdil_gate.rs`). Every `AgentOutput` must carry a valid W3C PROV-O `provenance_trace`.
- **Isolation Rules:**
  - Never import UI libraries (`streamlit`, `react`) inside `core/` or `adam_*/`.
  - Never import from `archive/snapshots/` or `research/` into production `core/`.
  - Mark any placeholder/hand-picked config values with `_estimated: true`.

## 4. Verification & Testing Loop
- **Environment:** Use `.venv/bin/python` (managed via `uv`). Avoid blind `uv sync` on `requirements/base.txt` if optional extras conflict; install slice dependencies selectively.
- **Mandatory Checks before Completion:**
  1. **Linting:** `.venv/bin/ruff check <changed_files>`
  2. **Unit & Regression Tests:** `.venv/bin/python -m pytest tests/unit tests/regression -q`
  3. **Routing & Entity Evals:** `.venv/bin/python tests/evals/run_accuracy.py` (must pass accuracy floors)
  4. **Rust Slices (if touched):** `cargo test --manifest-path adam-core/Cargo.toml`
- **Self-Correction:** If any pytest suite, accuracy floor, or `ruff` check fails, inspect the trace, fix the root cause (adding a seam test in `tests/regression/` for bug fixes), and re-run up to 3 times before escalating.
