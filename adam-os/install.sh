#!/usr/bin/env bash
# ADAM OS Unified Installer — mirrors docs/setup_guide.md slices A–I.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SLICES=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./adam-os/install.sh [--slices A,B,F,I] [--dry-run]

Slices (docs/setup_guide.md):
  A  Static showcase & portals (no install)
  B  Orchestrator, CLI, evals & training harness (uv + Python)
  C  credit_sentinel deterministic credit math
  D  System 1 swarm (async-web)
  E  Rust kernels (cargo + maturin)
  F  Frontend (React analytical-os-template + Streamlit + Jules IDE)
  G  Docker full stack check
  H  Custom bundles (scripts/build_adam.py)
  I  MCP servers (observability extra)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --slices) SLICES="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    echo "[run] $*"
    eval "$@"
  fi
}

# Detect toolchains (including nvm-managed Node)
HAS_UV="$(command -v uv || true)"
HAS_NODE="$(command -v node || true)"
if [[ -z "$HAS_NODE" && -d "${HOME}/.nvm/versions/node" ]]; then
  NVM_NODE="$(ls -1d "${HOME}/.nvm/versions/node"/*/bin/node 2>/dev/null | sort -V | tail -n 1 || true)"
  if [[ -n "$NVM_NODE" ]]; then
    export PATH="$(dirname "$NVM_NODE"):$PATH"
    HAS_NODE="$NVM_NODE"
  fi
fi
HAS_CARGO="$(command -v cargo || true)"
HAS_DOCKER="$(command -v docker || true)"

echo "=== ADAM OS Toolchain Detection ==="
echo "  repo   : ${REPO_ROOT}"
echo "  uv     : ${HAS_UV:-missing}"
echo "  node   : ${HAS_NODE:-missing}"
echo "  cargo  : ${HAS_CARGO:-missing}"
echo "  docker : ${HAS_DOCKER:-missing}"

if [[ -z "$SLICES" ]]; then
  if [[ -t 0 ]]; then
    read -r -p "Select slices to install (comma-separated, e.g. A,B,F,I) [A,B]: " SLICES
  fi
  SLICES="${SLICES:-A,B}"
fi

cd "$REPO_ROOT"
IFS=',' read -ra SELECTED <<< "$(echo "$SLICES" | tr '[:lower:]' '[:upper:]')"

for raw in "${SELECTED[@]}"; do
  s="$(echo "$raw" | tr -d '[:space:]')"
  case "$s" in
    A)
      echo "[Slice A] Static showcase ready — open index.html or adam-os/navigator.html."
      ;;
    B)
      [[ -n "$HAS_UV" ]] || { echo "Slice B requires uv (https://astral.sh/uv)" >&2; exit 1; }
      run_cmd "uv sync --frozen --inexact --extra data-science --extra orchestration"
      ;;
    C)
      [[ -n "$HAS_UV" ]] || { echo "Slice C requires uv" >&2; exit 1; }
      run_cmd "uv pip install pydantic numpy scikit-learn"
      ;;
    D)
      [[ -n "$HAS_UV" ]] || { echo "Slice D requires uv" >&2; exit 1; }
      run_cmd "uv sync --frozen --inexact --extra data-science --extra orchestration --extra async-web"
      ;;
    E)
      [[ -n "$HAS_CARGO" ]] || { echo "Slice E requires Rust/cargo" >&2; exit 1; }
      run_cmd "cargo metadata --locked --manifest-path rust/Cargo.toml >/dev/null"
      run_cmd "uv pip install --python .venv/bin/python --no-deps -e ."
      ;;
    F)
      if [[ -n "$HAS_NODE" ]]; then
        run_cmd "cd analytical-os-template && npm ci"
      else
        echo "[Slice F] Node not found — skipping analytical-os-template npm ci."
      fi
      if [[ -n "$HAS_UV" ]]; then
        run_cmd "uv pip install streamlit"
      fi
      ;;
    G)
      [[ -n "$HAS_DOCKER" ]] || { echo "Slice G requires Docker" >&2; exit 1; }
      run_cmd "docker compose config --quiet"
      ;;
    H)
      echo "[Slice H] Custom bundle builder ready: python3 scripts/build_adam.py --profile frontend-os"
      ;;
    I)
      [[ -n "$HAS_UV" ]] || { echo "Slice I requires uv" >&2; exit 1; }
      run_cmd "uv sync --frozen --inexact --extra observability"
      ;;
    *)
      echo "Unknown slice: $s (expected A–I)" >&2
      exit 1
      ;;
  esac
done

echo "=== ADAM OS install complete (slices: ${SLICES}) ==="
