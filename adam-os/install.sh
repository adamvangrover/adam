#!/usr/bin/env bash
set -euo pipefail

# ADAM OS Umbrella Slice Installer
# Usage: ./adam-os/install.sh [--slice core|mcp|ui|harness|all] [--dry-run]

SLICE="core"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --slice)
      SLICE="${2:-core}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--slice core|mcp|ui|harness|all] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HALT_FILE="${ADAM_HALT_FILE:-$REPO_ROOT/.adam_halt}"
if [[ -f "$HALT_FILE" ]]; then
  echo "[HOLD] Kill latch active at $HALT_FILE (exit 2)." >&2
  exit 2
fi
cd "$REPO_ROOT"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

echo "[adam-os] Installing slice: $SLICE"
case "$SLICE" in
  core)
    run_cmd uv sync --no-dev
    ;;
  mcp)
    run_cmd uv sync --extra observability
    ;;
  ui)
    if [[ -d "analytical-os-template" ]]; then
      run_cmd bash -c "cd analytical-os-template && npm ci"
    else
      echo "[adam-os] analytical-os-template/ not present; skipping npm ci."
    fi
    ;;
  harness)
    run_cmd uv sync --group dev
    ;;
  all)
    run_cmd uv sync --group dev --extra observability
    if [[ -d "analytical-os-template" ]]; then
      run_cmd bash -c "cd analytical-os-template && npm ci"
    fi
    ;;
  *)
    echo "Invalid slice '$SLICE'. Expected: core|mcp|ui|harness|all" >&2
    exit 1
    ;;
esac

echo "[adam-os] Slice '$SLICE' ready."
