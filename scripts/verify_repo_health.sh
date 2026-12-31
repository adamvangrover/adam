#!/usr/bin/env bash
# Golden-path repo health check. Runs, in order:
#   1. uv sync --frozen --inexact --extra data-science --extra orchestration  (the blueprint's extras; never hand-edit
#      uv.lock; --all-extras would pull the Linux-only triton wheel via ml-tensors)
#      + requirements/base.txt, as the test-unit CI job installs it
#   2. ruff check .
#   3. pytest tests/ --strict-markers           (same selection as test-unit CI; tests/quarantine.txt = non-strict xfail)
#   4. cargo test core/experimental/adamos_kernel (as ci-rust.yml) + cargo check rust/adam_core (PyO3 extension;
#      its test binary can't link libpython with the extension-module feature)
#   5. scripts/golden_path_smoke.py              (System 1, System 2, Nexus, JSONLogic governance + PROV-O)
#
# Usage: scripts/verify_repo_health.sh [--skip-sync] [--skip-rust] [--quick] [--attest] [--install-hook]
#   --quick  runs tests/unit + tests/regression instead of the full suite.
set -uo pipefail  # empty arrays expand as ${a[@]+"${a[@]}"} for macOS bash 3.2
cd "$(dirname "$0")/.."

SKIP_SYNC=0 SKIP_RUST=0 QUICK=0 ATTEST=0 INSTALL_HOOK=0
for arg in "$@"; do
  case "$arg" in
    --skip-sync) SKIP_SYNC=1 ;;
    --skip-rust) SKIP_RUST=1 ;;
    --quick) QUICK=1 ;;
    --attest) ATTEST=1 ;;
    --install-hook) INSTALL_HOOK=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

if command -v uv >/dev/null 2>&1; then RUN=(uv run --no-sync); else RUN=(); fi
[[ -x .venv/bin/python && ${#RUN[@]} -eq 0 ]] && export PATH="$PWD/.venv/bin:$PATH"

declare -a RESULTS=()
FAILED=0
step() {
  local name="$1"; shift
  printf '\n==> %s\n' "$name"
  local t0=$SECONDS
  if "$@"; then RESULTS+=("PASS  $name ($((SECONDS - t0))s)")
  else RESULTS+=("FAIL  $name ($((SECONDS - t0))s)"); FAILED=1; fi
}
skip() { RESULTS+=("SKIP  $1"); }

install_pre_push_hook() {
  local hook content
  hook="$(git rev-parse --git-path hooks/pre-push)" || return 1
  content='#!/usr/bin/env bash
exec bash scripts/verify_repo_health.sh --skip-sync --quick --skip-rust --attest
'
  mkdir -p "$(dirname "$hook")" || return 1
  if [[ -e "$hook" ]] && ! printf '%s' "$content" | cmp -s - "$hook"; then
    echo "refusing to overwrite existing hook: $hook" >&2
    return 2
  fi
  printf '%s' "$content" > "$hook" || return 1
  chmod +x "$hook"
}

write_attestation() {
  local short_sha result_text
  short_sha="$(git rev-parse --short=8 HEAD)" || return 1
  result_text="$(printf '%s\n' "${RESULTS[@]}")"
  mkdir -p artifacts/attestations || return 1
  python3 - "$short_sha" "artifacts/attestations/local_health_${short_sha}.json" "$result_text" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

short_sha, output_path, raw_steps = sys.argv[1:]
steps = []
for line in raw_steps.splitlines():
    if not line:
        continue
    status, detail = line.split("  ", 1)
    name = detail.rsplit(" (", 1)[0]
    steps.append({"name": name, "status": status})
entity = {
    "@context": "http://www.w3.org/ns/prov#",
    "@type": "prov:Entity",
    "prov:wasGeneratedBy": {
        "@type": "prov:Activity",
        "prov:used": f"git:{short_sha}",
        "prov:wasAssociatedWith": "scripts/verify_repo_health.sh",
    },
    "steps": steps,
}
canonical = json.dumps(entity, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
entity["prov:sha256"] = hashlib.sha256(canonical).hexdigest()
Path(output_path).write_text(json.dumps(entity, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

if [[ $INSTALL_HOOK -eq 1 ]]; then step "install pre-push hook" install_pre_push_hook; fi

if [[ $SKIP_SYNC -eq 1 ]]; then skip "uv sync --frozen"
elif command -v uv >/dev/null 2>&1; then step "uv sync --frozen" uv sync --frozen --inexact --extra data-science --extra orchestration
else skip "uv sync --frozen (uv not installed)"; fi
if [[ $SKIP_SYNC -eq 0 ]] && command -v uv >/dev/null 2>&1 && [[ -f requirements/base.txt ]]; then
  step "install requirements/base.txt (test-unit CI deps)" \
    uv pip install --python .venv/bin/python -q -r requirements/base.txt pytest-timeout hypothesis aiosqlite
fi

step "canonical instruction verification" ${RUN[@]+"${RUN[@]}"} python3 scripts/build_instructions.py --verify
step "MCP security perimeter scan" python3 scripts/security_perimeter_scan.py --fail-on-mcp
step "repository path drift scan" python3 scripts/check_repo_drift.py

step "ruff check ." ${RUN[@]+"${RUN[@]}"} ruff check .

if [[ $QUICK -eq 1 ]]; then TESTS=(tests/unit tests/regression); else TESTS=(tests/); fi
TIMEOUT=()
${RUN[@]+"${RUN[@]}"} python -c 'import pytest_timeout' 2>/dev/null && TIMEOUT=(--timeout=120) \
  || echo "note: pytest-timeout not installed; running without the 120 s per-test timeout"
step "pytest ${TESTS[*]} --strict-markers" env PYTHONPATH=. ${RUN[@]+"${RUN[@]}"} python -m pytest "${TESTS[@]}" -q \
  --strict-markers -p no:cacheprovider -m "not integration" --ignore=tests/unit/test_v23_5_pipeline.py ${TIMEOUT[@]+"${TIMEOUT[@]}"}

if [[ $SKIP_RUST -eq 1 ]]; then skip "cargo"
elif ! command -v cargo >/dev/null 2>&1; then skip "cargo (cargo not installed)"
else
  # PyO3 builds against the project interpreter (abi3-py311 needs >= 3.11).
  PYO3_PYTHON=$(${RUN[@]+"${RUN[@]}"} python -c 'import sys; print(sys.executable)'); export PYO3_PYTHON
  step "cargo test core/experimental/adamos_kernel" cargo test --quiet --manifest-path core/experimental/adamos_kernel/Cargo.toml
  step "cargo check rust workspace" cargo check --quiet --workspace --manifest-path rust/Cargo.toml
fi

step "golden-path smoke (S1, S2, Nexus, governance, PROV-O)" ${RUN[@]+"${RUN[@]}"} python scripts/golden_path_smoke.py

if [[ $ATTEST -eq 1 ]]; then
  step "accuracy evaluation" env PYTHONPATH=. ${RUN[@]+"${RUN[@]}"} python3 tests/evals/run_accuracy.py
  EVIDENCE_DIR="artifacts/evidence/ADAM-MM-V4N50-20261219-LIVE-RESEAL"
  if [[ -f "$EVIDENCE_DIR/manifest.sha256" ]]; then
    step "sealed assurance evidence" ${RUN[@]+"${RUN[@]}"} python3 evals/runner/eval_assurance_gate.py \
      --manifest "$EVIDENCE_DIR/manifest.sha256" \
      --require-artifact "$EVIDENCE_DIR/fomc_2026_12_statement.pdf" \
      --require-artifact "$EVIDENCE_DIR/bls_cpi_nov2026.pdf" \
      --require-artifact "$EVIDENCE_DIR/fred_DGS10.csv" \
      --require-artifact "$EVIDENCE_DIR/fred_DFII10.csv" \
      --require-artifact "$EVIDENCE_DIR/fred_BAMLH0A0HYM2.csv" \
      --require-artifact "$EVIDENCE_DIR/sec_edgar_AVGO_10K_20261216.htm" \
      --require-artifact "$EVIDENCE_DIR/sec_edgar_LULU_10Q_20261208.htm" \
      --require-artifact "$EVIDENCE_DIR/sec_edgar_CRWV_10Q_20261112.htm"
  else
    skip "sealed assurance evidence (PENDING: manifest.sha256 is absent)"
  fi
  step "write local PROV-O attestation" write_attestation
fi

printf '\n==> Summary\n'
printf '  %s\n' "${RESULTS[@]}"
exit $FAILED
