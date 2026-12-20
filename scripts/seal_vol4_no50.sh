#!/usr/bin/env bash
# Seal primary evidence for Market Mayhem Vol. IV No. 50 (Year-End 2026) and invoke the assurance gate.
# Fail-closed: stages downloads and validates before touching EVIDENCE_DIR; any Layer 0 violation exits 4.
set -euo pipefail

EXIT_HARD_ABORT=4
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_ID="ADAM-MM-V4N50-20261219-LIVE-RESEAL"
EVIDENCE_DIR="artifacts/evidence/${RUN_ID}"
STAGE_DIR="artifacts/evidence/.staging-${RUN_ID}-$$"
DISPATCH_PATH="market-mayhem/dispatches/vol4_no50_2026_12_19.md"
LEDGER_PATH="logs/decision_assurance_ledger.json"
RUBRIC_PATH="config/assurance_rubric.json"
MANIFEST_PATH="${EVIDENCE_DIR}/manifest.sha256"
PROV_PATH="${EVIDENCE_DIR}/prov_audit.jsonld"

SEC_USER_AGENT="${SEC_USER_AGENT:-ADAM-OS-Assurance/30.1 (research@adam-os.local)}"
FOMC_PDF_URL="${FOMC_PDF_URL:-https://www.federalreserve.gov/monetarypolicy/files/monetary20261209a1.pdf}"
BLS_CPI_PDF_URL="${BLS_CPI_PDF_URL:-https://www.bls.gov/news.release/pdf/cpi.pdf}"
AVGO_SEC_URL="${AVGO_SEC_URL:-https://data.sec.gov/submissions/CIK0001730168.json}"
LULU_SEC_URL="${LULU_SEC_URL:-https://data.sec.gov/submissions/CIK0001397187.json}"
CRWV_SEC_URL="${CRWV_SEC_URL:-https://data.sec.gov/submissions/CIK0001769628.json}"

GROUNDING_SCORE="${ADAM_GROUNDING_SCORE:-4.0}"
REASONING_SCORE="${ADAM_REASONING_SCORE:-4.4}"
LEARNING_SCORE="${ADAM_LEARNING_SCORE:-4.4}"

cleanup() {
  rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

echo "[1/4] L0-SIM-01: Scanning dispatch and ledger for [Simulated tags ..."
scan_targets=("${DISPATCH_PATH}")
if [[ -f "${LEDGER_PATH}" ]]; then
  scan_targets+=("${LEDGER_PATH}")
fi
if grep -rnI -- "\[Simulated" "${scan_targets[@]}"; then
  echo "HARD_ABORT (L0-SIM-01): [Simulated tag detected in dispatch or ledger." >&2
  exit "${EXIT_HARD_ABORT}"
fi

mkdir -p "${STAGE_DIR}"

echo "[2/4] Fetching primary evidence into staging dir ${STAGE_DIR} ..."
curl -fsSL --retry 3 --retry-delay 2 "${FOMC_PDF_URL}" -o "${STAGE_DIR}/fomc_2026_12_statement.pdf"
curl -fsSL --retry 3 --retry-delay 2 "${BLS_CPI_PDF_URL}" -o "${STAGE_DIR}/bls_cpi_nov2026.pdf"

for series in DGS10 DFII10 BAMLH0A0HYM2; do
  curl -fsSL --retry 3 --retry-delay 2 \
    "https://fred.stlouisfed.org/graph/fredgraph.csv?id=${series}" \
    -o "${STAGE_DIR}/fred_${series}.csv"
done

curl -fsSL --retry 3 --retry-delay 2 \
  -H "User-Agent: ${SEC_USER_AGENT}" -H "Accept-Encoding: gzip, deflate" --compressed \
  "${AVGO_SEC_URL}" -o "${STAGE_DIR}/sec_edgar_AVGO_submissions.json"
sleep 0.2
curl -fsSL --retry 3 --retry-delay 2 \
  -H "User-Agent: ${SEC_USER_AGENT}" -H "Accept-Encoding: gzip, deflate" --compressed \
  "${LULU_SEC_URL}" -o "${STAGE_DIR}/sec_edgar_LULU_submissions.json"
sleep 0.2
curl -fsSL --retry 3 --retry-delay 2 \
  -H "User-Agent: ${SEC_USER_AGENT}" -H "Accept-Encoding: gzip, deflate" --compressed \
  "${CRWV_SEC_URL}" -o "${STAGE_DIR}/sec_edgar_CRWV_submissions.json"

ARTIFACT_NAMES=(
  "fomc_2026_12_statement.pdf"
  "bls_cpi_nov2026.pdf"
  "fred_DGS10.csv"
  "fred_DFII10.csv"
  "fred_BAMLH0A0HYM2.csv"
  "sec_edgar_AVGO_submissions.json"
  "sec_edgar_LULU_submissions.json"
  "sec_edgar_CRWV_submissions.json"
)

write_manifest_and_prov() {
  local target_dir="$1"
  local manifest_file="${target_dir}/manifest.sha256"
  local prov_file="${target_dir}/prov_audit.jsonld"
  local files=()
  for name in "${ARTIFACT_NAMES[@]}"; do
    files+=("${target_dir}/${name}")
  done
  files+=("${DISPATCH_PATH}")
  sha256sum "${files[@]}" > "${manifest_file}"

  python3 - "${RUN_ID}" "${manifest_file}" "${prov_file}" "${DISPATCH_PATH}" <<'PY'
import hashlib
import json
import pathlib
import sys
from datetime import datetime, timezone

run_id, manifest_path, prov_path, dispatch_path = sys.argv[1:5]
manifest_file = pathlib.Path(manifest_path)
entities = []
for line in manifest_file.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    digest, rel_path = line.split(None, 1)
    rel_path = rel_path.strip().lstrip("*")
    target = pathlib.Path(rel_path)
    entities.append({
        "@type": "prov:Entity",
        "path": rel_path,
        "sha256": digest.lower(),
        "bytes": target.stat().st_size,
    })

prov_doc = {
    "@context": {
        "prov": "http://www.w3.org/ns/prov#",
        "adam": "https://github.com/adamvangrover/adam/ns#",
    },
    "@type": "prov:Activity",
    "@id": f"adam:run/{run_id}",
    "run_id": run_id,
    "dispatch_path": dispatch_path,
    "layer0_status": "PASS_LOCAL_SEALED",
    "prov:wasAssociatedWith": "scripts/seal_vol4_no50.sh",
    "prov:endedAtTime": datetime.now(timezone.utc).isoformat(),
    "prov:used": entities,
    "adam:manifestPath": manifest_path,
    "adam:manifestSha256": hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
}
pathlib.Path(prov_path).write_text(json.dumps(prov_doc, indent=2) + "\n", encoding="utf-8")
PY
}

echo "[3/4] Validating staged manifest, PROV-O, and assurance gate before promotion ..."
write_manifest_and_prov "${STAGE_DIR}"
python3 scripts/eval_assurance_gate.py \
  --run-id "${RUN_ID}" \
  --manifest "${STAGE_DIR}/manifest.sha256" \
  --prov "${STAGE_DIR}/prov_audit.jsonld" \
  --dispatch "${DISPATCH_PATH}" \
  --ledger "${LEDGER_PATH}" \
  --rubric "${RUBRIC_PATH}" \
  --grounding "${GROUNDING_SCORE}" \
  --reasoning "${REASONING_SCORE}" \
  --learning-reusability "${LEARNING_SCORE}"

echo "[4/4] Promoting validated evidence to ${EVIDENCE_DIR} and appending ledger entry ..."
mkdir -p "${EVIDENCE_DIR}"
for name in "${ARTIFACT_NAMES[@]}"; do
  mv -f "${STAGE_DIR}/${name}" "${EVIDENCE_DIR}/${name}"
done
write_manifest_and_prov "${EVIDENCE_DIR}"
python3 scripts/eval_assurance_gate.py \
  --run-id "${RUN_ID}" \
  --manifest "${MANIFEST_PATH}" \
  --prov "${PROV_PATH}" \
  --dispatch "${DISPATCH_PATH}" \
  --ledger "${LEDGER_PATH}" \
  --rubric "${RUBRIC_PATH}" \
  --grounding "${GROUNDING_SCORE}" \
  --reasoning "${REASONING_SCORE}" \
  --learning-reusability "${LEARNING_SCORE}" \
  --append

echo "SEAL COMPLETE: ${RUN_ID}"
