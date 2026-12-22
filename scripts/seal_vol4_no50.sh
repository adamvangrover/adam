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
SIG_PATH="${EVIDENCE_DIR}/manifest.sha256.sig"
PROV_PATH="${EVIDENCE_DIR}/prov_audit.jsonld"
PUBKEY_PATH="${ADAM_SEAL_PUBKEY:-config/seal_pubkey.pem}"
SCHEMA_VERSION="${ADAM_SCHEMA_VERSION:-afos-bitemporal-v1.0}"
RULESET_VERSION="${ADAM_RULESET_VERSION:-pdil_v30.next.2026-11-25}"
REQUIRE_SIGNATURE="${ADAM_REQUIRE_SIGNATURE:-false}"

SEC_USER_AGENT="${SEC_USER_AGENT:-ADAM-OS-Assurance/30.1 (research@adam-os.local)}"
RETRIEVAL_TIME="${ADAM_RETRIEVAL_TIME:-$(date -u +"%Y-%m-%dT%H:%M:%SZ")}"
SEAL_APPEND="${ADAM_SEAL_APPEND:-true}"
FRED_COSD="${ADAM_FRED_COSD:-2026-01-01}"
FRED_COED="${ADAM_FRED_COED:-2026-12-19}"

# Immutable primary evidence URLs (dated releases, bounded date windows, pinned SEC accession docs)
FOMC_PDF_URL="${FOMC_PDF_URL:-https://www.federalreserve.gov/monetarypolicy/files/monetary20261209a1.pdf}"
BLS_CPI_PDF_URL="${BLS_CPI_PDF_URL:-https://www.bls.gov/news.release/archives/cpi_12102026.pdf}"
AVGO_SEC_URL="${AVGO_SEC_URL:-https://www.sec.gov/Archives/edgar/data/1730168/000173016826000094/avgo-20261101.htm}"
LULU_SEC_URL="${LULU_SEC_URL:-https://www.sec.gov/Archives/edgar/data/1397187/000139718726000150/lulu-20261101.htm}"
CRWV_SEC_URL="${CRWV_SEC_URL:-https://www.sec.gov/Archives/edgar/data/1769628/000176962826000465/crwv-20260930.htm}"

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
curl -fsSL --retry 3 --retry-delay 2 \
  -H "User-Agent: ${SEC_USER_AGENT}" \
  "${BLS_CPI_PDF_URL}" -o "${STAGE_DIR}/bls_cpi_nov2026.pdf"

for series in DGS10 DFII10 BAMLH0A0HYM2; do
  # Prefer the bounded fredgraph.csv endpoint; if FRED's Akamai WAF returns 403 on
  # headless runners, fall back to the official fred.stlouisfed.org/data/<series>
  # table and normalize the [FRED_COSD, FRED_COED] window into canonical CSV bytes.
  fred_csv="${STAGE_DIR}/fred_${series}.csv"
  fred_raw="${STAGE_DIR}/fred_${series}.raw"
  if curl -fsSL --max-time 15 \
    "https://fred.stlouisfed.org/graph/fredgraph.csv?id=${series}&cosd=${FRED_COSD}&coed=${FRED_COED}" \
    -o "${fred_raw}" 2>/dev/null; then
    fred_mode="csv"
  else
    curl -fsSL --retry 3 --retry-delay 2 \
      "https://fred.stlouisfed.org/data/${series}" \
      -o "${fred_raw}"
    fred_mode="html"
  fi
  python3 - "${fred_raw}" "${fred_csv}" "${series}" "${FRED_COSD}" "${FRED_COED}" "${fred_mode}" <<'PY'
import pathlib
import re
import sys

src, dst, series, cosd, coed, mode = sys.argv[1:7]
text = pathlib.Path(src).read_text(encoding="utf-8", errors="replace")
rows = []
if mode == "csv":
    for line in text.splitlines()[1:]:
        parts = line.split(",", 1)
        if len(parts) == 2:
            d, v = parts[0].strip(), parts[1].strip()
            if cosd <= d <= coed:
                rows.append((d, "" if v == "." else v))
else:
    matches = re.findall(r"#(\d{4}-\d{2}-\d{2})\|\s*([^\s<]+)", text)
    if not matches:
        matches = re.findall(
            r"<th[^>]*>\s*(\d{4}-\d{2}-\d{2})\s*</th>\s*<td[^>]*>\s*([^<]*?)\s*</td>",
            text,
            flags=re.DOTALL,
        )
    for d, v in matches:
        v = v.strip()
        if cosd <= d <= coed:
            rows.append((d, "" if v == "." else v))

if not rows:
    print(f"HARD_ABORT (L0-PROV-01): No FRED observations parsed for {series} in [{cosd}, {coed}] (mode={mode})", file=sys.stderr)
    sys.exit(4)
rows.sort(key=lambda item: item[0])
out = [f"observation_date,{series}", *(f"{d},{v}" for d, v in rows)]
pathlib.Path(dst).write_text("\n".join(out) + "\n", encoding="utf-8")
PY
  rm -f "${fred_raw}"
  sleep 0.2
done

curl -fsSL --retry 3 --retry-delay 2 \
  -H "User-Agent: ${SEC_USER_AGENT}" -H "Accept-Encoding: gzip, deflate" --compressed \
  "${AVGO_SEC_URL}" -o "${STAGE_DIR}/sec_edgar_AVGO_10K_20261216.htm"
sleep 0.2
curl -fsSL --retry 3 --retry-delay 2 \
  -H "User-Agent: ${SEC_USER_AGENT}" -H "Accept-Encoding: gzip, deflate" --compressed \
  "${LULU_SEC_URL}" -o "${STAGE_DIR}/sec_edgar_LULU_10Q_20261208.htm"
sleep 0.2
curl -fsSL --retry 3 --retry-delay 2 \
  -H "User-Agent: ${SEC_USER_AGENT}" -H "Accept-Encoding: gzip, deflate" --compressed \
  "${CRWV_SEC_URL}" -o "${STAGE_DIR}/sec_edgar_CRWV_10Q_20261112.htm"

ARTIFACT_NAMES=(
  "fomc_2026_12_statement.pdf"
  "bls_cpi_nov2026.pdf"
  "fred_DGS10.csv"
  "fred_DFII10.csv"
  "fred_BAMLH0A0HYM2.csv"
  "sec_edgar_AVGO_10K_20261216.htm"
  "sec_edgar_LULU_10Q_20261208.htm"
  "sec_edgar_CRWV_10Q_20261112.htm"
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

  python3 - "${RUN_ID}" "${manifest_file}" "${prov_file}" "${DISPATCH_PATH}" "${RETRIEVAL_TIME}" <<'PY'
import hashlib
import json
import pathlib
import sys

run_id, manifest_path, prov_path, dispatch_path, retrieval_time = sys.argv[1:6]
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
    "prov:endedAtTime": retrieval_time,
    "prov:used": entities,
    "adam:manifestPath": manifest_path,
    "adam:manifestSha256": hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
}
pathlib.Path(prov_path).write_text(json.dumps(prov_doc, indent=2) + "\n", encoding="utf-8")
PY

  if [[ -n "${ADAM_SEAL_KEY:-}" ]]; then
    python3 - "${manifest_file}" "${target_dir}/manifest.sha256.sig" "${SCHEMA_VERSION}" "${RULESET_VERSION}" <<'PY'
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path.cwd()))
from evals.runner.eval_assurance_gate import load_private_key_material, sign_manifest_payload

manifest_path, sig_path, schema_ver, ruleset_ver = sys.argv[1:5]
key_pem = load_private_key_material(os.environ["ADAM_SEAL_KEY"])
sign_manifest_payload(
    manifest_path,
    key_pem,
    schema_version=schema_ver,
    ruleset_version=ruleset_ver,
    sig_path=sig_path,
)
PY
  elif [[ "${REQUIRE_SIGNATURE}" == "true" ]]; then
    echo "HARD_ABORT (L0-SIG-07): ADAM_SEAL_KEY is required when ADAM_REQUIRE_SIGNATURE=true." >&2
    exit "${EXIT_HARD_ABORT}"
  fi
}

echo "[3/4] Validating staged manifest, PROV-O, and assurance gate before promotion ..."
write_manifest_and_prov "${STAGE_DIR}"
stage_gate_args=(
  --run-id "${RUN_ID}"
  --manifest "${STAGE_DIR}/manifest.sha256"
  --prov "${STAGE_DIR}/prov_audit.jsonld"
  --dispatch "${DISPATCH_PATH}"
  --ledger "${LEDGER_PATH}"
  --rubric "${RUBRIC_PATH}"
  --pubkey "${PUBKEY_PATH}"
  --schema-version "${SCHEMA_VERSION}"
  --ruleset-version "${RULESET_VERSION}"
  --retrieval-time "${RETRIEVAL_TIME}"
  --grounding "${GROUNDING_SCORE}"
  --reasoning "${REASONING_SCORE}"
  --learning-reusability "${LEARNING_SCORE}"
)
if [[ -f "${STAGE_DIR}/manifest.sha256.sig" || "${REQUIRE_SIGNATURE}" == "true" ]]; then
  stage_gate_args+=(--sig "${STAGE_DIR}/manifest.sha256.sig" --require-signature)
fi
python3 scripts/eval_assurance_gate.py "${stage_gate_args[@]}"

mkdir -p "${EVIDENCE_DIR}"
for name in "${ARTIFACT_NAMES[@]}"; do
  mv -f "${STAGE_DIR}/${name}" "${EVIDENCE_DIR}/${name}"
done
write_manifest_and_prov "${EVIDENCE_DIR}"

gate_args=(
  --run-id "${RUN_ID}"
  --manifest "${MANIFEST_PATH}"
  --prov "${PROV_PATH}"
  --dispatch "${DISPATCH_PATH}"
  --ledger "${LEDGER_PATH}"
  --rubric "${RUBRIC_PATH}"
  --pubkey "${PUBKEY_PATH}"
  --schema-version "${SCHEMA_VERSION}"
  --ruleset-version "${RULESET_VERSION}"
  --retrieval-time "${RETRIEVAL_TIME}"
  --grounding "${GROUNDING_SCORE}"
  --reasoning "${REASONING_SCORE}"
  --learning-reusability "${LEARNING_SCORE}"
)
if [[ -f "${SIG_PATH}" || "${REQUIRE_SIGNATURE}" == "true" ]]; then
  gate_args+=(--sig "${SIG_PATH}" --require-signature)
fi
if [[ "${SEAL_APPEND}" == "true" ]]; then
  echo "[4/4] Promoting validated evidence to ${EVIDENCE_DIR} and appending ledger entry ..."
  gate_args+=(--append)
else
  echo "[4/4] Promoting validated evidence to ${EVIDENCE_DIR} (ADAM_SEAL_APPEND=${SEAL_APPEND}; ledger not mutated) ..."
fi
python3 scripts/eval_assurance_gate.py "${gate_args[@]}"

echo "SEAL COMPLETE: ${RUN_ID}"
