// Presentation only: fetch published JSON from this origin and render it with textContent. No imports, no math.
const $ = (id) => document.getElementById(id);
const show = (value) => (value === null || value === undefined ? "—" : typeof value === "object" ? JSON.stringify(value) : String(value));

function cell(row, value, cls) {
  const td = row.insertCell();
  td.textContent = show(value);
  if (cls) td.className = cls;
}

function rows(tbody, pairs) {
  tbody.replaceChildren();
  for (const [key, value, cls] of pairs) {
    const row = tbody.insertRow();
    const th = document.createElement("th");
    th.textContent = key;
    row.appendChild(th);
    cell(row, value, cls);
  }
}

function renderSlice(report) {
  const status = String(report.layer0_status);
  $("slice-verdict").textContent = `${status} (exit ${show(report.exit_code)})`;
  $("slice-verdict").className = `verdict ${status}`;
  rows($("slice-summary"), [
    ["Issue", report.issue_id], ["Kit", report.kit], ["jsonLogic_version", report.jsonLogic_version],
    ["Layer 1 score", report.layer1_score], ["Effective autonomous score", report.effective_autonomous_score],
    ["Error", report.error],
    ["Published from", report.published_from && report.published_from.command],
  ]);
  rows($("slice-inputs"), Object.entries(report.inputs || {}).map(([k, v]) => [k, v]));
  const list = $("slice-findings");
  list.replaceChildren();
  const findings = [...(report.violations || []), ...(report.integrity_findings || [])];
  for (const text of findings.length ? findings : ["none"]) {
    const li = document.createElement("li");
    li.textContent = text;
    list.appendChild(li);
  }
  $("slice").hidden = false;
}

function renderEvidence(header) {
  const gate = header.governance_gate || {};
  $("evidence-issue").textContent = `${show(header.issue_id)} · ${show(header.pdil_ruleset_version)}`;
  rows($("evidence-gate"), [
    ["Gate Layer 0 status", gate.layer0_status, String(gate.layer0_status)],
    ["Tier 2 publication", gate.is_tier2_publication], ["Requires human approval", gate.requires_human_approval],
    ["Epistemic summary", header.epistemic_summary],
  ]);
  const tbody = $("evidence-rows");
  tbody.replaceChildren();
  for (const env of header.evidence_envelopes || []) {
    const row = tbody.insertRow();
    const payload = env.payload || {};
    cell(row, env.envelope_id);
    cell(row, env.epistemic_class, String(env.epistemic_class));
    cell(row, payload.series);
    cell(row, payload.value === null || payload.value === undefined ? null : `${payload.value} ${payload.unit || ""}`);
    cell(row, env.canonical_uri);
    cell(row, env.lag_business_days);
    cell(row, env.artifact_sha256);
  }
  $("evidence").hidden = false;
}

function renderHitlQueue(queue) {
  const latch = queue.kill_latch_active ? "KILL LATCH ACTIVE (.adam_halt)" : "Kill latch: CLEAR";
  $("hitl-latch").textContent = `· ${latch}`;
  $("hitl-latch").className = queue.kill_latch_active ? "FAIL" : "PASS";
  const tbody = $("hitl-rows");
  tbody.replaceChildren();
  const packets = queue.pending_packets || [];
  for (const pkt of packets) {
    const row = tbody.insertRow();
    cell(row, pkt.task_id);
    cell(row, pkt.mode);
    cell(row, pkt.layer0_status, String(pkt.layer0_status));
    cell(row, pkt.arbitration_decision);
    cell(row, (pkt.allowed_actions || []).join(", "));
    cell(row, pkt.status, String(pkt.status));
  }
  const rulesBody = $("rsi-rules");
  rulesBody.replaceChildren();
  for (const rule of queue.staged_experience_rules || []) {
    const row = rulesBody.insertRow();
    cell(row, rule.rule_id);
    cell(row, rule.layer);
    cell(row, rule.title);
  }
  const sel = $("op-action");
  sel.replaceChildren();
  $("op-draft-out").textContent = "";
  const first = packets[0] || { task_id: "none", layer0_status: "HOLD", allowed_actions: ["REJECT", "REQUEST_REPAIR"] };
  for (const act of first.allowed_actions || []) {
    const opt = document.createElement("option");
    opt.value = act;
    opt.textContent = act;
    sel.appendChild(opt);
  }
  $("op-draft-btn").onclick = () => {
    const draft = {
      task_id: first.task_id,
      audit_record_id: first.audit_record_id || null,
      audit_record_sha256: first.audit_record_sha256 || "",
      operator_id: $("op-id").value || "tier2.operator",
      action: sel.value,
      rationale: $("op-rationale").value || "",
      layer0_status_at_review: first.layer0_status,
      failure_tags: [],
    };
    $("op-draft-out").textContent = JSON.stringify(draft, null, 2);
  };
  $("hitl").hidden = false;
}

function renderTrackRecord(tr) {
  const overall = tr.overall || {};
  const bin = overall.binary || {};
  const ph = bin.drift_page_hinkley || {};
  const roll = bin.drift_rolling || {};
  const psi = bin.psi || {};
  const contDrift = overall.continuous_drift || {};
  const driftAlert = Boolean(ph.drift_detected || roll.drift_detected || psi.severity === "alert" || contDrift.drift_detected);
  $("tr-status").textContent = driftAlert ? "· DRIFT ALERT" : "· CALIBRATED / NOMINAL";
  $("tr-status").className = driftAlert ? "FAIL" : "PASS";
  rows($("tr-summary"), [
    ["Total / Resolved / Open", `${show(tr.total_forecasts)} / ${show(tr.resolved_forecasts)} / ${show(tr.open_forecasts)}`],
    ["Chain-verified records", tr.chain_verified_records],
    ["Binary Brier / BSS", `${show(bin.mean_brier)} / ${show(bin.bss)}`],
    ["ECE / MCE", `${show(bin.ece)} / ${show(bin.mce)}`],
    ["Coverage / Abstention gain", bin.abstention ? `${show(bin.abstention.coverage)} / ${show(bin.abstention.abstention_gain)}` : null],
    ["PSI severity / Rolling drift", `${show(psi.severity)} (${show(psi.psi)}) / ${show(roll.drift_detected)}`],
    ["Continuous targets / drift", `${overall.continuous ? Object.keys(overall.continuous).join(", ") || "none" : "none"} / ${show(contDrift.drift_detected)}`],
  ]);
  const agentsBody = $("tr-agents");
  agentsBody.replaceChildren();
  for (const [agentId, info] of Object.entries(tr.agents || {})) {
    const row = agentsBody.insertRow();
    const ab = info.binary || {};
    const adrift = Boolean(
      (ab.drift_page_hinkley && ab.drift_page_hinkley.drift_detected)
      || (ab.drift_rolling && ab.drift_rolling.drift_detected)
      || (info.continuous_drift && info.continuous_drift.drift_detected)
    );
    cell(row, agentId);
    cell(row, info.model_family);
    cell(row, info.resolved_count);
    cell(row, ab.mean_brier);
    cell(row, ab.bss);
    cell(row, ab.ece);
    cell(row, ab.abstention && ab.abstention.coverage);
    cell(row, adrift ? "ALERT" : "OK", adrift ? "FAIL" : "PASS");
  }
  const missesBody = $("tr-misses");
  missesBody.replaceChildren();
  for (const miss of tr.worst_misses || []) {
    const row = missesBody.insertRow();
    cell(row, miss.forecast_id);
    cell(row, miss.agent_id);
    cell(row, miss.instrument);
    cell(row, miss.target);
    cell(row, miss.metric);
    cell(row, miss.error);
    cell(row, miss.predicted);
    cell(row, miss.realized);
  }
  $("track-record").hidden = false;
}

function render(artifact) {
  if (artifact && "layer0_status" in artifact && "exit_code" in artifact) return renderSlice(artifact), "slice report";
  if (artifact && Array.isArray(artifact.evidence_envelopes)) return renderEvidence(artifact), "EvidenceEnvelope header";
  if (artifact && artifact.schema_version === "operator_harness_queue.v1") return renderHitlQueue(artifact), "HITL operator queue";
  if (artifact && artifact.schema_version === "track_record_telemetry.v1") return renderTrackRecord(artifact), "track record telemetry";
  throw new Error("unrecognised artifact (expected slice report, EvidenceEnvelope header, HITL queue, or track record telemetry)");
}

function fail(error) {
  $("status").textContent = `Error: ${error.message}`;
  $("status").className = "error";
}

async function loadPublished() {
  const fetchJson = async (path) => {
    if (!/^artifacts\/[\w.-]+\.json$/.test(path)) throw new Error(`refusing non-artifact path ${path}`);
    const res = await fetch(path, { cache: "no-store" });
    if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
    return res.json();
  };
  const index = await fetchJson("artifacts/index.json");
  const loaded = [];
  for (const entry of index.artifacts || []) loaded.push(`${render(await fetchJson(entry.path))} (${entry.path})`);
  $("status").textContent = `Rendered ${loaded.length} published artifact(s): ${loaded.join(", ")}.`;
}

$("file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  try {
    $("status").className = "muted";
    $("slice").hidden = $("evidence").hidden = $("hitl").hidden = $("track-record").hidden = true;
    $("status").textContent = `Rendered local ${render(JSON.parse(await file.text()))}: ${file.name}.`;
  } catch (error) {
    fail(error);
  }
});

loadPublished().catch(fail);
