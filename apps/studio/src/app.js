// Presentation only: fetch published JSON from this origin and render it with textContent. No math.
import { renderBoard } from "./board.js";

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

const inboxState = {
  items: [],
  filter: "all",
  selectedId: null,
  displayedId: null,
  killLatch: false,
  provContext: null,
};

const SOURCE_LABELS = {
  all: "All Sources",
  hitl_packet: "HITL Packet",
  control_plane: "Control Plane",
  challenger_verdict: "Blind Challenger",
  review_packet: "ReviewPacket",
};

const FAIL_BLOCKED = new Set(["APPROVE", "PROMOTE_RULE"]);
const RATIONALE_REQUIRED = new Set(["REJECT", "EDIT_WITH_REASON"]);

function canonicalJson(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  const keys = Object.keys(value).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJson(value[k])}`).join(",")}}`;
}

async function sha256Prefixed(text) {
  if (globalThis.crypto && globalThis.crypto.subtle) {
    const bytes = new TextEncoder().encode(text);
    const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
    const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
    return `sha256:${hex}`;
  }
  return `sha256:${"0".repeat(64)}`;
}

async function buildSchemaValidDecisionDraft(item, action, operatorId, rationale) {
  const l0 = String(item.layer0_status || "HOLD");
  if (l0 === "FAIL" && FAIL_BLOCKED.has(action)) {
    throw new Error(`Action ${action} is forbidden when layer0_status_at_review is FAIL (Constitution Part II).`);
  }
  if (RATIONALE_REQUIRED.has(action) && !String(rationale || "").trim()) {
    throw new Error(`Action ${action} requires a non-empty rationale.`);
  }
  const ts = new Date().toISOString();
  const suffix = Math.random().toString(16).slice(2, 14).padEnd(12, "0");
  const decisionId = `opdec-${suffix}`;
  const opId = String(operatorId || "tier2.operator").trim() || "tier2.operator";
  const auditSha = /^sha256:[a-f0-9]{64}$/.test(String(item.audit_record_sha256 || ""))
    ? String(item.audit_record_sha256)
    : `sha256:${"0".repeat(64)}`;
  const auditId = item.audit_record_id || item.task_id || null;
  const auditTarget = auditId ? `adam:activity/${auditId}` : `adam:activity/${auditSha}`;
  const ctx = inboxState.provContext || {
    prov: "urn:w3c:prov:",
    adam: "urn:adam:ns:",
    xsd: "urn:w3c:xsd:",
    "prov:endedAtTime": { "@type": "xsd:dateTime" },
  };
  const unsigned = {
    "@context": ctx,
    "@id": `adam:operator_decision/${decisionId}`,
    "@type": "prov:Activity",
    "prov:endedAtTime": ts,
    "prov:used": [{ "@id": auditTarget, "@type": "prov:Entity", "adam:sha256": auditSha }],
    "prov:wasAssociatedWith": [{ "@id": `adam:operator/${opId}`, "@type": "prov:Person", "adam:role": "tier2_operator" }],
    decision_id: decisionId,
    timestamp: ts,
    audit_record_id: auditId,
    audit_record_sha256: auditSha,
    task_id: String(item.task_id || "unknown-task"),
    operator_id: opId,
    action,
    rationale: String(rationale || ""),
    failure_tags: [],
    layer0_status_at_review: l0 === "PASS" || l0 === "FAIL" ? l0 : "HOLD",
    prev_decision_sha256: null,
  };
  const decisionSha = await sha256Prefixed(canonicalJson(unsigned));
  return { ...unsigned, decision_sha256: decisionSha };
}

function upsertInboxItems(sourceType, newItems) {
  inboxState.items = inboxState.items.filter((i) => i.source_type !== sourceType).concat(newItems);
  if (!inboxState.selectedId && inboxState.items.length) {
    inboxState.selectedId = inboxState.items[0].inbox_key;
  }
  renderOperatorInbox();
}

function renderInboxDetail(item) {
  const pane = $("inbox-detail");
  const nextId = item ? item.inbox_key : null;
  if (nextId !== inboxState.displayedId) {
    inboxState.displayedId = nextId;
    $("inbox-draft-msg").textContent = "";
    $("inbox-draft-out").textContent = "";
  }
  if (!item) {
    pane.hidden = true;
    return;
  }
  pane.hidden = false;
  $("inbox-detail-title").textContent = `${SOURCE_LABELS[item.source_type] || item.source_type}: ${item.title || item.task_id}`;
  rows($("inbox-detail-meta"), [
    ["Task ID", item.task_id],
    ["Source", SOURCE_LABELS[item.source_type] || item.source_type],
    ["Layer 0 status", item.layer0_status, String(item.layer0_status)],
    ["Arbitration", item.arbitration_decision],
    ["Audit record ID", item.audit_record_id],
    ["Audit SHA-256", item.audit_record_sha256],
    ["Allowed actions", (item.allowed_actions || []).join(", ")],
    ["Summary", item.summary],
    ["Metadata", item.metadata],
  ]);
  const allowed = new Set(item.allowed_actions || []);
  const isFail = String(item.layer0_status) === "FAIL";
  const bindBtn = (id, action) => {
    const btn = $(id);
    btn.disabled = !allowed.has(action) || (isFail && FAIL_BLOCKED.has(action));
    btn.onclick = async () => {
      try {
        const draft = await buildSchemaValidDecisionDraft(
          item,
          action,
          $("inbox-op-id").value,
          $("inbox-rationale").value,
        );
        $("inbox-draft-msg").className = "PASS";
        $("inbox-draft-msg").textContent = `Schema-valid OperatorDecision draft (${action}) ready for local JSON/CLI handoff.`;
        $("inbox-draft-out").textContent = JSON.stringify(draft, null, 2);
      } catch (err) {
        $("inbox-draft-msg").className = "error";
        $("inbox-draft-msg").textContent = err.message;
        $("inbox-draft-out").textContent = "";
      }
    };
  };
  bindBtn("inbox-btn-approve", "APPROVE");
  bindBtn("inbox-btn-reject", "REJECT");
  bindBtn("inbox-btn-repair", "REQUEST_REPAIR");
  bindBtn("inbox-btn-promote", "PROMOTE_RULE");
}

function renderOperatorInbox() {
  const section = $("operator-inbox");
  if (!inboxState.items.length) {
    section.hidden = true;
    return;
  }
  section.hidden = false;
  const visible = inboxState.filter === "all"
    ? inboxState.items
    : inboxState.items.filter((i) => i.source_type === inboxState.filter);
  $("inbox-count").textContent = `(${visible.length} of ${inboxState.items.length} pending)`;
  $("inbox-latch").textContent = inboxState.killLatch ? "· KILL LATCH ACTIVE (.adam_halt)" : "· Kill latch: CLEAR";
  $("inbox-latch").className = inboxState.killLatch ? "FAIL" : "PASS";

  const filters = $("inbox-filters");
  filters.replaceChildren();
  for (const [key, label] of Object.entries(SOURCE_LABELS)) {
    const count = key === "all" ? inboxState.items.length : inboxState.items.filter((i) => i.source_type === key).length;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = `${label} (${count})`;
    if (inboxState.filter === key) btn.className = "active";
    btn.onclick = () => {
      inboxState.filter = key;
      renderOperatorInbox();
    };
    filters.appendChild(btn);
  }

  const tbody = $("inbox-rows");
  tbody.replaceChildren();
  let selected = null;
  for (const item of visible) {
    const row = tbody.insertRow();
    const isSel = item.inbox_key === inboxState.selectedId;
    if (isSel) selected = item;
    row.className = isSel ? "inbox-row selected" : "inbox-row";
    cell(row, SOURCE_LABELS[item.source_type] || item.source_type);
    cell(row, item.task_id);
    cell(row, item.title || item.task_id);
    cell(row, item.layer0_status, String(item.layer0_status));
    cell(row, item.arbitration_decision);
    cell(row, item.status, String(item.status));
    row.onclick = () => {
      inboxState.selectedId = item.inbox_key;
      $("inbox-draft-msg").textContent = "";
      $("inbox-draft-out").textContent = "";
      renderOperatorInbox();
    };
  }
  renderInboxDetail(selected || visible[0] || null);
}

function renderControlPlaneQueue(doc) {
  const items = (doc.pending_approvals || []).map((pkt, idx) => ({
    ...pkt,
    source_type: "control_plane",
    inbox_key: `control_plane:${pkt.task_id || idx}`,
  }));
  upsertInboxItems("control_plane", items);
}

function renderChallengerVerdicts(doc) {
  const items = (doc.verdicts || []).map((pkt, idx) => ({
    ...pkt,
    source_type: "challenger_verdict",
    inbox_key: `challenger_verdict:${pkt.task_id || idx}`,
  }));
  upsertInboxItems("challenger_verdict", items);
}

function renderReviewPackets(doc) {
  const items = (doc.packets || []).map((pkt, idx) => ({
    ...pkt,
    source_type: "review_packet",
    inbox_key: `review_packet:${pkt.task_id || idx}`,
  }));
  upsertInboxItems("review_packet", items);
}

function renderLoopBundle(doc) {
  if (doc.prov_context) inboxState.provContext = doc.prov_context;
  const cap = doc.capture_pass1 || {};
  $("capture-status").textContent = `· ${show(cap.seal_status)} (target ${show(cap.target_seal_utc)})`;
  $("capture-status").className = cap.seal_status === "READY_TO_SEAL" ? "PASS" : "HOLD";
  rows($("capture-summary"), [
    ["Snapshot ID", cap.snapshot_id],
    ["Target Seal Window (UTC)", cap.target_seal_utc],
    ["Manifest Digests", ...(doc.manifest_ok === undefined ? ["NOT RECORDED", "HOLD"] : doc.manifest_ok ? ["MATCH", "PASS"] : ["MISMATCH", "FAIL"])],
    ["Check Signature", doc.manifest_signature],
    ["Local CLI Seal Handoff", cap.cli_handoff],
  ]);
  const tbody = $("capture-rows");
  tbody.replaceChildren();
  for (const art of cap.artifacts || []) {
    const row = tbody.insertRow();
    cell(row, art.artifact_id);
    cell(row, art.path);
    cell(row, art.status, String(art.status));
    cell(row, art.sha256);
    cell(row, art.notes);
  }
  $("capture-pass1").hidden = false;
}

function render(artifact) {
  if (artifact && "layer0_status" in artifact && "exit_code" in artifact) return renderSlice(artifact), "slice report";
  if (artifact && Array.isArray(artifact.evidence_envelopes)) return renderEvidence(artifact), "EvidenceEnvelope header";
  if (artifact && artifact.schema_version === "operator_harness_queue.v1") {
    renderHitlQueue(artifact);
    inboxState.killLatch = Boolean(artifact.kill_latch_active);
    const items = (artifact.pending_packets || []).map((pkt, idx) => ({
      ...pkt,
      source_type: "hitl_packet",
      title: `HITL Packet — ${pkt.task_id || idx}`,
      summary: `Mode ${show(pkt.mode)}; staged RSI rules: ${(artifact.staged_experience_rules || []).length}`,
      metadata: { mode: pkt.mode, staged_rules: (artifact.staged_experience_rules || []).length },
      inbox_key: `hitl_packet:${pkt.task_id || idx}`,
    }));
    upsertInboxItems("hitl_packet", items);
    return "HITL operator queue";
  }
  if (artifact && artifact.schema_version === "control_plane_queue.v1") return renderControlPlaneQueue(artifact), "Control Plane queue";
  if (artifact && artifact.schema_version === "challenger_verdicts.v1") return renderChallengerVerdicts(artifact), "blind challenger verdicts";
  if (artifact && artifact.schema_version === "review_packets.v1") return renderReviewPackets(artifact), "ReviewPacket artifacts";
  if (artifact && artifact.schema_version === "adam_loop_bundle.v1") return renderLoopBundle(artifact), "adam-loop-bundle & CAPTURE_PASS1";
  if (artifact && artifact.schema_version === "track_record_telemetry.v1") return renderTrackRecord(artifact), "track record telemetry";
  if (artifact && artifact.schema_version === "message_board.v1") return renderBoard(artifact), "message board";
  throw new Error("unrecognised artifact (expected slice report, EvidenceEnvelope header, HITL queue, Control Plane queue, challenger verdicts, ReviewPackets, adam-loop-bundle, track record telemetry, or message board)");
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
    inboxState.items = [];
    inboxState.selectedId = null;
    $("operator-inbox").hidden = $("capture-pass1").hidden = $("slice").hidden = $("evidence").hidden = $("hitl").hidden = $("track-record").hidden = $("message-board").hidden = true;
    $("status").textContent = `Rendered local ${render(JSON.parse(await file.text()))}: ${file.name}.`;
  } catch (error) {
    fail(error);
  }
});

loadPublished().catch(fail);
