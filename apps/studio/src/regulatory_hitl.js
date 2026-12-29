// Presentation-only Forced-Diff HITL Reviewer UI. Zero innerHTML, zero external network calls.

const $ = (id) => document.getElementById(id);

const SAMPLE_PACKET = {
  trace_id: "trc_98a7f6c5",
  tenant_id: "org_fin_01",
  jurisdiction: "US-OCC",
  policy_version: "2026.4",
  task_type: "regulatory_audit_check",
  producer_model: "model_family_A",
  verifier_model: "model_family_B",
  gate_decision: {
    status: "ESCALATE_HITL",
    trigger_reason: "CONFLICT_DELTA_EXCEEDS_MATERIALITY",
    required_reviewer_role: "SENIOR_COMPLIANCE_OFFICER",
  },
  scores: {
    calibrated_confidence: 0.994,
    citation_faithfulness: 1.0,
    numeric_consistency: 1.0,
    log_completeness: 1.0,
  },
  retrieved_claims: [
    {
      claim_id: "clm_01",
      source_system: "ERP_CORE_LEDGER",
      authority_tier: 1,
      document_id: "doc_gl_2026_q4",
      chunk_hash: "sha256:4f8a92c1d0e3b7a1",
      extracted_value: "4,250,000.00 USD",
      effective_date: "2026-12-01",
    },
    {
      claim_id: "clm_02",
      source_system: "REG_REPORTING_CACHE",
      authority_tier: 2,
      document_id: "doc_rpt_draft_09",
      chunk_hash: "sha256:9c1b44e8a2f709c3",
      extracted_value: "4,210,000.00 USD",
      effective_date: "2026-11-28",
    },
  ],
  conflict_resolution: {
    conflict_detected: true,
    winning_claim_id: "clm_01",
    resolution_rule: "AUTHORITY_TIER_OVERRIDE",
    discrepancy_delta: "40,000.00 USD",
    escalate_discrepancy: true,
  },
  citations: [
    {
      statement_span: [0, 84],
      source_id: "doc_gl_2026_q4",
      chunk_hash: "sha256:4f8a92c1d0e3b7a1",
      exact_quote: "Q4 Reserve Balance: $4,250,000.00",
    },
  ],
};

let activePacket = null;

function addKeyValRow(tbody, key, val) {
  const tr = tbody.insertRow();
  const th = document.createElement("th");
  th.textContent = key;
  const td = document.createElement("td");
  td.textContent = val === null || val === undefined ? "—" : String(val);
  tr.appendChild(th);
  tr.appendChild(td);
}

function updateActionState() {
  if (!activePacket) return;
  const required = activePacket.gate_decision?.required_reviewer_role || null;
  const selected = $("reviewer-role").value;
  const roleOk = !required || selected === required;
  const inspected = $("inspected-check").checked;
  const rationaleOk = $("rationale").value.trim().length > 0;
  const reasonCode = $("reason-code").value;

  const rbacEl = $("rbac-status");
  if (roleOk) {
    rbacEl.textContent = required ? `RBAC match (${required})` : "No role restriction";
    rbacEl.className = "ok";
  } else {
    rbacEl.textContent = `RBAC mismatch: requires ${required}`;
    rbacEl.className = "error";
  }

  const baseReady = roleOk && inspected && rationaleOk;
  const isHardBlock = activePacket.gate_decision?.status === "HARD_BLOCK";
  const hasWinner = Boolean(activePacket.conflict_resolution?.winning_claim_id);
  $("btn-approve").disabled = !(baseReady && !isHardBlock && hasWinner);
  $("btn-override").disabled = !(baseReady && reasonCode);
  $("btn-reject").disabled = !(baseReady && reasonCode);
}

function normalizePacket(raw) {
  if (raw && raw.verification_record && !raw.retrieved_claims) {
    const vr = raw.verification_record;
    return {
      trace_id: vr.trace_id,
      producer_model: vr.producer_model,
      verifier_model: vr.verifier_model,
      scores: vr.scores || {},
      citations: vr.citations || [],
      gate_decision: vr.gate_decision || {},
      retrieved_claims: [],
      conflict_resolution: {},
    };
  }
  return raw;
}

function renderPacket(rawPkt) {
  const pkt = normalizePacket(rawPkt);
  activePacket = pkt;
  const gate = pkt.gate_decision || {};
  const badge = $("gate-badge");
  badge.textContent = gate.status || "UNKNOWN";
  badge.className = `badge ${gate.status || ""}`;

  const summary = $("summary-rows");
  summary.replaceChildren();
  addKeyValRow(summary, "Trace ID", pkt.trace_id);
  addKeyValRow(summary, "Tenant / Jurisdiction", `${pkt.tenant_id || "—"} / ${pkt.jurisdiction || "—"}`);
  addKeyValRow(summary, "Policy Version", pkt.policy_version);
  addKeyValRow(summary, "Producer vs Verifier", `${pkt.producer_model || "—"} vs ${pkt.verifier_model || "—"}`);
  addKeyValRow(summary, "Trigger Reason", gate.trigger_reason);
  addKeyValRow(summary, "Required Reviewer Role", gate.required_reviewer_role);
  addKeyValRow(summary, "Resolution Rule", pkt.conflict_resolution?.resolution_rule);
  addKeyValRow(summary, "Discrepancy Delta", pkt.conflict_resolution?.discrepancy_delta);

  const grid = $("diff-grid");
  grid.replaceChildren();
  const winnerId = pkt.conflict_resolution?.winning_claim_id;
  for (const claim of pkt.retrieved_claims || []) {
    const isWinner = Boolean(winnerId) && claim.claim_id === winnerId;
    const card = document.createElement("div");
    card.className = `card ${isWinner ? "winner" : "conflict"}`;
    const h3 = document.createElement("h3");
    h3.textContent = `${isWinner ? "WINNING GOLDEN SOURCE" : "CONFLICTING SOURCE"} — ${claim.source_system}`;
    card.appendChild(h3);
    const tbl = document.createElement("table");
    const tb = tbl.createTBody();
    addKeyValRow(tb, "Claim ID", claim.claim_id);
    addKeyValRow(tb, "Authority Tier", `Tier ${claim.authority_tier}`);
    addKeyValRow(tb, "Extracted Value", claim.extracted_value);
    addKeyValRow(tb, "Effective Date", claim.effective_date);
    addKeyValRow(tb, "Document ID", claim.document_id);
    addKeyValRow(tb, "Chunk Hash", claim.chunk_hash);
    card.appendChild(tbl);
    grid.appendChild(card);
  }

  const citBody = $("citation-rows");
  citBody.replaceChildren();
  for (const cit of pkt.citations || []) {
    const tr = citBody.insertRow();
    for (const val of [
      JSON.stringify(cit.statement_span || []),
      cit.source_id,
      cit.chunk_hash,
      cit.exact_quote,
    ]) {
      const td = tr.insertCell();
      td.textContent = val === undefined ? "—" : String(val);
    }
  }

  if (gate.required_reviewer_role) {
    $("reviewer-role").value = gate.required_reviewer_role;
  }
  $("inspected-check").checked = false;
  $("rationale").value = "";
  $("reason-code").value = "";
  $("decision-out").hidden = true;
  $("decision-msg").textContent = "";
  $("review-workspace").hidden = false;
  updateActionState();
}

function recordDecision(decisionType) {
  if (!activePacket) return;
  const payload = {
    trace_id: activePacket.trace_id,
    reviewer_id: $("reviewer-id").value.trim() || "unknown.reviewer",
    reviewer_role: $("reviewer-role").value,
    decision: decisionType,
    override_reason_code: $("reason-code").value || null,
    rationale: $("rationale").value.trim(),
    inspected_golden_source: $("inspected-check").checked,
    decided_at_utc: new Date().toISOString(),
  };
  $("decision-msg").textContent = `Signed ${decisionType} decision drafted for WORM commit.`;
  $("decision-msg").className = "ok";
  $("decision-out").textContent = JSON.stringify(payload, null, 2);
  $("decision-out").hidden = false;
}

$("load-sample-btn").addEventListener("click", () => {
  $("load-status").textContent = "Loaded sample regulatory escalation packet (trc_98a7f6c5).";
  renderPacket(SAMPLE_PACKET);
});

$("packet-file").addEventListener("change", async (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text());
    $("load-status").textContent = `Loaded local packet: ${file.name}`;
    renderPacket(parsed);
  } catch (err) {
    $("load-status").textContent = `Invalid JSON file: ${err.message}`;
  }
});

for (const id of ["reviewer-role", "reason-code", "rationale", "inspected-check"]) {
  $(id).addEventListener("input", updateActionState);
  $(id).addEventListener("change", updateActionState);
}

$("btn-approve").addEventListener("click", () => recordDecision("APPROVE"));
$("btn-override").addEventListener("click", () => recordDecision("OVERRIDE_WITH_REASON"));
$("btn-reject").addEventListener("click", () => recordDecision("REJECT"));

// Auto-load sample packet on initial open for immediate reviewability.
renderPacket(SAMPLE_PACKET);
$("load-status").textContent = "Showing sample regulatory escalation packet (trc_98a7f6c5).";
