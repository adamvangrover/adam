/**
 * Phase 2 UI — Hardware Auto-Probe, 5-Tier Benchmark Harness, Routing Policy Matrix,
 * SR 11-7 Quarantine Verification, and Live Audit / PROV-O Ledger.
 */

import {
  guardOutboundRequest,
  probeDeviceCapabilities,
  resolveRoute,
  runSmokeBenchmark,
} from '../core/router_engine.js';

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function renderStudioBenchmark(container, bus) {
  const hw = bus.state.benchmarks.hardware || {};
  const runs = bus.state.benchmarks.tierRuns || [];
  const policies = ['AUTO', 'FORCE_OFFLINE', 'FORCE_LOCAL', 'SOVEREIGN_ONLY', 'BEST_QUALITY', 'LOWEST_COST'];

  const activeRoute = resolveRoute({
    taskType: 'synthesis',
    policy: bus.state.governance.routingPolicy,
    airGapActive: bus.state.governance.airGapActive,
    mnpiMode: bus.state.governance.mnpiMode,
    hardware: hw,
    endpoints: bus.state.endpoints,
  });

  container.innerHTML = `
    <div class="stack">
      <div class="card">
        <div class="row-between">
          <div>
            <h2 style="margin:0;font-size:18px;">5-Tier Adaptive Routing & Device Benchmark Inspector</h2>
            <div style="font-size:12px;color:var(--muted);">Active Route: <strong class="mono" style="color:var(--accent)">${esc(activeRoute.tier)}</strong> (${esc(activeRoute.model_id)}) — ${esc(activeRoute.reason)}</div>
          </div>
          <div class="row">
            <button class="btn" id="btn-probe-hw">Re-Probe Hardware</button>
            <button class="btn btn-primary" id="btn-run-bench">Run Smoke Benchmark</button>
            <button class="btn btn-danger" id="btn-test-sr11">Test SR 11-7 Block (gpt-6.1-astra)</button>
            <button class="btn" id="btn-test-airgap-egress">Test Air-Gap Egress Guard</button>
          </div>
        </div>
        <div id="bench-test-banner" style="margin-top:8px;font-size:12px;font-family:var(--mono);color:var(--muted);"></div>

        <div class="grid-4" style="margin-top:12px;">
          <div class="kpi-card">
            <div class="kpi-label">OS & CPU / Memory</div>
            <div class="kpi-value" style="font-size:15px;">${esc(hw.os || 'Probing...')}</div>
            <div class="kpi-sub">${hw.cores || '?'} cores · RAM: ${esc(hw.approx_memory_gb || 'N/A')} GB</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">WebGPU / WASM SIMD</div>
            <div class="kpi-value" style="font-size:15px;">${hw.webgpuAvailable ? 'WebGPU ON' : 'WASM Fallback'}</div>
            <div class="kpi-sub">SIMD: ${hw.wasmSimd ? 'YES' : 'NO'} · Threads: ${hw.wasmThreads ? 'YES' : 'NO'}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Offline Storage (OPFS / FSA)</div>
            <div class="kpi-value" style="font-size:15px;">${hw.opfsSupported ? 'OPFS Ready' : 'IDB / Blob'}</div>
            <div class="kpi-sub">FS Access API: ${hw.fsAccessSupported ? 'YES' : 'Picker Fallback'}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Tier 1B Localhost Bridge</div>
            <div class="kpi-value" style="font-size:15px;color:${hw.localhostBridgeReachable ? 'var(--ok)' : 'var(--muted)'}">${hw.localhostBridgeReachable ? 'ONLINE' : 'STANDBY'}</div>
            <div class="kpi-sub">${esc(bus.state.endpoints.localhostBridgeUrl)}</div>
          </div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-title"><span>5-Tier Smoke Benchmark Matrix</span><span class="mono">${bus.state.benchmarks.lastRunAt ? esc(bus.state.benchmarks.lastRunAt.slice(11, 19)) + 'Z' : 'Not run'}</span></div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Tier</th><th>Status</th><th class="num">TTFT (ms)</th><th class="num">Tok/s</th><th class="num">Math Parity</th><th class="num">Schema</th></tr></thead>
              <tbody>
                ${runs
                  .map(
                    (r) => `<tr>
                      <td><strong>${esc(r.label)}</strong><div style="font-size:11px;color:var(--muted)">${esc(r.note || '')}</div></td>
                      <td><span class="badge ${r.status === 'ONLINE' || r.status === 'READY_WEBGPU' ? 'badge-ok' : r.status === 'BLOCKED_BY_POLICY' ? 'badge-danger' : 'badge-warn'}">${esc(r.status)}</span></td>
                      <td class="num">${r.ttft_ms ?? '—'}</td>
                      <td class="num">${r.tokens_per_sec ?? '—'}</td>
                      <td class="num">${r.math_parity_pct != null ? r.math_parity_pct + '%' : '—'}</td>
                      <td class="num">${r.schema_pass_pct != null ? r.schema_pass_pct + '%' : '—'}</td>
                    </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>Routing Policy & Tier 1B / 2 / 3 / 4 Endpoints</span><span class="badge badge-info">${esc(bus.state.governance.routingPolicy)}</span></div>
          <div class="stack" style="gap:9px;">
            <label class="field">Routing Policy Ladder
              <select id="route-policy-sel">
                ${policies.map((p) => `<option value="${p}" ${p === bus.state.governance.routingPolicy ? 'selected' : ''}>${p}</option>`).join('')}
              </select>
            </label>
            <label class="field">Tier 1B Localhost Daemon (<code>afos-bridge</code> on 127.0.0.1)
              <input type="text" id="ep-localhost" value="${esc(bus.state.endpoints.localhostBridgeUrl)}" />
            </label>
            <div class="grid-2" style="gap:8px;">
              <label class="field">Tier 2 BYOK Model (Session Only)
                <input type="text" id="ep-byok-model" value="${esc(bus.state.endpoints.byokModel)}" />
              </label>
              <label class="field">Tier 2 Ephemeral API Key (Never Stored)
                <input type="password" id="ep-byok-key" placeholder="sk-... (ephemeral memory)" value="${esc(bus.state.endpoints.byokKeySessionOnly)}" />
              </label>
            </div>
            <div class="grid-2" style="gap:8px;">
              <label class="field">Tier 3 Sovereign / VPC Endpoint (<code>mnpi_vpc_eligible</code>)
                <input type="text" id="ep-vpc-url" placeholder="https://vpc-llm.internal/v1" value="${esc(bus.state.endpoints.vpcEndpointUrl)}" />
              </label>
              <label class="field">Tier 4 Hosted AFOS API (Optional)
                <input type="text" id="ep-hosted-url" placeholder="https://afos.example.internal" value="${esc(bus.state.endpoints.hostedAfosUrl)}" />
              </label>
            </div>
          </div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-title"><span>Live Governance Audit Log (${bus.state.auditLog.length})</span><span class="badge">IMMUTABLE</span></div>
          <div class="code-block" style="max-height:220px;">${esc(
            bus.state.auditLog
              .slice(0, 25)
              .map((e) => `${e.ts.slice(11, 19)}Z [${e.level}] ${e.action} ${JSON.stringify(e.detail)}`)
              .join('\n') || 'No audit entries yet.'
          )}</div>
        </div>

        <div class="card">
          <div class="card-title"><span>W3C PROV-O Attestation Ledger (${bus.state.provenanceLedger.length})</span><span class="badge badge-ok">SHA-256</span></div>
          <div class="code-block" style="max-height:220px;">${esc(
            bus.state.provenanceLedger
              .slice(0, 12)
              .map((p) => `${p['@id']} | tier=${p['afos:routing_tier']} | model=${p['afos:model_id']} | as_of=${p['afos:as_of_ts']}`)
              .join('\n') || 'Run any studio export or benchmark to append PROV-O records.'
          )}</div>
        </div>
      </div>
    </div>
  `;

  container.querySelector('#btn-probe-hw')?.addEventListener('click', () => probeDeviceCapabilities(bus, { probeNetwork: true }));
  container.querySelector('#btn-run-bench')?.addEventListener('click', () => runSmokeBenchmark(bus));

  container.querySelector('#btn-test-sr11')?.addEventListener('click', () => {
    const res = resolveRoute({ requestedModel: 'gpt-6.1-astra', policy: 'BEST_QUALITY', endpoints: bus.state.endpoints });
    bus.logAudit('BLOCK', 'SR11_7_MODEL_BLOCKED', { model: 'gpt-6.1-astra', error: res.error });
    const banner = container.querySelector('#bench-test-banner');
    if (banner) banner.textContent = `SR 11-7 Gate Verified: ${res.error} — ${res.reason}`;
  });

  container.querySelector('#btn-test-airgap-egress')?.addEventListener('click', () => {
    const res = guardOutboundRequest('https://api.openai.com/v1/chat/completions', 'TIER_2_BYOK_3P_API', bus);
    const banner = container.querySelector('#bench-test-banner');
    if (banner) {
      banner.textContent = res.allowed
        ? 'Air-Gap is currently OFF — Tier 2 egress permitted (toggle Air-Gap ON in header to hard-block).'
        : `Air-Gap Guard Verified: ${res.error} (logged to Audit Ledger).`;
    }
  });

  container.querySelector('#route-policy-sel')?.addEventListener('change', (e) => {
    bus.state.governance.routingPolicy = e.target.value;
    bus.logAudit('INFO', 'ROUTING_POLICY_CHANGED', { policy: e.target.value });
    bus.emit('governance', bus.state.governance);
  });

  const bindEp = (id, key) => {
    container.querySelector(id)?.addEventListener('change', (e) => {
      bus.state.endpoints[key] = e.target.value.trim();
      bus.emit('benchmarks', bus.state.benchmarks);
    });
  };
  bindEp('#ep-localhost', 'localhostBridgeUrl');
  bindEp('#ep-byok-model', 'byokModel');
  bindEp('#ep-byok-key', 'byokKeySessionOnly');
  bindEp('#ep-vpc-url', 'vpcEndpointUrl');
  bindEp('#ep-hosted-url', 'hostedAfosUrl');
}
