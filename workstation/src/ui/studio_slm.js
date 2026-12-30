/**
 * Studio D UI — Local Open-Weight / SLM IDE, JSONL Eval Harness,
 * Reasoning-Trace / h_ver Verifier Inspector, WebGPU/WASM Adapter,
 * Micro-LoRA Estimator & Training/Post-Training Control Plane.
 */

import {
  estimateLoraFootprint,
  generateTrainingExport,
  runDeterministicFixtureBaseline,
  scoreEvalFixture,
} from '../core/slm_engine.js';
import { resolveRoute } from '../core/router_engine.js';

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function downloadText(text, filename, mime = 'text/plain') {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1200);
}

export function renderStudioSlm(container, bus) {
  const slmShard = bus.state.shards.slm || { smoke_eval_fixtures: [], training_recipes: [], prompt_catalog: [] };
  const fixtures = slmShard.smoke_eval_fixtures || [];
  const recipes = slmShard.training_recipes || [];

  const activeFixture = fixtures.find((f) => f.fixture_id === bus.state.slm.selectedFixtureId) || fixtures[0];
  const activeRecipe = recipes.find((r) => r.id === bus.state.slm.selectedRecipeId) || recipes[0];
  const loraEst = estimateLoraFootprint(bus.state.slm.loraConfig);
  const trainingPack = generateTrainingExport({
    recipe: activeRecipe,
    loraConfig: bus.state.slm.loraConfig,
    traces: bus.state.slm.traces,
  });

  const routePreview = resolveRoute({
    taskType: 'synthesis',
    policy: bus.state.governance.routingPolicy,
    airGapActive: bus.state.governance.airGapActive,
    mnpiMode: bus.state.governance.mnpiMode,
    hardware: bus.state.benchmarks.hardware || {},
    endpoints: bus.state.endpoints,
  });

  if (!bus.state.slm.evalResults && fixtures.length) {
    bus.state.slm.evalResults = fixtures.map((fx) => runDeterministicFixtureBaseline(fx, routePreview.tier));
  }

  const evalResults = bus.state.slm.evalResults || [];
  const passCount = evalResults.filter((r) => r.score.layer0_status === 'PASS').length;

  container.innerHTML = `
    <div class="grid-sidebar">
      <div class="stack">
        <div class="card">
          <div class="card-title"><span>In-Browser SLM & Route Target</span><span class="badge badge-info">${esc(routePreview.tier.split('_').slice(0, 2).join(' '))}</span></div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">
            Active route: <strong class="mono" style="color:var(--text)">${esc(routePreview.model_id)}</strong><br/>
            ${esc(routePreview.reason)}
          </div>
          <label class="field">Interactive Prompt / Reasoning Test
            <textarea id="slm-prompt" class="mono-box" style="min-height:76px;">Summarize leverage and covenant headroom for ${esc(bus.state.credit.selectedTicker)} under pdil_v30.next.2026-11-25.</textarea>
          </label>
          <div class="row" style="margin-top:8px;">
            <button class="btn btn-primary" id="btn-slm-infer" style="flex:1;">Run Local Inference / Floor</button>
            <button class="btn" id="btn-slm-eval-all">Run All Smoke Evals</button>
          </div>
          <div id="slm-infer-out" class="code-block" style="margin-top:8px;min-height:60px;">Ready. Uses WebGPU (WebLLM / Transformers.js) or Tier 1B localhost daemon if online; falls back cleanly to Tier 0 deterministic floor.</div>
        </div>

        <div class="card">
          <div class="card-title"><span>Micro-LoRA / QLoRA Footprint</span><span class="badge badge-ok">${loraEst.total_vram_gb} GB VRAM</span></div>
          <div class="grid-2" style="gap:8px;">
            <label class="field">Params (B)<input type="number" id="lora-params" min="1" max="72" value="${bus.state.slm.loraConfig.modelParamsB}" /></label>
            <label class="field">Quant Bits
              <select id="lora-bits">
                <option value="4" ${bus.state.slm.loraConfig.quantBits === 4 ? 'selected' : ''}>4-bit (QLoRA)</option>
                <option value="8" ${bus.state.slm.loraConfig.quantBits === 8 ? 'selected' : ''}>8-bit</option>
                <option value="16" ${bus.state.slm.loraConfig.quantBits === 16 ? 'selected' : ''}>16-bit (BF16)</option>
              </select>
            </label>
            <label class="field">LoRA Rank (r)<input type="number" id="lora-rank" min="4" max="128" step="4" value="${bus.state.slm.loraConfig.rank}" /></label>
            <label class="field">Method
              <select id="lora-method">
                <option value="SFT_QLORA" ${bus.state.slm.loraConfig.method === 'SFT_QLORA' ? 'selected' : ''}>SFT / QLoRA</option>
                <option value="DPO" ${bus.state.slm.loraConfig.method === 'DPO' ? 'selected' : ''}>DPO Post-Train</option>
                <option value="GRPO" ${bus.state.slm.loraConfig.method === 'GRPO' ? 'selected' : ''}>GRPO (PDIL Reward)</option>
                <option value="PRETRAIN" ${bus.state.slm.loraConfig.method === 'PRETRAIN' ? 'selected' : ''}>Continual Pre-Train</option>
              </select>
            </label>
          </div>
          <div class="kpi-card" style="margin-top:8px;">
            <div class="kpi-label">Trainable Params / Hardware Fit</div>
            <div class="kpi-value" style="font-size:15px;">${loraEst.trainable_params_m}M (${loraEst.trainable_pct}%)</div>
            <div class="kpi-sub">${esc(loraEst.hardware_fit)}</div>
          </div>
        </div>
      </div>

      <div class="stack">
        <div class="card">
          <div class="card-title">
            <span>JSONL Eval Harness (adam_v1_smoke.jsonl — Layer 0 × Layer 1)</span>
            <span class="badge ${passCount === evalResults.length ? 'badge-ok' : 'badge-danger'}">${passCount}/${evalResults.length} PASS</span>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Fixture</th><th>Domain</th><th>MNPI</th><th>Layer 0 (h_ver)</th><th class="num">Layer 1</th><th class="num">Effective</th></tr></thead>
              <tbody>
                ${evalResults
                  .map(
                    (r) => `<tr data-fixture="${esc(r.score.fixture_id)}" style="cursor:pointer;">
                      <td class="mono"><strong>${esc(r.score.fixture_id)}</strong></td>
                      <td>${esc(r.score.domain)}</td>
                      <td>${r.score.mnpi ? '<span class="badge badge-warn">MNPI</span>' : 'No'}</td>
                      <td><span class="badge ${r.score.layer0_status === 'PASS' ? 'badge-ok' : 'badge-danger'}">${esc(r.score.h_ver_verdict)}</span></td>
                      <td class="num">${r.score.layer1_score}</td>
                      <td class="num"><strong>${r.score.effective_score}</strong></td>
                    </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
          ${
            activeFixture
              ? `<div style="margin-top:10px;">
                  <div class="row-between" style="margin-bottom:4px;">
                    <span style="font-size:11px;color:var(--muted);">JSONL Fixture Editor (${esc(activeFixture.fixture_id)}) — edit candidate JSON & re-verify h_ver</span>
                    <button class="btn" id="btn-score-custom">Verify Candidate Against h_ver</button>
                  </div>
                  <textarea id="slm-fixture-json" class="mono-box">${esc(JSON.stringify(activeFixture, null, 2))}</textarea>
                </div>`
              : ''
          }
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-title"><span>Training & Post-Training Control Plane</span><span class="badge badge-info">EXPORTABLE</span></div>
            <label class="field" style="margin-bottom:8px;">Backend Recipe (MLX / PyTorch / TRL / llama.cpp)
              <select id="slm-recipe">
                ${recipes
                  .map((r) => `<option value="${esc(r.id)}" ${r.id === activeRecipe?.id ? 'selected' : ''}>${esc(r.name)}</option>`)
                  .join('')}
              </select>
            </label>
            <pre class="code-block" style="max-height:190px;">${esc(trainingPack.yaml)}</pre>
            <div class="row" style="margin-top:8px;">
              <button class="btn btn-primary" id="btn-dl-yaml">Download Config (.yaml)</button>
              <button class="btn" id="btn-dl-sh">Download Runner (.sh)</button>
              <button class="btn" id="btn-dl-traces">Export Traces (${bus.state.slm.traces.length} .jsonl)</button>
            </div>
          </div>

          <div class="card">
            <div class="card-title"><span>Verified Reasoning Traces (${bus.state.slm.traces.length})</span><span class="badge">PROV-O</span></div>
            ${
              bus.state.slm.traces.length === 0
                ? `<div style="font-size:12px;color:var(--muted);">No traces exported yet. Click <strong>Export Verified Trace → Studio D</strong> from Studio A to stage SFT/GRPO training pairs with SHA-256 provenance.</div>`
                : `<div class="stack" style="gap:8px;max-height:240px;overflow-y:auto;">${bus.state.slm.traces
                    .map(
                      (t) => `<div class="kpi-card">
                        <div class="row-between"><strong class="mono">${esc(t.ticker || t.studio)}</strong><span class="badge badge-ok">VERIFIED</span></div>
                        <div style="font-size:11.5px;margin-top:4px;">${esc(t.response)}</div>
                        <div class="kpi-sub">sha256: ${esc(t.provenance?.['afos:sha256']?.slice(0, 18) || 'N/A')}…</div>
                      </div>`
                    )
                    .join('')}</div>`
            }
          </div>
        </div>
      </div>
    </div>
  `;

  container.querySelector('#btn-slm-infer')?.addEventListener('click', () => {
    const prompt = container.querySelector('#slm-prompt')?.value || '';
    const cr = bus.state.credit.lastResult;
    const outEl = container.querySelector('#slm-infer-out');
    const summary = cr
      ? `[${routePreview.tier} | ${routePreview.model_id}]\nPrompt: ${prompt}\n\nDeterministic Ground-Truth Floor (${cr.credit.jsonLogic_version}):\n• Obligor: ${cr.name} (${cr.ticker}) | S&P ${cr.credit.implied_sp_rating} | SNC ${cr.credit.snc_grade}\n• Leverage: ${cr.metrics.net_leverage_x}x | ICR: ${cr.metrics.stressed_icr_x}x | 1Y Blended PD: ${(cr.credit.blended_pd_1y * 100).toFixed(2)}%\n• Blended Target Price: $${cr.valuation.blended_target_price} (${cr.valuation.blended_upside_pct}%)\n• Provenance SHA-256: ${cr.provenance['afos:sha256']}`
      : `[${routePreview.tier}] Prompt received. Select an obligor in Studio A to ground deterministic synthesis.`;
    if (outEl) outEl.textContent = summary;
    bus.logAudit('INFO', 'SLM_INFERENCE_RUN', { tier: routePreview.tier, model: routePreview.model_id });
  });

  container.querySelector('#btn-slm-eval-all')?.addEventListener('click', () => {
    bus.state.slm.evalResults = fixtures.map((fx) => runDeterministicFixtureBaseline(fx, routePreview.tier));
    bus.logAudit('INFO', 'SLM_SMOKE_EVAL_RUN', { count: fixtures.length, tier: routePreview.tier });
    bus.emit('slm', bus.state.slm);
  });

  container.querySelectorAll('tr[data-fixture]').forEach((tr) => {
    tr.addEventListener('click', () => {
      bus.state.slm.selectedFixtureId = tr.getAttribute('data-fixture');
      bus.emit('slm', bus.state.slm);
    });
  });

  container.querySelector('#btn-score-custom')?.addEventListener('click', () => {
    try {
      const fx = JSON.parse(container.querySelector('#slm-fixture-json').value);
      const { score } = runDeterministicFixtureBaseline(fx, routePreview.tier);
      const outEl = container.querySelector('#slm-infer-out');
      if (outEl) outEl.textContent = `h_ver Verification (${fx.fixture_id}): ${score.h_ver_verdict} | Layer 0: ${score.layer0_status} | Layer 1: ${score.layer1_score} | Effective: ${score.effective_score}`;
    } catch (err) {
      const outEl = container.querySelector('#slm-infer-out');
      if (outEl) outEl.textContent = `JSON parse error in fixture editor: ${err.message}`;
    }
  });

  const bindLora = (id, key, isNum = true) => {
    container.querySelector(id)?.addEventListener('change', (e) => {
      bus.state.slm.loraConfig[key] = isNum ? Number(e.target.value) : e.target.value;
      bus.emit('slm', bus.state.slm);
    });
  };
  bindLora('#lora-params', 'modelParamsB');
  bindLora('#lora-bits', 'quantBits');
  bindLora('#lora-rank', 'rank');
  bindLora('#lora-method', 'method', false);

  container.querySelector('#slm-recipe')?.addEventListener('change', (e) => {
    bus.state.slm.selectedRecipeId = e.target.value;
    bus.emit('slm', bus.state.slm);
  });

  container.querySelector('#btn-dl-yaml')?.addEventListener('click', () => {
    downloadText(trainingPack.yaml, `afos_${activeRecipe?.id || 'train'}.yaml`, 'text/yaml');
  });
  container.querySelector('#btn-dl-sh')?.addEventListener('click', () => {
    downloadText(trainingPack.shellScript, `run_afos_${activeRecipe?.id || 'train'}.sh`, 'text/x-shellscript');
  });
  container.querySelector('#btn-dl-traces')?.addEventListener('click', () => {
    const content = trainingPack.jsonlTraces || JSON.stringify(fixtures[0] || {}) + '\n';
    downloadText(content, 'afos_verified_traces.jsonl', 'application/x-ndjson');
  });
}
