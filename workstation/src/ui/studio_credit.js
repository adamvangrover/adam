/**
 * Studio A UI — Public Company Credit, Valuation, Target Price & LMT Waterfall.
 */

import { evaluateCompanyCredit } from '../core/credit_engine.js';

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function stalenessClass(badge) {
  if (badge === 'FRESH') return 'badge-ok';
  if (badge === 'STALE_T1') return 'badge-warn';
  return 'badge-danger';
}

export function renderStudioCredit(container, bus, { onNavigate, sampleDelta }) {
  const shard = bus.state.shards.corporates;
  const companies = shard?.companies || {};
  const tickers = Object.keys(companies).sort();
  if (!companies[bus.state.credit.selectedTicker] && tickers.length) {
    bus.state.credit.selectedTicker = tickers[0];
  }

  const company = companies[bus.state.credit.selectedTicker];
  if (!company) {
    container.innerHTML = `<div class="card">No corporate shard loaded. Mount <code>shard_corporates_credit.json.gz</code> via the header loader.</div>`;
    return;
  }

  const result = evaluateCompanyCredit(company, shard.pdil_rules, {
    sofrShiftBps: bus.state.credit.sofrShiftBps,
    ebitdaHaircutPct: bus.state.credit.ebitdaHaircutPct,
    lmtPrimingPct: bus.state.credit.lmtPrimingPct,
    referenceTs: bus.state.governance.referenceTs,
    airGapActive: bus.state.governance.airGapActive,
    mnpiMode: bus.state.governance.mnpiMode,
  });
  bus.state.credit.lastResult = result;

  const sncBadge = result.credit.snc_grade === 'PASS_WATCH' ? 'badge-ok' : result.credit.snc_grade === 'SPECIAL_MENTION' ? 'badge-warn' : 'badge-danger';
  const upsideColor = result.valuation.blended_upside_pct >= 0 ? 'var(--ok)' : 'var(--danger)';

  container.innerHTML = `
    <div class="grid-sidebar">
      <div class="stack">
        <div class="card">
          <div class="card-title">
            <span>Obligor Selector (${tickers.length} Loaded)</span>
            <span class="badge badge-info">TIER 0</span>
          </div>
          <div class="stack" style="gap:10px">
            <label class="field">Search / Select Public Company
              <input type="text" id="credit-search" placeholder="Filter ticker or name (e.g. BLTC, NVDA, MSFT)..." />
            </label>
            <select id="credit-ticker-select" size="8" style="font-family:var(--mono);font-size:12px;">
              ${tickers
                .map((t) => {
                  const c = companies[t];
                  return `<option value="${esc(t)}" ${t === result.ticker ? 'selected' : ''}>${esc(t.padEnd(11, ' '))} | ${esc(c.sp_rating_snapshot || 'NR')} | ${esc(c.name.slice(0, 26))}</option>`;
                })
                .join('')}
            </select>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>Deterministic Stress Controls</span><span class="badge">PDIL</span></div>
          <div class="stack" style="gap:10px">
            <label class="field">SOFR Parallel Shift: <strong class="mono">${bus.state.credit.sofrShiftBps >= 0 ? '+' : ''}${bus.state.credit.sofrShiftBps} bps</strong>
              <input type="range" id="stress-sofr" min="-150" max="400" step="25" value="${bus.state.credit.sofrShiftBps}" />
            </label>
            <label class="field">EBITDA Stress Haircut: <strong class="mono">-${bus.state.credit.ebitdaHaircutPct}%</strong>
              <input type="range" id="stress-ebitda" min="0" max="50" step="5" value="${bus.state.credit.ebitdaHaircutPct}" />
            </label>
            <label class="field">LMT Uptier / Dropdown Priming: <strong class="mono">${bus.state.credit.lmtPrimingPct}%</strong>
              <input type="range" id="stress-lmt" min="0" max="40" step="5" value="${bus.state.credit.lmtPrimingPct}" />
            </label>
            <div class="row">
              <button class="btn" id="btn-reset-stress">Reset Stress</button>
              ${sampleDelta ? `<button class="btn" id="btn-apply-delta">Apply Q4 Delta Patch</button>` : ''}
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>1-Click Cross-Studio Pipeline</span><span class="badge badge-info">AFOS_STATE</span></div>
          <div class="stack" style="gap:8px">
            <button class="btn btn-primary" id="btn-push-portfolio">Push PD & Target Price → Studio B Portfolio</button>
            <button class="btn btn-success" id="btn-push-publishing">Generate Memo / Deck → Studio C Publishing</button>
            <button class="btn" id="btn-push-slm">Export Verified Trace → Studio D SLM Foundry</button>
          </div>
        </div>
      </div>

      <div class="stack">
        <div class="card">
          <div class="row-between">
            <div>
              <h2 style="margin:0;font-size:19px;">${esc(result.name)} <span class="mono" style="color:var(--accent)">(${esc(result.ticker)})</span></h2>
              <div style="font-size:12px;color:var(--muted);margin-top:2px;">${esc(result.sector)} · ${esc(result.industry)} · Source: <code>${esc(company.source)}</code></div>
            </div>
            <div class="row">
              <span class="badge ${stalenessClass(result.staleness.badge)}" title="as_of_ts: ${esc(result.as_of_ts)}">${esc(result.staleness.label)}</span>
              <span class="badge ${sncBadge}">SNC: ${esc(result.credit.snc_grade)}</span>
              <span class="badge badge-info">${esc(result.credit.jsonLogic_version)}</span>
            </div>
          </div>

          <div class="grid-4" style="margin-top:12px;">
            <div class="kpi-card">
              <div class="kpi-label">Implied S&P / Moody's</div>
              <div class="kpi-value">${esc(result.credit.implied_sp_rating)} <span style="font-size:13px;color:var(--muted)">/ ${esc(result.credit.implied_moodys_rating)}</span></div>
              <div class="kpi-sub">Score ${result.credit.composite_score}/100 (Snap: ${esc(result.credit.snapshot_sp_rating)})</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Dual Obligor 1Y PD</div>
              <div class="kpi-value">${(result.credit.blended_pd_1y * 100).toFixed(2)}%</div>
              <div class="kpi-sub">Alpha ${(result.credit.pd_model_alpha_1y * 100).toFixed(2)}% | Merton ${(result.credit.pd_model_beta_merton_1y * 100).toFixed(2)}%</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Blended Target Price</div>
              <div class="kpi-value" style="color:${upsideColor}">$${result.valuation.blended_target_price.toFixed(2)}</div>
              <div class="kpi-sub">Spot $${result.valuation.current_price.toFixed(2)} (${result.valuation.blended_upside_pct >= 0 ? '+' : ''}${result.valuation.blended_upside_pct}%)</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Net Leverage / Stressed ICR</div>
              <div class="kpi-value">${result.metrics.net_leverage_x}x <span style="font-size:14px;color:var(--muted)">/ ${result.metrics.stressed_icr_x}x</span></div>
              <div class="kpi-sub">${result.credit.covenant_breach ? 'COVENANT BREACH' : `Headroom: Lev ${result.credit.lev_headroom_pct}%`}</div>
            </div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-title"><span>DCF & EV/EBITDA Valuation</span><span class="mono">WACC ${result.valuation.wacc_pct}% | g ${result.valuation.terminal_growth_pct}%</span></div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Year</th><th class="num">Projected FCF ($M)</th><th class="num">PV of FCF ($M)</th></tr></thead>
                <tbody>
                  ${result.valuation.projected_fcf
                    .map((r) => `<tr><td class="mono">Y${r.year}</td><td class="num">$${r.fcf.toLocaleString()}</td><td class="num">$${r.pv.toLocaleString()}</td></tr>`)
                    .join('')}
                  <tr><td><strong>DCF Equity Value / Share</strong></td><td class="num">EV $${result.valuation.dcf_ev_m.toLocaleString()}M</td><td class="num"><strong>$${result.valuation.dcf_target_price.toFixed(2)}</strong></td></tr>
                  <tr><td><strong>Comps (${result.valuation.peer_ev_ebitda}x EBITDA)</strong></td><td class="num">EV $${result.valuation.comps_ev_m.toLocaleString()}M</td><td class="num"><strong>$${result.valuation.comps_target_price.toFixed(2)}</strong></td></tr>
                </tbody>
              </table>
            </div>
            <div style="margin-top:10px;font-size:11px;color:var(--muted);">DCF Sensitivity Matrix (Rows: WACC -100 / 0 / +100 bps · Cols: Term g -50 / 0 / +50 bps)</div>
            <table style="margin-top:4px;">
              <thead><tr><th>WACC \\ g</th><th class="num">-50 bps</th><th class="num">Base</th><th class="num">+50 bps</th></tr></thead>
              <tbody>
                ${['-100 bps', 'Base', '+100 bps']
                  .map(
                    (lbl, i) =>
                      `<tr><td class="mono">${lbl}</td>${result.valuation.sensitivity_grid[i].map((v) => `<td class="num">$${v.toFixed(2)}</td>`).join('')}</tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>

          <div class="card">
            <div class="card-title">
              <span>LMT & APR Recovery Waterfall</span>
              <span class="badge ${result.waterfall.weighted_recovery_pct < 70 ? 'badge-danger' : 'badge-ok'}">Fulcrum: ${esc(result.waterfall.fulcrum_tranche)}</span>
            </div>
            <div class="row" style="margin-bottom:8px;font-size:11px;color:var(--muted);">
              <span>Reorg EV (${result.waterfall.distress_multiple}x): <strong class="mono">$${result.waterfall.reorg_ev_m.toLocaleString()}M</strong></span>
              <span>J.Crew Blocker: <strong class="mono">${result.credit.lmt_protections.j_crew_blocker ? 'YES' : 'NO'}</strong></span>
              <span>Serta Blocker: <strong class="mono">${result.credit.lmt_protections.serta_blocker ? 'YES' : 'NO'}</strong></span>
            </div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Tranche</th><th class="num">Claim ($M)</th><th class="num">Recovery</th><th>LMT Risk</th></tr></thead>
                <tbody>
                  ${result.waterfall.tranches
                    .map(
                      (t) => `<tr>
                        <td>${esc(t.name)} ${t.fulcrum ? '<span class="badge badge-warn">FULCRUM</span>' : ''}</td>
                        <td class="num">$${t.claim_m.toLocaleString()}</td>
                        <td class="num">
                          <div>${t.recovery_pct}%</div>
                          <div class="bar-track"><div class="bar-fill ${t.recovery_pct < 60 ? 'warn' : ''}" style="width:${t.recovery_pct}%"></div></div>
                        </td>
                        <td class="mono">${esc(t.lmt_risk)}</td>
                      </tr>`
                    )
                    .join('')}
                </tbody>
              </table>
            </div>
            <div style="margin-top:10px;font-size:11px;color:var(--muted);font-family:var(--mono);">
              as_of_ts: ${esc(result.as_of_ts)} | model_id: DETERMINISTIC | sha256: ${esc(result.provenance['afos:sha256'].slice(0, 20))}…
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  // Wire controls
  const searchEl = container.querySelector('#credit-search');
  const selectEl = container.querySelector('#credit-ticker-select');
  searchEl?.addEventListener('input', () => {
    const q = searchEl.value.trim().toLowerCase();
    for (const opt of selectEl.options) {
      opt.hidden = q ? !opt.textContent.toLowerCase().includes(q) : false;
    }
  });
  selectEl?.addEventListener('change', () => {
    bus.state.credit.selectedTicker = selectEl.value;
    bus.emit('credit', bus.state.credit);
  });

  const bindRange = (id, key) => {
    container.querySelector(id)?.addEventListener('input', (e) => {
      bus.state.credit[key] = Number(e.target.value);
      bus.emit('credit', bus.state.credit);
    });
  };
  bindRange('#stress-sofr', 'sofrShiftBps');
  bindRange('#stress-ebitda', 'ebitdaHaircutPct');
  bindRange('#stress-lmt', 'lmtPrimingPct');

  container.querySelector('#btn-reset-stress')?.addEventListener('click', () => {
    bus.state.credit.sofrShiftBps = 0;
    bus.state.credit.ebitdaHaircutPct = 0;
    bus.state.credit.lmtPrimingPct = 0;
    bus.emit('credit', bus.state.credit);
  });

  container.querySelector('#btn-apply-delta')?.addEventListener('click', () => {
    if (sampleDelta) {
      bus.applyDeltaToCorporates(sampleDelta);
    }
  });

  container.querySelector('#btn-push-portfolio')?.addEventListener('click', () => {
    bus.recordProvenance(result.provenance);
    bus.pushCreditToPortfolio(result);
    if (onNavigate) onNavigate('portfolio');
  });

  container.querySelector('#btn-push-publishing')?.addEventListener('click', () => {
    bus.recordProvenance(result.provenance);
    bus.state.publishing.title = `${result.name} (${result.ticker}) — Credit IC Memo & Target Price`;
    bus.state.publishing.customThesis = `Implied ${result.credit.implied_sp_rating} (SNC ${result.credit.snc_grade}), blended 1Y PD ${(result.credit.blended_pd_1y * 100).toFixed(2)}%, blended target price $${result.valuation.blended_target_price} (${result.valuation.blended_upside_pct}% vs spot). Fulcrum tranche: ${result.waterfall.fulcrum_tranche}.`;
    if (onNavigate) onNavigate('publishing');
  });

  container.querySelector('#btn-push-slm')?.addEventListener('click', () => {
    bus.recordProvenance(result.provenance);
    bus.pushTraceToSlmFoundry({
      studio: 'Studio A (Credit)',
      ticker: result.ticker,
      as_of_ts: result.as_of_ts,
      prompt: `Underwrite ${result.name} (${result.ticker}) under SOFR ${result.inputs.sofr_shift_bps}bps, EBITDA haircut -${result.inputs.ebitda_haircut_pct}%, LMT priming ${result.inputs.lmt_priming_pct}%.`,
      response: `Implied rating ${result.credit.implied_sp_rating}, SNC ${result.credit.snc_grade}, 1Y PD ${(result.credit.blended_pd_1y * 100).toFixed(2)}%, target $${result.valuation.blended_target_price}, fulcrum ${result.waterfall.fulcrum_tranche} (${result.credit.jsonLogic_version}).`,
      summary: { rating: result.credit.implied_sp_rating, snc: result.credit.snc_grade, pd: result.credit.blended_pd_1y, target: result.valuation.blended_target_price },
      provenance: result.provenance,
    });
    if (onNavigate) onNavigate('slm');
  });
}
