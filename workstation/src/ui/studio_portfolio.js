/**
 * Studio B UI — Portfolio Allocation, Budgeting, Web Worker Monte Carlo VaR/CVaR,
 * and Risk Limit-Breach Engine.
 */

import { runPortfolioSuite } from '../core/portfolio_engine.js';

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export async function renderStudioPortfolio(container, bus, { onNavigate }) {
  const macroShard = bus.state.shards.macro;
  if (!macroShard) {
    container.innerHTML = `<div class="card">No macro/portfolio shard loaded. Mount <code>shard_macro_portfolio.json.gz</code>.</div>`;
    return;
  }

  if (!bus.state.portfolio.holdings.length) {
    bus.state.portfolio.holdings = structuredClone(macroShard.asset_classes || []);
  }

  const limitsMap = macroShard.risk_limit_templates || {};
  const activeLimits = limitsMap[bus.state.portfolio.limitTemplate] || Object.values(limitsMap)[0] || {
    name: 'Default',
    max_single_issuer_pct: 25,
    max_sector_pct: 40,
    max_hy_bucket_pct: 15,
    max_ccc_bucket_pct: 5,
    max_var_95_1m_pct: 6.5,
    min_fortress_ballast_pct: 50,
  };

  const result = await runPortfolioSuite({
    holdings: bus.state.portfolio.holdings,
    strategy: bus.state.portfolio.strategy,
    limits: activeLimits,
    totalCapitalUsd: bus.state.portfolio.totalCapitalUsd,
    baseCorrMatrix: macroShard.correlation_matrix,
    mcPaths: bus.state.portfolio.mcPaths,
    mcSeed: bus.state.portfolio.mcSeed,
    budget: bus.state.portfolio.budget,
    asOfTs: macroShard.as_of_ts,
    useWorker: true,
    airGapActive: bus.state.governance.airGapActive,
    mnpiMode: bus.state.governance.mnpiMode,
  });

  bus.state.portfolio.lastOptimization = result;
  const maxHist = Math.max(1, ...result.monte_carlo.histogram.map((b) => b.count));

  container.innerHTML = `
    <div class="grid-sidebar">
      <div class="stack">
        <div class="card">
          <div class="card-title"><span>Optimizer & Risk Policy</span><span class="badge badge-info">${result.monte_carlo.worker_used ? 'WEB WORKER' : 'SYNC TIER 0'}</span></div>
          <div class="stack" style="gap:10px">
            <label class="field">Allocation Strategy
              <select id="pf-strategy">
                <option value="BARBELL_75_25" ${bus.state.portfolio.strategy === 'BARBELL_75_25' ? 'selected' : ''}>75/25 Fortress & Hunt Barbell</option>
                <option value="RISK_PARITY" ${bus.state.portfolio.strategy === 'RISK_PARITY' ? 'selected' : ''}>Equal Risk Contribution (Risk Parity)</option>
                <option value="MEAN_VARIANCE" ${bus.state.portfolio.strategy === 'MEAN_VARIANCE' ? 'selected' : ''}>Mean-Variance (Max Sharpe)</option>
              </select>
            </label>
            <label class="field">Risk Limit Regime
              <select id="pf-limits">
                ${Object.entries(limitsMap)
                  .map(([k, v]) => `<option value="${esc(k)}" ${k === bus.state.portfolio.limitTemplate ? 'selected' : ''}>${esc(v.name)}</option>`)
                  .join('')}
              </select>
            </label>
            <label class="field">Total Portfolio Capital (USD)
              <input type="number" id="pf-capital" min="10000" step="250000" value="${bus.state.portfolio.totalCapitalUsd}" />
            </label>
            <label class="field">Monte Carlo Paths: <strong class="mono">${bus.state.portfolio.mcPaths}</strong>
              <input type="range" id="pf-paths" min="500" max="5000" step="500" value="${bus.state.portfolio.mcPaths}" />
            </label>
            <div class="row">
              <button class="btn btn-primary" id="btn-pf-rerun">Re-Run VaR & Limits</button>
              <button class="btn" id="btn-pf-publish">Export to Studio C →</button>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>Cash-Flow & Budgeting Planner</span><span class="badge ${result.budget.meets_savings_target ? 'badge-ok' : 'badge-warn'}">${result.budget.savings_rate_pct}% Saved</span></div>
          <div class="stack" style="gap:8px">
            <label class="field">Monthly Inflow (USD)<input type="number" id="bud-inc" value="${bus.state.portfolio.budget.monthlyIncome}" /></label>
            <label class="field">Monthly Outflow (USD)<input type="number" id="bud-exp" value="${bus.state.portfolio.budget.monthlyExpenses}" /></label>
            <label class="field">Liquid Reserve (USD)<input type="number" id="bud-res" value="${bus.state.portfolio.budget.liquidReserve}" /></label>
            <div class="kpi-card">
              <div class="kpi-label">Runway / Annual Deployable</div>
              <div class="kpi-value">${result.budget.liquidity_runway_months} mo</div>
              <div class="kpi-sub">Surplus $${result.budget.monthly_surplus_usd.toLocaleString()}/mo · $${result.budget.annual_deployable_capital_usd.toLocaleString()}/yr</div>
            </div>
          </div>
        </div>
      </div>

      <div class="stack">
        <div class="card">
          <div class="row-between">
            <h2 style="margin:0;font-size:18px;">Portfolio Optimization & Tail Risk (${esc(result.strategy)})</h2>
            <span class="badge ${result.limits.status === 'PASS' ? 'badge-ok' : 'badge-danger'}">LIMITS: ${esc(result.limits.status)} (${result.limits.breach_count} Breaches)</span>
          </div>
          <div class="grid-4" style="margin-top:12px;">
            <div class="kpi-card">
              <div class="kpi-label">Expected Return / Vol</div>
              <div class="kpi-value">${result.metrics.expected_return_pct}% <span style="font-size:13px;color:var(--muted)">/ ${result.metrics.volatility_pct}%</span></div>
              <div class="kpi-sub">Sharpe Ratio: ${result.metrics.sharpe_ratio}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">1M 95% VaR / CVaR</div>
              <div class="kpi-value" style="color:var(--warn)">${result.monte_carlo.var95_pct}% <span style="font-size:13px;color:var(--muted)">/ ${result.monte_carlo.cvar95_pct}%</span></div>
              <div class="kpi-sub">$${result.metrics.var95_1m_usd.toLocaleString()} at risk</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Fortress Ballast / HY Bucket</div>
              <div class="kpi-value">${result.limits.summary.fortress_ballast_pct}% <span style="font-size:13px;color:var(--muted)">/ ${result.limits.summary.hy_bucket_pct}%</span></div>
              <div class="kpi-sub">Floor ${activeLimits.min_fortress_ballast_pct}% | HY Cap ${activeLimits.max_hy_bucket_pct}%</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Weighted 1Y Credit PD</div>
              <div class="kpi-value">${result.metrics.weighted_pd_1y_bps} bps</div>
              <div class="kpi-sub">99% VaR: ${result.monte_carlo.var99_pct}% (${result.monte_carlo.paths} paths)</div>
            </div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-title"><span>1-Month Monte Carlo Return Distribution</span><span class="mono">Seed ${result.monte_carlo.seed}</span></div>
            <div class="hist-wrap">
              ${result.monte_carlo.histogram
                .map((b) => {
                  const h = Math.max(4, Math.round((b.count / maxHist) * 100));
                  const isTail = b.bucket_pct <= -result.monte_carlo.var95_pct;
                  return `<div class="hist-bar ${isTail ? 'tail' : ''}" style="height:${h}%" title="${b.bucket_pct}% (${b.count} paths)"></div>`;
                })
                .join('')}
            </div>
            <div class="row-between" style="font-size:11px;color:var(--muted);font-family:var(--mono);margin-top:6px;">
              <span>Left Tail (Red = Beyond 95% VaR)</span>
              <span>Mean 1M: ${result.monte_carlo.expected_1m_pct}%</span>
            </div>
          </div>

          <div class="card">
            <div class="card-title"><span>Risk Limit Breach Monitor</span><span class="mono">${esc(activeLimits.name)}</span></div>
            ${
              result.limits.breaches.length === 0
                ? `<div class="badge badge-ok" style="padding:8px 12px;">ALL INSTITUTIONAL RISK LIMITS SATISFIED</div>`
                : `<div class="stack" style="gap:6px;">${result.limits.breaches
                    .map(
                      (b) => `<div class="kpi-card" style="border-color:var(--danger);">
                        <div class="row-between"><strong class="mono" style="color:#fca5a5">${esc(b.rule)}</strong><span class="badge badge-danger">${esc(b.severity)}</span></div>
                        <div style="font-size:12px;margin-top:3px;">${esc(b.message)}</div>
                      </div>`
                    )
                    .join('')}</div>`
            }
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>Target Allocations (${result.allocations.length} Positions)</span><span class="mono">sha256: ${esc(result.provenance['afos:sha256'].slice(0, 16))}…</span></div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Asset</th><th>Sleeve</th><th>Sector</th><th>Rating</th><th class="num">Weight</th><th class="num">Notional ($)</th><th class="num">Exp Ret</th><th class="num">Vol</th><th class="num">1Y PD</th></tr></thead>
              <tbody>
                ${result.allocations
                  .map(
                    (a) => `<tr>
                      <td><strong>${esc(a.id)}</strong></td>
                      <td>${esc(a.sleeve)}</td>
                      <td>${esc(a.sector)}</td>
                      <td class="mono">${esc(a.rating)}</td>
                      <td class="num">${a.weight_pct.toFixed(1)}%</td>
                      <td class="num">$${a.notional_usd.toLocaleString()}</td>
                      <td class="num">${a.expected_return_pct}%</td>
                      <td class="num">${a.vol_pct}%</td>
                      <td class="num">${a.pd_1y_bps} bps</td>
                    </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  `;

  container.querySelector('#pf-strategy')?.addEventListener('change', (e) => {
    bus.state.portfolio.strategy = e.target.value;
    bus.emit('portfolio', bus.state.portfolio);
  });
  container.querySelector('#pf-limits')?.addEventListener('change', (e) => {
    bus.state.portfolio.limitTemplate = e.target.value;
    bus.emit('portfolio', bus.state.portfolio);
  });
  container.querySelector('#pf-capital')?.addEventListener('change', (e) => {
    bus.state.portfolio.totalCapitalUsd = Math.max(10000, Number(e.target.value) || 10000000);
    bus.emit('portfolio', bus.state.portfolio);
  });
  container.querySelector('#pf-paths')?.addEventListener('change', (e) => {
    bus.state.portfolio.mcPaths = Number(e.target.value);
    bus.emit('portfolio', bus.state.portfolio);
  });
  const bindBud = (id, key) => {
    container.querySelector(id)?.addEventListener('change', (e) => {
      bus.state.portfolio.budget[key] = Number(e.target.value) || 0;
      bus.emit('portfolio', bus.state.portfolio);
    });
  };
  bindBud('#bud-inc', 'monthlyIncome');
  bindBud('#bud-exp', 'monthlyExpenses');
  bindBud('#bud-res', 'liquidReserve');

  container.querySelector('#btn-pf-rerun')?.addEventListener('click', () => {
    bus.recordProvenance(result.provenance);
    bus.emit('portfolio', bus.state.portfolio);
  });
  container.querySelector('#btn-pf-publish')?.addEventListener('click', () => {
    bus.recordProvenance(result.provenance);
    if (onNavigate) onNavigate('publishing');
  });
}
