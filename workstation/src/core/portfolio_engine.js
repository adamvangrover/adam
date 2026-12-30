/**
 * Studio B — Deterministic Portfolio Allocation, Budgeting, Web Worker Monte Carlo VaR/CVaR,
 * and Concentration & Limit-Breach Engine.
 */

import { buildProvO } from './state_bus.js';

/**
 * Deterministic Mulberry32 PRNG for reproducible Monte Carlo simulations across devices.
 */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function buildCovarianceMatrix(holdings, baseCorrMatrix = null) {
  const n = holdings.length;
  const cov = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let rho = i === j ? 1.0 : 0.25;
      if (baseCorrMatrix && i < baseCorrMatrix.length && j < baseCorrMatrix[i].length) {
        rho = baseCorrMatrix[i][j];
      } else if (i !== j) {
        if (holdings[i].sleeve === 'Convex Hedge' || holdings[j].sleeve === 'Convex Hedge') rho = -0.45;
        else if (holdings[i].sleeve === 'Fortress Ballast' || holdings[j].sleeve === 'Fortress Ballast') rho = 0.08;
        else if (holdings[i].sector === holdings[j].sector) rho = 0.65;
        else rho = 0.35;
      }
      cov[i][j] = rho * (holdings[i].vol || 0.2) * (holdings[j].vol || 0.2);
    }
  }
  return cov;
}

export function choleskyDecomposition(mat) {
  const n = mat.length;
  const L = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = 0;
      for (let k = 0; k < j; k++) sum += L[i][k] * L[j][k];
      if (i === j) {
        const diag = mat[i][i] - sum;
        L[i][j] = Math.sqrt(Math.max(1e-8, diag));
      } else {
        L[i][j] = L[j][j] > 1e-8 ? (mat[i][j] - sum) / L[j][j] : 0;
      }
    }
  }
  return L;
}

export function portfolioStats(weights, holdings, cov, rf = 0.043) {
  let expRet = 0;
  let variance = 0;
  for (let i = 0; i < holdings.length; i++) {
    expRet += weights[i] * (holdings[i].expected_return || 0.06);
    for (let j = 0; j < holdings.length; j++) {
      variance += weights[i] * weights[j] * cov[i][j];
    }
  }
  const vol = Math.sqrt(Math.max(1e-8, variance));
  const sharpe = (expRet - rf) / vol;
  return { expected_return: expRet, volatility: vol, sharpe };
}

/**
 * Optimize weights according to strategy:
 * - MEAN_VARIANCE: Projected gradient ascent on Sharpe ratio (long-only, capped 35% per asset)
 * - RISK_PARITY: Inverse-volatility / equal risk contribution iterations
 * - BARBELL_75_25: 75% Fortress Ballast / 25% Convex Hunt & Secular Equity
 */
export function optimizePortfolio(holdings, strategy = 'BARBELL_75_25', baseCorrMatrix = null) {
  const n = holdings.length;
  if (n === 0) return [];
  const cov = buildCovarianceMatrix(holdings, baseCorrMatrix);
  let w = new Array(n).fill(1 / n);

  if (strategy === 'BARBELL_75_25') {
    const ballastIdx = [];
    const huntIdx = [];
    holdings.forEach((h, i) => {
      if (h.sleeve === 'Fortress Ballast') ballastIdx.push(i);
      else huntIdx.push(i);
    });
    w = new Array(n).fill(0);
    if (ballastIdx.length && huntIdx.length) {
      ballastIdx.forEach((i) => { w[i] = 0.75 / ballastIdx.length; });
      // Weight hunt sleeve inversely by vol tilted by expected return
      const scores = huntIdx.map((i) => Math.max(0.01, (holdings[i].expected_return || 0.06) / Math.max(0.05, holdings[i].vol || 0.2)));
      const scoreSum = scores.reduce((s, v) => s + v, 0) || 1;
      huntIdx.forEach((idx, k) => { w[idx] = 0.25 * (scores[k] / scoreSum); });
    } else {
      w = new Array(n).fill(1 / n);
    }
  } else if (strategy === 'RISK_PARITY') {
    w = holdings.map((h) => 1 / Math.max(0.01, h.vol || 0.15));
    let sum = w.reduce((s, v) => s + v, 0) || 1;
    w = w.map((v) => v / sum);
    // 25 multiplicative ERC updates
    for (let iter = 0; iter < 25; iter++) {
      const mrc = new Array(n).fill(0);
      let portVar = 0;
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) mrc[i] += cov[i][j] * w[j];
        portVar += w[i] * mrc[i];
      }
      const targetRc = portVar / n;
      for (let i = 0; i < n; i++) {
        const rc = w[i] * mrc[i];
        if (rc > 1e-10) w[i] *= Math.pow(targetRc / rc, 0.35);
      }
      sum = w.reduce((s, v) => s + v, 0) || 1;
      w = w.map((v) => v / sum);
    }
  } else {
    // MEAN_VARIANCE (Tangency / Max-Sharpe projected gradient with 35% cap)
    const rf = 0.043;
    const cap = Math.max(0.35, 1.05 / n);
    for (let iter = 0; iter < 120; iter++) {
      const stats = portfolioStats(w, holdings, cov, rf);
      const excess = stats.expected_return - rf;
      const grad = new Array(n).fill(0);
      for (let i = 0; i < n; i++) {
        let covW = 0;
        for (let j = 0; j < n; j++) covW += cov[i][j] * w[j];
        const rEx = (holdings[i].expected_return || 0.06) - rf;
        grad[i] = (rEx * stats.volatility - (excess * covW) / stats.volatility) / (stats.volatility * stats.volatility);
      }
      const step = 0.025 / (1 + iter * 0.02);
      w = w.map((wi, i) => Math.max(0.01, Math.min(cap, wi + step * grad[i])));
      const sum = w.reduce((s, v) => s + v, 0) || 1;
      w = w.map((v) => v / sum);
    }
  }

  return w.map((v) => +v.toFixed(4));
}

/**
 * Deterministic Monte Carlo VaR & CVaR (1-month horizon, 21 trading days).
 */
export function runMonteCarloVaR({ holdings, weights, cov, paths = 1500, seed = 20261125, horizonYears = 1 / 12 }) {
  const n = holdings.length;
  if (n === 0) {
    return { var95_pct: 0, cvar95_pct: 0, var99_pct: 0, cvar99_pct: 0, paths: 0, histogram: [], worker_used: false };
  }
  const L = choleskyDecomposition(cov);
  const rand = mulberry32(seed);
  const dt = horizonYears;
  const sqrtDt = Math.sqrt(dt);
  const returns = new Float64Array(paths);

  for (let p = 0; p < paths; p++) {
    const z = new Float64Array(n);
    for (let i = 0; i < n; i += 2) {
      const u1 = Math.max(1e-12, rand());
      const u2 = rand();
      const mag = Math.sqrt(-2.0 * Math.log(u1));
      z[i] = mag * Math.cos(2 * Math.PI * u2);
      if (i + 1 < n) z[i + 1] = mag * Math.sin(2 * Math.PI * u2);
    }
    let portRet = 0;
    for (let i = 0; i < n; i++) {
      let corrShock = 0;
      for (let k = 0; k <= i; k++) corrShock += L[i][k] * z[k];
      const mu = holdings[i].expected_return || 0.06;
      portRet += weights[i] * (mu * dt + corrShock * sqrtDt);
    }
    returns[p] = portRet;
  }

  const sorted = Array.from(returns).sort((a, b) => a - b);
  const idx95 = Math.max(0, Math.floor(0.05 * paths));
  const idx99 = Math.max(0, Math.floor(0.01 * paths));
  const var95 = Math.max(0, -sorted[idx95]);
  const var99 = Math.max(0, -sorted[idx99]);
  const cvar95 = Math.max(0, -(sorted.slice(0, Math.max(1, idx95)).reduce((s, v) => s + v, 0) / Math.max(1, idx95)));
  const cvar99 = Math.max(0, -(sorted.slice(0, Math.max(1, idx99)).reduce((s, v) => s + v, 0) / Math.max(1, idx99)));

  // 12-bin histogram for sparkline rendering
  const minR = sorted[0];
  const maxR = sorted[sorted.length - 1];
  const bins = 12;
  const span = Math.max(1e-6, maxR - minR);
  const counts = new Array(bins).fill(0);
  for (const r of sorted) {
    const b = Math.min(bins - 1, Math.floor(((r - minR) / span) * bins));
    counts[b]++;
  }

  return {
    var95_pct: +(var95 * 100).toFixed(2),
    cvar95_pct: +(cvar95 * 100).toFixed(2),
    var99_pct: +(var99 * 100).toFixed(2),
    cvar99_pct: +(cvar99 * 100).toFixed(2),
    expected_1m_pct: +((sorted.reduce((s, v) => s + v, 0) / paths) * 100).toFixed(2),
    paths,
    seed,
    histogram: counts.map((c, i) => ({
      bucket_pct: +((minR + ((i + 0.5) / bins) * span) * 100).toFixed(2),
      count: c,
    })),
    worker_used: false,
  };
}

/**
 * Browser Web Worker execution wrapper for Monte Carlo VaR/CVaR (with transparent sync fallback).
 */
export async function runMonteCarloVaRAsync(params) {
  if (typeof Worker === 'undefined' || typeof Blob === 'undefined' || typeof URL === 'undefined') {
    return runMonteCarloVaR(params);
  }
  const workerSrc = `
    function mulberry32(seed){let a=seed>>>0;return function(){a|=0;a=(a+0x6d2b79f5)|0;let t=Math.imul(a^(a>>>15),1|a);t=(t+Math.imul(t^(t>>>7),61|t))^t;return((t^(t>>>14))>>>0)/4294967296;};}
    function chol(m){const n=m.length,L=Array.from({length:n},()=>new Array(n).fill(0));for(let i=0;i<n;i++){for(let j=0;j<=i;j++){let s=0;for(let k=0;k<j;k++)s+=L[i][k]*L[j][k];L[i][j]=i===j?Math.sqrt(Math.max(1e-8,m[i][i]-s)):(L[j][j]>1e-8?(m[i][j]-s)/L[j][j]:0);}}return L;}
    self.onmessage = function(e){
      const {holdings,weights,cov,paths,seed,horizonYears} = e.data;
      const n=holdings.length, L=chol(cov), rand=mulberry32(seed), dt=horizonYears, sq=Math.sqrt(dt);
      const rets=new Float64Array(paths);
      for(let p=0;p<paths;p++){
        const z=new Float64Array(n);
        for(let i=0;i<n;i+=2){const u1=Math.max(1e-12,rand()),u2=rand(),m=Math.sqrt(-2*Math.log(u1));z[i]=m*Math.cos(2*Math.PI*u2);if(i+1<n)z[i+1]=m*Math.sin(2*Math.PI*u2);}
        let pr=0;
        for(let i=0;i<n;i++){let cs=0;for(let k=0;k<=i;k++)cs+=L[i][k]*z[k];pr+=weights[i]*((holdings[i].expected_return||0.06)*dt+cs*sq);}
        rets[p]=pr;
      }
      const sorted=Array.from(rets).sort((a,b)=>a-b);
      const i95=Math.max(0,Math.floor(0.05*paths)), i99=Math.max(0,Math.floor(0.01*paths));
      const v95=Math.max(0,-sorted[i95]), v99=Math.max(0,-sorted[i99]);
      const cv95=Math.max(0,-(sorted.slice(0,Math.max(1,i95)).reduce((s,v)=>s+v,0)/Math.max(1,i95)));
      const cv99=Math.max(0,-(sorted.slice(0,Math.max(1,i99)).reduce((s,v)=>s+v,0)/Math.max(1,i99)));
      const minR=sorted[0], maxR=sorted[sorted.length-1], bins=12, span=Math.max(1e-6,maxR-minR), counts=new Array(bins).fill(0);
      for(const r of sorted){counts[Math.min(bins-1,Math.floor(((r-minR)/span)*bins))]++;}
      self.postMessage({
        var95_pct:+(v95*100).toFixed(2), cvar95_pct:+(cv95*100).toFixed(2),
        var99_pct:+(v99*100).toFixed(2), cvar99_pct:+(cv99*100).toFixed(2),
        expected_1m_pct:+((sorted.reduce((s,v)=>s+v,0)/paths)*100).toFixed(2),
        paths, seed, worker_used:true,
        histogram:counts.map((c,i)=>({bucket_pct:+((minR+((i+0.5)/bins)*span)*100).toFixed(2),count:c}))
      });
    };
  `;
  return new Promise((resolve) => {
    try {
      const blob = new Blob([workerSrc], { type: 'application/javascript' });
      const url = URL.createObjectURL(blob);
      const worker = new Worker(url);
      const timer = setTimeout(() => {
        worker.terminate();
        URL.revokeObjectURL(url);
        resolve(runMonteCarloVaR(params));
      }, 2500);
      worker.onmessage = (ev) => {
        clearTimeout(timer);
        worker.terminate();
        URL.revokeObjectURL(url);
        resolve(ev.data);
      };
      worker.onerror = () => {
        clearTimeout(timer);
        worker.terminate();
        URL.revokeObjectURL(url);
        resolve(runMonteCarloVaR(params));
      };
      worker.postMessage({ ...params, horizonYears: params.horizonYears || 1 / 12 });
    } catch {
      resolve(runMonteCarloVaR(params));
    }
  });
}

/**
 * Evaluate issuer, sector, rating bucket, ballast, and VaR risk limits.
 */
export function evaluateRiskLimits(holdings, weights, limits, var95Pct) {
  const breaches = [];
  const sectorMap = {};
  let hyPct = 0;
  let cccPct = 0;
  let ballastPct = 0;
  let maxIssuer = { id: '', pct: 0 };

  holdings.forEach((h, i) => {
    const pct = (weights[i] || 0) * 100;
    if (pct > maxIssuer.pct) maxIssuer = { id: h.id, pct };
    const sec = h.sector || 'Other';
    sectorMap[sec] = (sectorMap[sec] || 0) + pct;
    const rating = String(h.rating || 'BBB');
    if (/^(BB|B|CCC|CC|C|D)/.test(rating)) hyPct += pct;
    if (/^(CCC|CC|C|D)/.test(rating)) cccPct += pct;
    if (h.sleeve === 'Fortress Ballast') ballastPct += pct;

    if (pct > limits.max_single_issuer_pct) {
      breaches.push({
        rule: 'MAX_SINGLE_ISSUER',
        severity: 'HIGH',
        entity: h.id,
        actual: +pct.toFixed(1),
        limit: limits.max_single_issuer_pct,
        message: `${h.id} weight ${pct.toFixed(1)}% exceeds ${limits.max_single_issuer_pct}% single-issuer cap.`,
      });
    }
  });

  for (const [sec, pct] of Object.entries(sectorMap)) {
    if (pct > limits.max_sector_pct) {
      breaches.push({
        rule: 'MAX_SECTOR_CONCENTRATION',
        severity: 'MEDIUM',
        entity: sec,
        actual: +pct.toFixed(1),
        limit: limits.max_sector_pct,
        message: `Sector "${sec}" at ${pct.toFixed(1)}% exceeds ${limits.max_sector_pct}% limit.`,
      });
    }
  }
  if (hyPct > limits.max_hy_bucket_pct) {
    breaches.push({
      rule: 'MAX_HY_BUCKET',
      severity: 'HIGH',
      entity: 'HY_BUCKET',
      actual: +hyPct.toFixed(1),
      limit: limits.max_hy_bucket_pct,
      message: `High-Yield exposure ${hyPct.toFixed(1)}% exceeds ${limits.max_hy_bucket_pct}% cap.`,
    });
  }
  if (cccPct > limits.max_ccc_bucket_pct) {
    breaches.push({
      rule: 'MAX_CCC_BUCKET',
      severity: 'CRITICAL',
      entity: 'CCC_BUCKET',
      actual: +cccPct.toFixed(1),
      limit: limits.max_ccc_bucket_pct,
      message: `CCC/Distressed exposure ${cccPct.toFixed(1)}% exceeds ${limits.max_ccc_bucket_pct}% cap.`,
    });
  }
  if (var95Pct > limits.max_var_95_1m_pct) {
    breaches.push({
      rule: 'MAX_VAR_95_1M',
      severity: 'HIGH',
      entity: 'PORTFOLIO_VAR',
      actual: +var95Pct.toFixed(2),
      limit: limits.max_var_95_1m_pct,
      message: `1M 95% VaR (${var95Pct.toFixed(2)}%) breaches ${limits.max_var_95_1m_pct}% limit.`,
    });
  }
  if (ballastPct < limits.min_fortress_ballast_pct) {
    breaches.push({
      rule: 'MIN_FORTRESS_BALLAST',
      severity: 'MEDIUM',
      entity: 'FORTRESS_BALLAST',
      actual: +ballastPct.toFixed(1),
      limit: limits.min_fortress_ballast_pct,
      message: `Fortress Ballast ${ballastPct.toFixed(1)}% is below ${limits.min_fortress_ballast_pct}% floor.`,
    });
  }

  return {
    status: breaches.length === 0 ? 'PASS' : 'BREACH',
    breach_count: breaches.length,
    breaches,
    summary: {
      max_issuer: maxIssuer,
      sector_exposure_pct: Object.fromEntries(Object.entries(sectorMap).map(([k, v]) => [k, +v.toFixed(1)])),
      hy_bucket_pct: +hyPct.toFixed(1),
      ccc_bucket_pct: +cccPct.toFixed(1),
      fortress_ballast_pct: +ballastPct.toFixed(1),
    },
  };
}

export function evaluateBudgetPlan(budget) {
  const income = Math.max(0, Number(budget.monthlyIncome || 0));
  const expenses = Math.max(0, Number(budget.monthlyExpenses || 0));
  const reserve = Math.max(0, Number(budget.liquidReserve || 0));
  const monthlySurplus = income - expenses;
  const savingsRatePct = income > 0 ? +((monthlySurplus / income) * 100).toFixed(1) : 0;
  const runwayMonths = expenses > 0 ? +(reserve / expenses).toFixed(1) : 999;
  const annualDeployable = Math.max(0, monthlySurplus * 12);
  return {
    monthly_surplus_usd: +monthlySurplus.toFixed(0),
    savings_rate_pct: savingsRatePct,
    liquidity_runway_months: runwayMonths,
    annual_deployable_capital_usd: +annualDeployable.toFixed(0),
    meets_savings_target: savingsRatePct >= (budget.targetSavingsPct || 30),
  };
}

export async function runPortfolioSuite({
  holdings,
  strategy = 'BARBELL_75_25',
  limits,
  totalCapitalUsd = 10000000,
  baseCorrMatrix = null,
  mcPaths = 1500,
  mcSeed = 20261125,
  budget = null,
  asOfTs = '2026-11-25T16:00:00Z',
  useWorker = true,
  airGapActive = false,
  mnpiMode = false,
}) {
  const cov = buildCovarianceMatrix(holdings, baseCorrMatrix);
  const weights = optimizePortfolio(holdings, strategy, baseCorrMatrix);
  const stats = portfolioStats(weights, holdings, cov);
  const mc = useWorker
    ? await runMonteCarloVaRAsync({ holdings, weights, cov, paths: mcPaths, seed: mcSeed })
    : runMonteCarloVaR({ holdings, weights, cov, paths: mcPaths, seed: mcSeed });
  const limitCheck = evaluateRiskLimits(holdings, weights, limits, mc.var95_pct);
  const budgetPlan = budget ? evaluateBudgetPlan(budget) : null;

  const weightedPd1y = holdings.reduce((s, h, i) => s + (weights[i] || 0) * (h.pd_1y || 0.002), 0);

  const corePayload = {
    strategy,
    as_of_ts: asOfTs,
    total_capital_usd: totalCapitalUsd,
    allocations: holdings.map((h, i) => ({
      id: h.id,
      name: h.name,
      sleeve: h.sleeve,
      sector: h.sector,
      rating: h.rating,
      weight_pct: +(weights[i] * 100).toFixed(2),
      notional_usd: Math.round(weights[i] * totalCapitalUsd),
      expected_return_pct: +((h.expected_return || 0) * 100).toFixed(2),
      vol_pct: +((h.vol || 0) * 100).toFixed(2),
      pd_1y_bps: Math.round((h.pd_1y || 0) * 10000),
    })),
    metrics: {
      expected_return_pct: +(stats.expected_return * 100).toFixed(2),
      volatility_pct: +(stats.volatility * 100).toFixed(2),
      sharpe_ratio: +stats.sharpe.toFixed(2),
      weighted_pd_1y_bps: Math.round(weightedPd1y * 10000),
      var95_1m_usd: Math.round((mc.var95_pct / 100) * totalCapitalUsd),
      cvar95_1m_usd: Math.round((mc.cvar95_pct / 100) * totalCapitalUsd),
    },
    monte_carlo: mc,
    limits: limitCheck,
    budget: budgetPlan,
  };

  const provenance = buildProvO({
    artifactType: `portfolio_${strategy.toLowerCase()}`,
    asOfTs,
    dataSource: 'shard_macro_portfolio.json.gz',
    routingTier: 'TIER_0_OFFLINE_DETERMINISTIC',
    modelId: 'DETERMINISTIC',
    payload: corePayload,
    airGapActive,
    mnpiMode,
  });

  return { ...corePayload, provenance };
}
