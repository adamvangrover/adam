/**
 * Studio A — Tier 0 Deterministic Credit, Valuation, Target Price & LMT Waterfall Engine.
 * Enforces AFOS-UWR-01 dual obligor-level PD (Model Alpha Scorecard + Model Beta Merton),
 * PDIL JSONLogic SNC grading (pdil_v30.next.2026-11-25), 5Y DCF + EV/EBITDA comps,
 * LMT priming/dropdown recovery waterfall, and explicit bitemporal staleness stamping.
 */

import { evaluatePdilRule } from './jsonlogic.js';
import { buildProvO, computeStaleness } from './state_bus.js';

function normCdf(x) {
  // Abramowitz & Stegun 7.1.26 rational approximation (deterministic, max err 1.5e-7)
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x) / Math.SQRT2;
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return 0.5 * (1.0 + sign * y);
}

const RATING_LADDER = [
  { minScore: 95, sp: 'AAA', moodys: 'Aaa', pd: 0.0002, spread: 42 },
  { minScore: 90, sp: 'AA+', moodys: 'Aa1', pd: 0.0003, spread: 48 },
  { minScore: 85, sp: 'AA', moodys: 'Aa2', pd: 0.0004, spread: 55 },
  { minScore: 80, sp: 'AA-', moodys: 'Aa3', pd: 0.0006, spread: 65 },
  { minScore: 75, sp: 'A+', moodys: 'A1', pd: 0.0009, spread: 75 },
  { minScore: 70, sp: 'A', moodys: 'A2', pd: 0.0014, spread: 88 },
  { minScore: 65, sp: 'A-', moodys: 'A3', pd: 0.0020, spread: 102 },
  { minScore: 60, sp: 'BBB+', moodys: 'Baa1', pd: 0.0030, spread: 125 },
  { minScore: 55, sp: 'BBB', moodys: 'Baa2', pd: 0.0045, spread: 152 },
  { minScore: 50, sp: 'BBB-', moodys: 'Baa3', pd: 0.0068, spread: 195 },
  { minScore: 45, sp: 'BB+', moodys: 'Ba1', pd: 0.0110, spread: 265 },
  { minScore: 40, sp: 'BB', moodys: 'Ba2', pd: 0.0165, spread: 320 },
  { minScore: 35, sp: 'BB-', moodys: 'Ba3', pd: 0.0240, spread: 385 },
  { minScore: 30, sp: 'B+', moodys: 'B1', pd: 0.0360, spread: 455 },
  { minScore: 25, sp: 'B', moodys: 'B2', pd: 0.0520, spread: 540 },
  { minScore: 20, sp: 'B-', moodys: 'B3', pd: 0.0740, spread: 640 },
  { minScore: 15, sp: 'CCC+', moodys: 'Caa1', pd: 0.1150, spread: 820 },
  { minScore: 10, sp: 'CCC', moodys: 'Caa2', pd: 0.1750, spread: 1050 },
  { minScore: 5, sp: 'CC', moodys: 'Ca', pd: 0.2800, spread: 1800 },
  { minScore: 0, sp: 'D', moodys: 'D', pd: 0.9900, spread: 3500 },
];

export function scoreToRating(score) {
  const clamped = Math.max(0, Math.min(100, score));
  for (const row of RATING_LADDER) {
    if (clamped >= row.minScore) return row;
  }
  return RATING_LADDER[RATING_LADDER.length - 1];
}

/**
 * Compute deterministic 5-year DCF + EV/EBITDA comps target price.
 */
export function runValuation(company, overrides = {}) {
  const fin = company.financials_m;
  const assump = { ...company.valuation_assumptions, ...overrides };
  const ebitdaHaircut = (overrides.ebitdaHaircutPct || 0) / 100;
  const adjEbitda = fin.ebitda * (1 - ebitdaHaircut);
  const adjFcf = Math.max(fin.fcf * (1 - ebitdaHaircut * 1.35), adjEbitda * 0.15);
  const g = assump.growth_rate ?? 0.06;
  const wacc = Math.max(0.045, (assump.wacc ?? 0.085) + ((overrides.sofrShiftBps || 0) / 10000) * 0.6);
  const tg = Math.min(wacc - 0.015, assump.terminal_growth ?? 0.025);

  const projectedFcf = [];
  let pvFcf = 0;
  for (let yr = 1; yr <= 5; yr++) {
    const fadeG = g * (1 - (yr - 1) * 0.10) + tg * ((yr - 1) * 0.10);
    const prev = yr === 1 ? adjFcf : projectedFcf[yr - 1 - 1].fcf;
    const fcfYr = prev * (1 + fadeG);
    const df = Math.pow(1 + wacc, yr);
    const pv = fcfYr / df;
    pvFcf += pv;
    projectedFcf.push({ year: yr, fcf: +fcfYr.toFixed(1), pv: +pv.toFixed(1) });
  }
  const fcf5 = projectedFcf[4].fcf;
  const terminalVal = (fcf5 * (1 + tg)) / Math.max(0.015, wacc - tg);
  const pvTerminal = terminalVal / Math.pow(1 + wacc, 5);
  const dcfEv = pvFcf + pvTerminal;
  const netDebt = fin.total_debt - fin.cash;
  const dcfEquity = Math.max(0, dcfEv - netDebt);
  const shares = Math.max(1, company.shares_m || 100);
  const dcfTargetPrice = dcfEquity / shares;

  const peerMult = assump.peer_ev_ebitda ?? 11.5;
  const compsEv = Math.max(0, adjEbitda * peerMult);
  const compsEquity = Math.max(0, compsEv - netDebt);
  const compsTargetPrice = compsEquity / shares;

  const blendedTargetPrice = dcfTargetPrice * 0.6 + compsTargetPrice * 0.4;
  const currentPrice = company.price || 1;
  const blendedUpsidePct = ((blendedTargetPrice - currentPrice) / currentPrice) * 100;

  // Sensitivity 3x3 grid (WACC -100/0/+100 bps vs Terminal Growth -50/0/+50 bps)
  const sensitivity = [-0.01, 0, 0.01].map((dw) =>
    [-0.005, 0, 0.005].map((dtg) => {
      const w = Math.max(0.045, wacc + dw);
      const t = Math.min(w - 0.015, tg + dtg);
      const tv = (fcf5 * (1 + t)) / Math.max(0.015, w - t);
      const ev = pvFcf + tv / Math.pow(1 + w, 5);
      return +(Math.max(0, ev - netDebt) / shares).toFixed(2);
    })
  );

  return {
    current_price: +currentPrice.toFixed(2),
    dcf_ev_m: +dcfEv.toFixed(1),
    dcf_target_price: +dcfTargetPrice.toFixed(2),
    comps_ev_m: +compsEv.toFixed(1),
    comps_target_price: +compsTargetPrice.toFixed(2),
    blended_target_price: +blendedTargetPrice.toFixed(2),
    blended_upside_pct: +blendedUpsidePct.toFixed(2),
    wacc_pct: +(wacc * 100).toFixed(2),
    terminal_growth_pct: +(tg * 100).toFixed(2),
    peer_ev_ebitda: peerMult,
    projected_fcf: projectedFcf,
    sensitivity_grid: sensitivity,
  };
}

/**
 * LMT / APR Capital Structure Recovery Waterfall.
 * Models distressed enterprise value (reorg multiple * stressed EBITDA) plus optional
 * LMT uptier/dropdown priming leakage (lmtPrimingPct) carving value out of non-participating 1L/2L tranches.
 */
export function runLmtWaterfall(company, { ebitdaHaircutPct = 0, lmtPrimingPct = 0, distressMultiple = 5.5 } = {}) {
  const fin = company.financials_m;
  const stressedEbitda = Math.max(1, fin.ebitda * (1 - ebitdaHaircutPct / 100));
  const reorgEv = stressedEbitda * distressMultiple + fin.cash * 0.6;
  const adminFees = reorgEv * 0.04;
  let distributable = Math.max(0, reorgEv - adminFees);

  // LMT priming / IP dropdown carve-out creates a synthetic Super-Senior Priming Tranche
  const tranches = structuredClone(company.capital_structure || []).sort((a, b) => a.seniority - b.seniority);
  if (lmtPrimingPct > 0) {
    const totalDebt = tranches.reduce((s, t) => s + t.amount_m, 0);
    const primingSize = +(totalDebt * (lmtPrimingPct / 100)).toFixed(1);
    tranches.unshift({
      name: `LMT Priming / IP Dropdown Tranche (${lmtPrimingPct}%)`,
      seniority: 0,
      amount_m: primingSize,
      coupon_bps: 750,
      rate_type: 'SOFR+',
      lmt_risk: 'PRIMED_SUPER_SENIOR',
      synthetic_lmt: true,
    });
  }

  const rows = [];
  for (const t of tranches) {
    const claim = Math.max(0, t.amount_m);
    const paid = Math.min(distributable, claim);
    distributable = Math.max(0, distributable - paid);
    const recoveryPct = claim > 0 ? (paid / claim) * 100 : 100;
    rows.push({
      name: t.name,
      seniority: t.seniority,
      claim_m: +claim.toFixed(1),
      recovered_m: +paid.toFixed(1),
      recovery_pct: +recoveryPct.toFixed(1),
      lgd_pct: +(100 - recoveryPct).toFixed(1),
      lmt_risk: t.lmt_risk || 'MODERATE',
      fulcrum: recoveryPct > 0 && recoveryPct < 100,
    });
  }

  const equityResidual = +distributable.toFixed(1);
  const totalClaims = rows.reduce((s, r) => s + r.claim_m, 0);
  const totalRecovered = rows.reduce((s, r) => s + r.recovered_m, 0);
  const weightedRecoveryPct = totalClaims > 0 ? +((totalRecovered / totalClaims) * 100).toFixed(1) : 100;

  return {
    stressed_ebitda_m: +stressedEbitda.toFixed(1),
    distress_multiple: distressMultiple,
    reorg_ev_m: +reorgEv.toFixed(1),
    admin_fees_m: +adminFees.toFixed(1),
    lmt_priming_pct: lmtPrimingPct,
    weighted_recovery_pct: weightedRecoveryPct,
    equity_residual_m: equityResidual,
    fulcrum_tranche: rows.find((r) => r.fulcrum)?.name || (equityResidual > 0 ? 'Common Equity (Solvent)' : rows[0]?.name || 'None'),
    tranches: rows,
  };
}

/**
 * Full Tier 0 Credit Underwriting Evaluation for a public company.
 */
export function evaluateCompanyCredit(company, pdilRules, options = {}) {
  const sofrShiftBps = Number(options.sofrShiftBps || 0);
  const ebitdaHaircutPct = Number(options.ebitdaHaircutPct || 0);
  const lmtPrimingPct = Number(options.lmtPrimingPct || 0);
  const referenceTs = options.referenceTs || new Date().toISOString();

  const fin = company.financials_m;
  const adjEbitda = Math.max(1, fin.ebitda * (1 - ebitdaHaircutPct / 100));
  const floatingDebt = (company.capital_structure || [])
    .filter((t) => String(t.rate_type).startsWith('SOFR'))
    .reduce((s, t) => s + t.amount_m, 0);
  const incrementalInterest = floatingDebt * (sofrShiftBps / 10000);
  const stressedInterest = Math.max(1, fin.interest_expense + incrementalInterest);

  const netDebt = fin.total_debt - fin.cash;
  const grossLeverage = fin.total_debt / adjEbitda;
  const netLeverage = netDebt / adjEbitda;
  const stressedIcr = adjEbitda / stressedInterest;
  const ebitdaMargin = adjEbitda / Math.max(1, fin.revenue);
  const debtToCapital = fin.total_debt / Math.max(1, fin.total_debt + fin.shareholders_equity);
  const roe = fin.net_income / Math.max(1, fin.shareholders_equity);

  // Model Alpha: Deterministic Scorecard (aligned to credit_rating_decision_tree_v3.json)
  const levScore = netLeverage <= 0.5 ? 100 : netLeverage <= 1.5 ? 88 : netLeverage <= 2.5 ? 74 : netLeverage <= 3.5 ? 58 : netLeverage <= 4.5 ? 42 : netLeverage <= 5.5 ? 28 : 16;
  const icrScore = stressedIcr >= 12 ? 98 : stressedIcr >= 6 ? 84 : stressedIcr >= 3.5 ? 68 : stressedIcr >= 2.2 ? 50 : stressedIcr >= 1.5 ? 32 : stressedIcr >= 1.1 ? 20 : 10;
  const marginScore = ebitdaMargin >= 0.30 ? 92 : ebitdaMargin >= 0.20 ? 78 : ebitdaMargin >= 0.12 ? 62 : 38;
  const capScore = debtToCapital <= 0.25 ? 92 : debtToCapital <= 0.45 ? 76 : debtToCapital <= 0.65 ? 52 : 26;
  const compositeScore = +(levScore * 0.35 + icrScore * 0.30 + marginScore * 0.20 + capScore * 0.15).toFixed(1);
  const ratingRow = scoreToRating(compositeScore);
  const pdModelAlpha = ratingRow.pd;

  // Model Beta: Merton Structural Distance-to-Default (1Y horizon)
  const equityVal = Math.max(1, (company.price || 1) * (company.shares_m || 100));
  const debtBarrier = Math.max(1, fin.total_debt * 0.75); // Moody's KMV style short + 0.5*long proxy
  const assetVal = equityVal + fin.total_debt;
  const sigmaE = company.equity_vol || 0.30;
  const sigmaA = Math.max(0.08, sigmaE * (equityVal / assetVal));
  const rf = 0.0435 + sofrShiftBps / 10000;
  const d2 = (Math.log(assetVal / debtBarrier) + (rf - 0.5 * sigmaA * sigmaA)) / sigmaA;
  const pdModelBeta = Math.max(0.0001, Math.min(0.95, normCdf(-d2)));

  // Neutrality Arbitration (AFOS-UWR-01 dual obligor-level PD)
  const pdDivergenceBps = Math.round(Math.abs(pdModelAlpha - pdModelBeta) * 10000);
  const blendedPd = +(pdModelAlpha * 0.55 + pdModelBeta * 0.45).toFixed(5);

  // PDIL JSONLogic SNC Grade evaluation (pdil_v30.next.2026-11-25)
  const sncEval = evaluatePdilRule(pdilRules, 'snc_grade_from_icr', { stressed_icr: stressedIcr });

  const cov = company.covenants || { max_net_leverage: 4.5, min_icr: 2.5 };
  const levHeadroomPct = +(((cov.max_net_leverage - netLeverage) / cov.max_net_leverage) * 100).toFixed(1);
  const icrHeadroomPct = +(((stressedIcr - cov.min_icr) / cov.min_icr) * 100).toFixed(1);
  const covenantBreach = netLeverage > cov.max_net_leverage || stressedIcr < cov.min_icr;

  const valuation = runValuation(company, { sofrShiftBps, ebitdaHaircutPct });
  const waterfall = runLmtWaterfall(company, { ebitdaHaircutPct, lmtPrimingPct });
  const staleness = computeStaleness(company.as_of_ts, referenceTs);

  const corePayload = {
    ticker: company.ticker,
    name: company.name,
    sector: company.sector,
    industry: company.industry,
    as_of_ts: company.as_of_ts,
    staleness,
    inputs: {
      sofr_shift_bps: sofrShiftBps,
      ebitda_haircut_pct: ebitdaHaircutPct,
      lmt_priming_pct: lmtPrimingPct,
      equity_vol: sigmaE,
    },
    metrics: {
      revenue_m: fin.revenue,
      stressed_ebitda_m: +adjEbitda.toFixed(1),
      ebitda_margin_pct: +(ebitdaMargin * 100).toFixed(1),
      total_debt_m: fin.total_debt,
      net_debt_m: +netDebt.toFixed(1),
      gross_leverage_x: +grossLeverage.toFixed(2),
      net_leverage_x: +netLeverage.toFixed(2),
      stressed_interest_m: +stressedInterest.toFixed(1),
      stressed_icr_x: +stressedIcr.toFixed(2),
      debt_to_capital_pct: +(debtToCapital * 100).toFixed(1),
      roe_pct: +(roe * 100).toFixed(1),
      cds_spread_bps: company.cds_spread_bps,
    },
    credit: {
      composite_score: compositeScore,
      implied_sp_rating: ratingRow.sp,
      implied_moodys_rating: ratingRow.moodys,
      snapshot_sp_rating: company.sp_rating_snapshot,
      is_high_yield: /^(BB|B|CCC|CC|C|D)/.test(ratingRow.sp),
      snc_grade: sncEval.result || 'UNKNOWN',
      jsonLogic_version: sncEval.jsonLogic_version,
      pd_model_alpha_1y: +pdModelAlpha.toFixed(5),
      pd_model_beta_merton_1y: +pdModelBeta.toFixed(5),
      merton_distance_to_default: +d2.toFixed(2),
      pd_divergence_bps: pdDivergenceBps,
      blended_pd_1y: blendedPd,
      covenant_breach: covenantBreach,
      lev_headroom_pct: levHeadroomPct,
      icr_headroom_pct: icrHeadroomPct,
      lmt_protections: {
        j_crew_blocker: Boolean(cov.j_crew_blocker),
        serta_blocker: Boolean(cov.serta_blocker),
        chewy_blocker: Boolean(cov.chewy_blocker),
      },
    },
    valuation,
    waterfall,
  };

  const provenance = buildProvO({
    artifactType: `credit_underwriting_${company.ticker}`,
    asOfTs: company.as_of_ts,
    dataSource: company.source,
    routingTier: 'TIER_0_OFFLINE_DETERMINISTIC',
    modelId: 'DETERMINISTIC',
    jsonLogicVersion: sncEval.jsonLogic_version || 'pdil_v30.next.2026-11-25',
    payload: corePayload,
    airGapActive: Boolean(options.airGapActive),
    mnpiMode: Boolean(options.mnpiMode),
  });

  return { ...corePayload, provenance };
}
