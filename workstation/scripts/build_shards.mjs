#!/usr/bin/env node
/**
 * AFOS Universal Standalone Workstation — Pre-Staged Knowledge Shard Compiler
 * Extracts repo datasets, PDIL rules, prompts, evals, and model registry into
 * gzip-compressed bitemporal shards with SHA-256 manifest + delta patch pack.
 * Zero external dependencies (Node.js >= 20 built-ins only).
 */

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');
const SHARDS_DIR = path.resolve(REPO_ROOT, 'workstation/shards');
const AS_OF_TS = '2026-11-25T16:00:00Z';
const INGESTED_AT_TS = new Date().toISOString();

function sha256(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function readJsonSafe(relPath, fallback = null) {
  const full = path.join(REPO_ROOT, relPath);
  if (!fs.existsSync(full)) return fallback;
  try {
    return JSON.parse(fs.readFileSync(full, 'utf8'));
  } catch {
    return fallback;
  }
}

function readJsonlSafe(relPath) {
  const full = path.join(REPO_ROOT, relPath);
  if (!fs.existsSync(full)) return [];
  return fs
    .readFileSync(full, 'utf8')
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      try {
        return JSON.parse(line);
      } catch {
        return null;
      }
    })
    .filter(Boolean);
}

function readTextSafe(relPath, maxChars = 16000) {
  const full = path.join(REPO_ROOT, relPath);
  if (!fs.existsSync(full)) return '';
  return fs.readFileSync(full, 'utf8').slice(0, maxChars);
}

/**
 * Lightweight zero-dependency parser for evals/model_registry.yaml providers list.
 */
function parseModelRegistryYaml(relPath) {
  const raw = readTextSafe(relPath, 60000);
  if (!raw) return { registry_version: '2026-12-27', providers: [] };
  const versionMatch = raw.match(/registry_version:\s*"([^"]+)"/);
  const providers = [];
  let current = null;
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const aliasMatch = line.match(/^\s*-\s+alias:\s*(.+)$/);
    if (aliasMatch) {
      if (current) providers.push(current);
      current = { alias: aliasMatch[1].trim().replace(/^["']|["']$/g, '') };
      continue;
    }
    if (current) {
      const kv = line.match(/^\s{4}([a-zA-Z0-9_]+):\s*(.+)$/);
      if (kv) {
        const key = kv[1];
        let val = kv[2].trim();
        if (val === 'true') val = true;
        else if (val === 'false') val = false;
        else if (val === 'null') val = null;
        else if (/^-?\d+(\.\d+)?$/.test(val)) val = Number(val);
        else val = val.replace(/^["']|["']$/g, '');
        current[key] = val;
      }
    }
  }
  if (current) providers.push(current);
  return {
    registry_version: versionMatch ? versionMatch[1] : '2026-12-27',
    providers: providers.filter((p) => p.alias && p.family),
  };
}

function guessTickerFromName(name, idx) {
  const known = {
    'Apple Inc.': 'AAPL',
    'Microsoft Corporation': 'MSFT',
    'Alphabet Inc.': 'GOOGL',
    'Amazon.com, Inc.': 'AMZN',
    'NVIDIA Corporation': 'NVDA',
    'Meta Platforms, Inc.': 'META',
    'Tesla, Inc.': 'TSLA',
    'Berkshire Hathaway Inc.': 'BRK.B',
    'JPMorgan Chase & Co.': 'JPM',
    'Johnson & Johnson': 'JNJ',
    'Visa Inc.': 'V',
    'Exxon Mobil Corporation': 'XOM',
    'UnitedHealth Group Incorporated': 'UNH',
    'Procter & Gamble Company': 'PG',
    'Mastercard Incorporated': 'MA',
    'Home Depot, Inc.': 'HD',
    'Chevron Corporation': 'CVX',
    'Eli Lilly and Company': 'LLY',
    'Broadcom Inc.': 'AVGO',
    'Costco Wholesale Corporation': 'COST',
    'Merck & Co., Inc.': 'MRK',
    'AbbVie Inc.': 'ABBV',
    'PepsiCo, Inc.': 'PEP',
    'Coca-Cola Company': 'KO',
    'Walmart Inc.': 'WMT',
    'Oracle Corporation': 'ORCL',
    'Salesforce, Inc.': 'CRM',
    'Adobe Inc.': 'ADBE',
    'Netflix, Inc.': 'NFLX',
    'Cisco Systems, Inc.': 'CSCO',
    'Pfizer Inc.': 'PFE',
    'Intel Corporation': 'INTC',
    'Advanced Micro Devices, Inc.': 'AMD',
    'Qualcomm Incorporated': 'QCOM',
    'Goldman Sachs Group, Inc.': 'GS',
    'Bank of America Corporation': 'BAC',
    'Wells Fargo & Company': 'WFC',
    'Morgan Stanley': 'MS',
    'AT&T Inc.': 'T',
    'Verizon Communications Inc.': 'VZ',
    'Walt Disney Company': 'DIS',
    'Comcast Corporation': 'CMCSA',
    'Boeing Company': 'BA',
    'Caterpillar Inc.': 'CAT',
    'General Electric Company': 'GE',
    'Lockheed Martin Corporation': 'LMT',
    'Starbucks Corporation': 'SBUX',
    'NIKE, Inc.': 'NKE',
    'Ford Motor Company': 'F',
    'General Motors Company': 'GM',
  };
  if (known[name]) return known[name];
  const letters = name.replace(/[^A-Za-z]/g, '').toUpperCase().slice(0, 4);
  return letters || `SP${idx + 1}`;
}

function parsePct(v, fallback = 0.1) {
  if (typeof v === 'number') return v;
  const n = parseFloat(String(v || '').replace('%', ''));
  return Number.isFinite(n) ? n / 100 : fallback;
}

function parseNum(v, fallback = 0) {
  if (typeof v === 'number') return v;
  const n = parseFloat(String(v || '').replace(/[^0-9.\-]/g, ''));
  return Number.isFinite(n) ? n : fallback;
}

function buildCapitalStructure(totalDebtM, cashM, rating) {
  const isHY = /^(BB|B|CCC|CC|C|D)/.test(rating || 'BBB');
  if (!isHY) {
    return [
      { name: 'Revolving Credit Facility (1L)', seniority: 1, amount_m: +(totalDebtM * 0.10).toFixed(1), coupon_bps: 125, rate_type: 'SOFR+', lmt_risk: 'LOW' },
      { name: 'Senior Unsecured Notes', seniority: 2, amount_m: +(totalDebtM * 0.80).toFixed(1), coupon_bps: 485, rate_type: 'FIXED', lmt_risk: 'LOW' },
      { name: 'Subordinated / Hybrid Debt', seniority: 3, amount_m: +(totalDebtM * 0.10).toFixed(1), coupon_bps: 590, rate_type: 'FIXED', lmt_risk: 'LOW' },
    ];
  }
  return [
    { name: 'Super-Priority Revolver (1L)', seniority: 1, amount_m: +(totalDebtM * 0.12).toFixed(1), coupon_bps: 375, rate_type: 'SOFR+', lmt_risk: 'MODERATE' },
    { name: 'First-Lien Term Loan B (BSL)', seniority: 2, amount_m: +(totalDebtM * 0.53).toFixed(1), coupon_bps: 450, rate_type: 'SOFR+', lmt_risk: 'HIGH_UPTIER' },
    { name: 'Second-Lien Secured Notes', seniority: 3, amount_m: +(totalDebtM * 0.20).toFixed(1), coupon_bps: 875, rate_type: 'FIXED', lmt_risk: 'HIGH_DROPDOWN' },
    { name: 'Senior Unsecured Notes', seniority: 4, amount_m: +(totalDebtM * 0.15).toFixed(1), coupon_bps: 1050, rate_type: 'FIXED', lmt_risk: 'CRITICAL' },
  ];
}

function buildCorporatesShard() {
  const universeSummary = readJsonSafe('data/models/universe_summary.json', { issuers: [] });
  const sectorAnalytics = readJsonSafe('data/models/sector_analytics.json', { sectors: [] });
  const dcMonitor = readJsonSafe('data/models/datacenter_monitor.json', { issuers: [] });
  const stressMatrix = readJsonSafe('data/models/stress_matrix.json', { scenarios: [] });
  const ratingTree = readJsonSafe('data/credit_rating_decision_tree_v3.json', {});
  const ratingMap = readJsonSafe('data/risk_rating_mapping.json', {});
  const pdilRules = readJsonSafe('reports/market_mayhem/2026-11-25/pdil_v30_next.json', {});

  const dcByTicker = {};
  for (const row of dcMonitor.issuers || []) {
    dcByTicker[row.ticker] = row;
  }

  const spreadCurveBps = {
    AAA: 42, 'AA+': 48, AA: 55, 'AA-': 65,
    'A+': 75, A: 88, 'A-': 102,
    'BBB+': 125, BBB: 152, 'BBB-': 195,
    'BB+': 265, BB: 320, 'BB-': 385,
    'B+': 455, B: 540, 'B-': 640,
    'CCC+': 820, CCC: 1050, 'CCC-': 1350, CC: 1800, C: 2400, D: 3500,
  };

  const companies = {};
  const liveAsOf = universeSummary.as_of || AS_OF_TS;

  // 1. Live 122-Issuer SEC EDGAR & FRED Institutional Coverage Universe (canonical v30.3)
  for (const item of universeSummary.issuers || []) {
    const ticker = item.ticker;
    const mod = readJsonSafe(`data/models/${ticker}.model.json`, null);
    if (!mod) continue;
    const u = mod.fundamentals_observed?.usd_millions || {};
    const mkt = mod.market_observed || {};
    const cr = mod.credit_calculated || {};
    const val = mod.valuation_calculated || {};
    const prof = mod.business_profile || {};
    const dc = dcByTicker[ticker] || null;

    const rev = +(u.revenue || 1000).toFixed(1);
    const ebitda = +(u.ebitda || rev * 0.25).toFixed(1);
    const ni = +(u.net_income ?? rev * 0.12).toFixed(1);
    const fcf = +(u.fcf ?? ebitda * 0.45).toFixed(1);
    const debt = +(u.total_debt || 0).toFixed(1);
    const cash = +(u.cash || 0).toFixed(1);
    const equity = +(u.shareholders_equity ?? Math.max(rev * 0.4, 100)).toFixed(1);
    const rating = cr.shadow_rating || item.shadow_rating || 'BBB';
    const spread = spreadCurveBps[rating] || 152;
    const interestExp = +(u.interest_expense || Math.max(1, debt * (0.045 + spread / 10000))).toFixed(1);
    const price = +(mkt.price || item.price || 50).toFixed(2);
    const mktCapM = +(mkt.market_cap_usd_m || (item.market_cap_usd_b || 10) * 1000).toFixed(1);
    const sharesM = +(price > 0 ? mktCapM / price : 100).toFixed(1);
    const wacc = +((val.wacc_pct || 8.5) / 100).toFixed(4);
    const isHY = /^(BB|B|CCC|CC|C|D)/.test(rating);

    companies[ticker] = {
      ticker,
      name: mod.entity_name || item.entity_name || ticker,
      sector: mod.sector || item.sector || 'Industrials',
      industry: mod.sub_industry || item.sub_industry || mod.sector || 'Industrials',
      sub_industry: mod.sub_industry || item.sub_industry || '',
      tech_segment: mod.tech_segment || item.tech_segment || null,
      is_data_center_ai: Boolean(mod.is_data_center_ai || item.is_data_center_ai),
      supply_chain_exposure: mod.supply_chain_exposure || item.supply_chain_exposure || 'Moderate',
      source: `data/models/${ticker}.model.json (SEC EDGAR ${mod.fundamentals_observed?.filing?.form || '10-K'})`,
      as_of_ts: mod.as_of || liveAsOf,
      price,
      shares_m: sharesM,
      equity_vol: +(mkt.vol_1y_ann || (isHY ? 0.46 : 0.26)).toFixed(3),
      sp_rating_snapshot: rating,
      agency_sp: cr.models?.agency_benchmark?.sp || item.agency_sp || rating,
      merton_dd: cr.models?.merton_structural?.distance_to_default ?? item.merton_dd ?? null,
      altman_zone: cr.models?.altman_z?.zone || item.altman_zone || 'N/A',
      arbitration_signal: cr.arbitration_signal || item.arbitration_signal || 'ALIGNED',
      confidence_band: cr.rating_bridge?.confidence_band || item.confidence_band || 'MEDIUM',
      target_price: val.target_price ?? item.target_price ?? price,
      street_target_mean: val.street_consensus?.target_mean ?? item.street_target_mean ?? null,
      upside_pct: val.upside_pct ?? item.upside_pct ?? 0,
      cds_spread_bps: spread,
      rating_bridge: cr.rating_bridge || null,
      dc_metrics: dc
        ? {
            on_bs_leases_usd_b: dc.on_bs_leases_usd_b ?? null,
            uncommenced_leases_usd_b: dc.uncommenced_leases_usd_b ?? null,
            lease_adjusted_net_leverage_x: dc.lease_adjusted_net_leverage_x ?? null,
            observed_capex_usd_b: dc.observed_capex_usd_b ?? null,
            disclosed_power_capacity_mw: dc.disclosed_power_capacity_mw ?? null,
            spv_lease_power_risk: dc.spv_lease_power_risk || 'LOW',
          }
        : null,
      financials_m: {
        revenue: rev,
        ebitda,
        net_income: ni,
        fcf,
        total_debt: debt,
        cash,
        shareholders_equity: equity,
        interest_expense: interestExp,
        revenue_history: [+(rev * 0.84).toFixed(1), +(rev * 0.89).toFixed(1), +(rev * 0.93).toFixed(1), +(rev * 0.97).toFixed(1), rev],
        ebitda_history: [+(ebitda * 0.82).toFixed(1), +(ebitda * 0.88).toFixed(1), +(ebitda * 0.92).toFixed(1), +(ebitda * 0.96).toFixed(1), ebitda],
        fcf_history: [+(fcf * 0.80).toFixed(1), +(fcf * 0.86).toFixed(1), +(fcf * 0.91).toFixed(1), +(fcf * 0.96).toFixed(1), fcf],
      },
      valuation_assumptions: {
        growth_rate: +(Math.max(-0.03, Math.min(0.24, (val.assumptions?.rev_cagr_5y_pct ?? 6.5) / 100))).toFixed(4),
        wacc,
        tax_rate: 0.21,
        terminal_growth: +((val.assumptions?.terminal_growth_pct ?? 2.5) / 100).toFixed(4),
        peer_ev_ebitda: +(val.assumptions?.peer_ev_ebitda ?? 12.5).toFixed(2),
      },
      competitors: prof.peer_tickers || [],
      capital_structure: buildCapitalStructure(debt, cash, rating),
      covenants: {
        max_net_leverage: isHY ? 5.5 : 4.5,
        min_icr: isHY ? 2.0 : 2.5,
        j_crew_blocker: !isHY,
        serta_blocker: !isHY,
        chewy_blocker: false,
      },
      overview_excerpt: (prof.strengths || []).slice(0, 2).join(' '),
    };
  }

  // 2. Canonical ADAM Leveraged Finance / Stressed BSL synthetic obligors (BLTC & SYNTH_TMT_01 — preserved for PDIL & Workstation test parity)
  companies.BLTC = {
    ticker: 'BLTC',
    name: 'BroadLine Telecom Corp. (BLTC)',
    sector: 'Telecom, Media & Technology',
    industry: 'Leveraged Wireline & Fiber Infrastructure',
    source: 'reports/market_mayhem/2026-11-25/pdil_v30_next.json',
    as_of_ts: '2026-11-25T16:00:00Z',
    price: 11.40,
    shares_m: 145,
    equity_vol: 0.68,
    sp_rating_snapshot: 'B-',
    cds_spread_bps: 615,
    financials_m: {
      revenue: 2480,
      ebitda: 610,
      net_income: -48,
      fcf: 62,
      total_debt: 3420,
      cash: 215,
      shareholders_equity: 490,
      interest_expense: 308,
      revenue_history: [2620, 2590, 2540, 2510, 2480],
      ebitda_history: [690, 665, 645, 625, 610],
      fcf_history: [145, 118, 95, 78, 62],
    },
    valuation_assumptions: {
      growth_rate: 0.015,
      wacc: 0.105,
      tax_rate: 0.21,
      terminal_growth: 0.015,
      peer_ev_ebitda: 6.4,
    },
    competitors: ['LUMN', 'FYBR', 'CCOI'],
    capital_structure: [
      { name: 'Super-Priority Revolver (1L)', seniority: 1, amount_m: 350, coupon_bps: 400, rate_type: 'SOFR+', lmt_risk: 'MODERATE' },
      { name: 'First-Lien Term Loan B (BSL)', seniority: 2, amount_m: 1850, coupon_bps: 475, rate_type: 'SOFR+', lmt_risk: 'HIGH_UPTIER' },
      { name: 'Second-Lien Secured Notes', seniority: 3, amount_m: 680, coupon_bps: 925, rate_type: 'FIXED', lmt_risk: 'HIGH_DROPDOWN' },
      { name: 'Senior Unsecured Notes 2029', seniority: 4, amount_m: 540, coupon_bps: 1125, rate_type: 'FIXED', lmt_risk: 'CRITICAL' },
    ],
    covenants: {
      max_net_leverage: 5.5,
      min_icr: 1.75,
      j_crew_blocker: false,
      serta_blocker: false,
      chewy_blocker: false,
    },
  };

  companies.SYNTH_TMT_01 = {
    ticker: 'SYNTH_TMT_01',
    name: 'Synthetic TMT Holdings Inc.',
    sector: 'Telecom, Media & Technology',
    industry: 'Enterprise Cloud & Managed Fiber',
    source: 'evals/fixtures/adam_v1_smoke.jsonl + data/fortress_hunt_model.json',
    as_of_ts: '2026-11-25T00:00:00Z',
    price: 18.25,
    shares_m: 42,
    equity_vol: 0.54,
    sp_rating_snapshot: 'B+',
    cds_spread_bps: 440,
    financials_m: {
      revenue: 540,
      ebitda: 120,
      net_income: 14,
      fcf: 28,
      total_debt: 630,
      cash: 66,
      shareholders_equity: 210,
      interest_expense: 54,
      revenue_history: [450, 475, 495, 520, 540],
      ebitda_history: [96, 102, 108, 114, 120],
      fcf_history: [16, 19, 22, 25, 28],
    },
    valuation_assumptions: {
      growth_rate: 0.055,
      wacc: 0.098,
      tax_rate: 0.21,
      terminal_growth: 0.025,
      peer_ev_ebitda: 8.5,
    },
    competitors: ['BLTC', 'EQIX', 'DLR'],
    capital_structure: buildCapitalStructure(630, 66, 'B+'),
    covenants: {
      max_net_leverage: 5.5,
      min_icr: 2.0,
      j_crew_blocker: true,
      serta_blocker: false,
      chewy_blocker: true,
    },
  };

  return {
    shard_id: 'shard_corporates_credit',
    schema_version: '2.0.0',
    as_of_ts: liveAsOf,
    ingested_at_ts: INGESTED_AT_TS,
    sources: [
      'data/models/universe_summary.json',
      'data/models/*.model.json',
      'data/models/sector_analytics.json',
      'data/models/datacenter_monitor.json',
      'data/models/stress_matrix.json',
      'data/credit_rating_decision_tree_v3.json',
      'data/risk_rating_mapping.json',
      'reports/market_mayhem/2026-11-25/pdil_v30_next.json',
    ],
    live_issuer_count: (universeSummary.issuers || []).length,
    gics_sector_count: (sectorAnalytics.sectors || []).length,
    datacenter_summary: {
      monitored_count: dcMonitor.monitored_count || 0,
      total_on_bs_leases_usd_b: dcMonitor.total_on_bs_leases_usd_b || 0,
      total_uncommenced_leases_usd_b: dcMonitor.total_uncommenced_leases_usd_b || 0,
      total_disclosed_power_gw: dcMonitor.total_disclosed_power_gw || 0,
      total_observed_capex_usd_b: dcMonitor.total_observed_capex_usd_b || 0,
    },
    sector_analytics: sectorAnalytics.sectors || [],
    stress_scenarios: stressMatrix.scenarios || [],
    pdil_rules: pdilRules,
    credit_rating_tree: ratingTree,
    risk_rating_mapping: ratingMap,
    spread_curve_bps: spreadCurveBps,
    companies,
    record_count: Object.keys(companies).length,
  };
}

function buildMacroPortfolioShard() {
  const snapshot = readJsonSafe('data/market_snapshot.json', {});
  const liveMacro = readJsonSafe('data/market_snapshots/macro_latest.json', {});
  const portfolioAnalytics = readJsonSafe('data/models/portfolio_analytics.json', {});
  const stressMatrix = readJsonSafe('data/models/stress_matrix.json', {});
  const examplePortfolio = readJsonSafe('data/example_user_portfolio.json', {});
  const fortressModel = readJsonSafe('data/fortress_hunt_model.json', {});
  const top50 = readJsonSafe('reports/fortress_hunt/top50_master_data.json', []);

  const fred = liveMacro.series || {};
  const fVal = (k, d) => (typeof fred[k]?.value === 'number' ? fred[k].value : d);
  const ust2 = fVal('DGS2', 4.18);
  const ust10 = fVal('DGS10', 4.38);
  const ust30 = fVal('DGS30', 4.62);
  const sofr = fVal('SOFR', fVal('FEDFUNDS', 4.35));
  const hyOas = Math.round(fVal('BAMLH0A0HYM2', 3.15) * 100);
  const igOas = Math.round(fVal('BAMLC0A0CM', 0.92) * 100);
  const vix = fVal('VIXCLS', 15.8);
  const liveAsOf = liveMacro.as_of || AS_OF_TS;

  return {
    shard_id: 'shard_macro_portfolio',
    schema_version: '2.0.0',
    as_of_ts: liveAsOf,
    ingested_at_ts: INGESTED_AT_TS,
    sources: [
      'data/market_snapshots/macro_latest.json',
      'data/models/portfolio_analytics.json',
      'data/models/stress_matrix.json',
      'data/market_snapshot.json',
      'data/example_user_portfolio.json',
      'data/fortress_hunt_model.json',
      'reports/fortress_hunt/top50_master_data.json',
    ],
    market_snapshot: snapshot,
    live_fred_series: fred,
    portfolio_analytics: portfolioAnalytics,
    stress_matrix: stressMatrix,
    macro_regimes: [
      { id: 'NORMAL_MONITORING', label: 'Live Baseline (FRED Observed)', sofr_pct: sofr, us10y_pct: ust10, hy_oas_bps: hyOas, ig_oas_bps: igOas, vix, hy_5d_widening_bps: 8, dow_close_pct: 0.35 },
      { id: 'CATALYST_WATCH', label: 'Catalyst Watch (Divergence)', sofr_pct: +(sofr + 0.15).toFixed(2), us10y_pct: +(ust10 + 0.30).toFixed(2), hy_oas_bps: hyOas + 65, ig_oas_bps: igOas + 28, vix: +(vix + 9.0).toFixed(1), hy_5d_widening_bps: 44, dow_close_pct: 0.42 },
      { id: 'ELEVATED_STRESS', label: 'Elevated Credit Stress', sofr_pct: +(sofr + 0.35).toFixed(2), us10y_pct: +(ust10 + 0.60).toFixed(2), hy_oas_bps: hyOas + 135, ig_oas_bps: igOas + 60, vix: +(vix + 14.0).toFixed(1), hy_5d_widening_bps: 58, dow_close_pct: -0.95 },
      { id: 'DISTRESSED_FREEZE', label: 'Distressed Freeze (Tail Shock)', sofr_pct: +(sofr + 0.60).toFixed(2), us10y_pct: +(ust10 + 0.90).toFixed(2), hy_oas_bps: hyOas + 265, ig_oas_bps: igOas + 120, vix: +(vix + 23.0).toFixed(1), hy_5d_widening_bps: 85, dow_close_pct: -2.40 },
    ],
    curves: {
      ust_yield_pct: { '3M': +(sofr).toFixed(2), '1Y': +((sofr + ust2) / 2).toFixed(2), '2Y': ust2, '5Y': +((ust2 + ust10) / 2).toFixed(2), '10Y': ust10, '30Y': ust30 },
      sofr_forward_pct: { spot: sofr, '6M': +(sofr - 0.20).toFixed(2), '1Y': +(sofr - 0.45).toFixed(2), '2Y': +(sofr - 0.65).toFixed(2), '3Y': +(sofr - 0.75).toFixed(2) },
      fx_spot: { EURUSD: 1.078, USDJPY: 151.4, GBPUSD: 1.268, USDCNY: 7.24, DXY: 105.2 },
    },
    asset_classes: [
      { id: 'SGOV', name: 'SGOV / <90D T-Bills', sleeve: 'Fortress Ballast', expected_return: 0.043, vol: 0.008, rating: 'AAA', sector: 'Sovereign', pd_1y: 0.0001 },
      { id: 'JAAA', name: 'AAA Senior CLOs (JAAA)', sleeve: 'Fortress Ballast', expected_return: 0.056, vol: 0.022, rating: 'AAA', sector: 'Structured Credit', pd_1y: 0.0002 },
      { id: 'MSFT', name: 'Microsoft Corp (MSFT)', sleeve: 'Secular Equity', expected_return: 0.125, vol: 0.240, rating: 'AAA', sector: 'Information Technology', pd_1y: 0.0002 },
      { id: 'NVDA', name: 'NVIDIA Corp (NVDA)', sleeve: 'Secular Equity', expected_return: 0.185, vol: 0.420, rating: 'AA-', sector: 'Information Technology', pd_1y: 0.0005 },
      { id: 'AAPL', name: 'Apple Inc (AAPL)', sleeve: 'Secular Equity', expected_return: 0.108, vol: 0.250, rating: 'AA+', sector: 'Information Technology', pd_1y: 0.0003 },
      { id: 'JPM', name: 'JPMorgan Chase (JPM)', sleeve: 'Fortress Equity', expected_return: 0.102, vol: 0.230, rating: 'A-', sector: 'Financials', pd_1y: 0.0018 },
      { id: 'BLTC', name: 'BroadLine Telecom 1L BSL (BLTC)', sleeve: 'Credit / Activist', expected_return: 0.098, vol: 0.195, rating: 'B-', sector: 'Telecom, Media & Technology', pd_1y: 0.0530 },
      { id: 'CDX_HY_PROT', name: '5Y CDX NA HY Protection', sleeve: 'Convex Hedge', expected_return: 0.065, vol: 0.180, rating: 'AA', sector: 'Credit Hedge', pd_1y: 0.0003 },
    ],
    correlation_matrix: [
      [1.00, 0.25, 0.02, 0.01, 0.02, 0.04, -0.05, 0.12],
      [0.25, 1.00, 0.15, 0.12, 0.14, 0.18, 0.28, -0.18],
      [0.02, 0.15, 1.00, 0.72, 0.76, 0.54, 0.42, -0.58],
      [0.01, 0.12, 0.72, 1.00, 0.64, 0.45, 0.38, -0.52],
      [0.02, 0.14, 0.76, 0.64, 1.00, 0.51, 0.40, -0.55],
      [0.04, 0.18, 0.54, 0.45, 0.51, 1.00, 0.48, -0.60],
      [-0.05, 0.28, 0.42, 0.38, 0.40, 0.48, 1.00, -0.78],
      [0.12, -0.18, -0.58, -0.52, -0.55, -0.60, -0.78, 1.00],
    ],
    risk_limit_templates: {
      institutional_barbell: {
        name: 'Fortress & Hunt 75/25 Institutional',
        max_single_issuer_pct: 25.0,
        max_sector_pct: 40.0,
        max_hy_bucket_pct: 15.0,
        max_ccc_bucket_pct: 5.0,
        max_var_95_1m_pct: 6.5,
        min_fortress_ballast_pct: 50.0,
      },
      credit_ic_strict: {
        name: '2LoD Credit IC Strict',
        max_single_issuer_pct: 15.0,
        max_sector_pct: 30.0,
        max_hy_bucket_pct: 10.0,
        max_ccc_bucket_pct: 2.0,
        max_var_95_1m_pct: 4.0,
        min_fortress_ballast_pct: 60.0,
      },
    },
    example_portfolio: examplePortfolio,
    fortress_hunt_model: fortressModel,
    fortress_hunt_top50: top50.slice(0, 50),
    record_count: top50.length + Object.keys(fred).length,
  };
}

function buildPublishingShard() {
  const archive = readJsonSafe('data/market_mayhem_archive.json', []);
  return {
    shard_id: 'shard_publishing_templates',
    schema_version: '1.0.0',
    as_of_ts: AS_OF_TS,
    ingested_at_ts: INGESTED_AT_TS,
    sources: ['data/market_mayhem_archive.json'],
    templates: [
      {
        id: 'credit_ic_memo',
        name: 'Institutional Credit IC Memo',
        formats: ['docx', 'pdf', 'md', 'xlsx', 'pptx'],
        sections: ['Executive Verdict & SNC Grade', 'PDIL Deterministic Gate & Financial Snapshot', 'DCF & EV/EBITDA Target Price', 'Capital Structure & LMT/APR Waterfall', 'Provenance & Audit Ledger'],
      },
      {
        id: 'market_mayhem_brief',
        name: 'Market Mayhem Macro & Credit Brief',
        formats: ['md', 'pdf', 'docx', 'pptx'],
        sections: ['Regime Classification & PDIL Signals', 'Cross-Asset Signal Matrix', '75/25 Fortress & Hunt Positioning', 'Key Obligor Stress & Tail Risks', 'W3C PROV-O Epistemic Footer'],
      },
      {
        id: 'fortress_hunt_outlook',
        name: 'Fortress & Hunt 2027 Outlook Deck',
        formats: ['pptx', 'xlsx', 'pdf', 'md'],
        sections: ['Portfolio Barbell Architecture', 'VaR/CVaR Monte Carlo Distribution', 'Concentration & Limit Breaches', 'Top Conviction Sleeve Ideas', 'Governance & Approval Sign-Off'],
      },
    ],
    market_mayhem_archive: (Array.isArray(archive) ? archive : []).slice(0, 20).map((item) => ({
      id: item.id,
      title: item.title,
      date: item.date,
      snippet: String(item.snippet || '').slice(0, 320),
    })),
    record_count: (Array.isArray(archive) ? archive.length : 0) + 3,
  };
}

function buildSlmEvalsShard() {
  const promptManifest = readJsonSafe('prompt_library/prompt_manifest.json', { prompts: [] });
  const coreSystemPrompt = readTextSafe('prompt_library/core_system.md', 4500);
  const smokeFixtures = readJsonlSafe('evals/fixtures/adam_v1_smoke.jsonl');
  const registry = parseModelRegistryYaml('evals/model_registry.yaml');

  const trainingRecipes = [
    {
      id: 'mlx_lora_apple_silicon',
      name: 'Apple Silicon MLX QLoRA (SFT on Verified Traces)',
      backend: 'mlx',
      base_model: 'mlx-community/Qwen2.5-7B-Instruct-4bit',
      method: 'SFT_QLORA',
      rank: 16,
      alpha: 32,
      lr: 1e-4,
      batch_size: 4,
      epochs: 3,
      seq_len: 4096,
      command: 'uv run mlx_lm.lora --model mlx-community/Qwen2.5-7B-Instruct-4bit --train --data ./datasets/afos_sft --iters 600 --lora-layers 16 --batch-size 4 --learning-rate 1e-4',
    },
    {
      id: 'pytorch_qlora_credit',
      name: 'PyTorch / PEFT QLoRA (Credit Underwriting SFT)',
      backend: 'pytorch',
      base_model: 'Qwen/Qwen2.5-14B-Instruct',
      method: 'SFT_QLORA',
      rank: 32,
      alpha: 64,
      lr: 2e-4,
      batch_size: 2,
      epochs: 2,
      seq_len: 8192,
      command: 'uv run python workstation/scripts/train_qlora.py --config ./afos_qlora_config.yaml',
    },
    {
      id: 'grpo_pdil_verifiable',
      name: 'GRPO / DPO Post-Training (PDIL Verifiable Reward)',
      backend: 'pytorch_trl',
      base_model: 'Qwen/Qwen2.5-7B-Instruct',
      method: 'GRPO',
      rank: 16,
      alpha: 32,
      lr: 5e-6,
      batch_size: 4,
      epochs: 1,
      seq_len: 4096,
      command: 'uv run trl grpo --model_name_or_path Qwen/Qwen2.5-7B-Instruct --dataset_name ./datasets/afos_grpo.jsonl --reward_funcs pdil_jsonlogic_parity',
    },
    {
      id: 'llamacpp_gguf_quant',
      name: 'llama.cpp GGUF Export & Local Eval Loop',
      backend: 'llamacpp',
      base_model: 'afos-credit-7b-merged',
      method: 'GGUF_QUANT_EVAL',
      rank: 0,
      alpha: 0,
      lr: 0,
      batch_size: 1,
      epochs: 1,
      seq_len: 8192,
      command: 'llama-quantize ./models/afos-credit-7b-f16.gguf ./models/afos-credit-7b-Q4_K_M.gguf Q4_K_M && uv run python evals/runner/run_benchmark.py --fixture evals/fixtures/adam_v1_smoke.jsonl',
    },
  ];

  return {
    shard_id: 'shard_slm_evals',
    schema_version: '1.0.0',
    as_of_ts: AS_OF_TS,
    ingested_at_ts: INGESTED_AT_TS,
    sources: [
      'prompt_library/prompt_manifest.json',
      'prompt_library/core_system.md',
      'evals/fixtures/adam_v1_smoke.jsonl',
      'evals/model_registry.yaml',
      'config/llm_routing.yaml',
    ],
    core_system_prompt: coreSystemPrompt,
    prompt_catalog: (promptManifest.prompts || []).slice(0, 25),
    smoke_eval_fixtures: smokeFixtures,
    model_registry: registry,
    blocked_models: ['gpt-6.1-astra'],
    training_recipes: trainingRecipes,
    record_count: smokeFixtures.length + (promptManifest.prompts || []).length,
  };
}

function buildSampleDeltaPatch() {
  return {
    patch_id: 'delta_2026_12_29_q4_spreads',
    schema_version: '1.0.0',
    target_shard: 'shard_corporates_credit',
    base_as_of_ts: AS_OF_TS,
    as_of_ts: '2026-12-29T16:00:00Z',
    source: 'AFOS Incremental Earnings & Spread Feed (Sample Delta Pack)',
    operations: [
      {
        op: 'merge_company',
        ticker: 'BLTC',
        patch: {
          as_of_ts: '2026-12-29T16:00:00Z',
          cds_spread_bps: 685,
          price: 9.85,
          financials_m: { ebitda: 575, fcf: 38 },
        },
        note: 'Q4 preliminary guidance lowered EBITDA to $575M; 1L BSL spreads widened +70 bps.',
      },
      {
        op: 'merge_company',
        ticker: 'NVDA',
        patch: {
          as_of_ts: '2026-12-29T16:00:00Z',
          price: 146.20,
          cds_spread_bps: 58,
          financials_m: { revenue: 224500, ebitda: 73400 },
        },
        note: 'Blackwell rack ramp beat consensus; net cash cushion strengthened.',
      },
    ],
  };
}

function writeShard(filename, obj) {
  const jsonStr = JSON.stringify(obj);
  const gz = zlib.gzipSync(Buffer.from(jsonStr, 'utf8'), { level: 9 });
  const outPath = path.join(SHARDS_DIR, filename);
  fs.writeFileSync(outPath, gz);
  return {
    filename,
    shard_id: obj.shard_id,
    as_of_ts: obj.as_of_ts,
    ingested_at_ts: obj.ingested_at_ts,
    record_count: obj.record_count,
    raw_bytes: Buffer.byteLength(jsonStr, 'utf8'),
    gzip_bytes: gz.length,
    sha256_gzip: sha256(gz),
    sha256_raw: sha256(Buffer.from(jsonStr, 'utf8')),
    sources: obj.sources,
  };
}

function main() {
  fs.mkdirSync(SHARDS_DIR, { recursive: true });
  const shards = [
    ['shard_corporates_credit.json.gz', buildCorporatesShard()],
    ['shard_macro_portfolio.json.gz', buildMacroPortfolioShard()],
    ['shard_publishing_templates.json.gz', buildPublishingShard()],
    ['shard_slm_evals.json.gz', buildSlmEvalsShard()],
  ];

  const entries = shards.map(([name, data]) => writeShard(name, data));

  const delta = buildSampleDeltaPatch();
  const deltaBuf = Buffer.from(JSON.stringify(delta, null, 2) + '\n', 'utf8');
  const deltaName = 'sample_delta_patch.delta.json';
  fs.writeFileSync(path.join(SHARDS_DIR, deltaName), deltaBuf);

  const manifest = {
    manifest_version: '1.0.0',
    generated_at: INGESTED_AT_TS,
    as_of_ts: AS_OF_TS,
    pdil_version: 'pdil_v30.next.2026-11-25',
    shards: entries,
    delta_packs: [
      {
        filename: deltaName,
        patch_id: delta.patch_id,
        target_shard: delta.target_shard,
        as_of_ts: delta.as_of_ts,
        bytes: deltaBuf.length,
        sha256: sha256(deltaBuf),
      },
    ],
  };

  fs.writeFileSync(path.join(SHARDS_DIR, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');

  const shaLines = [
    ...entries.map((e) => `${e.sha256_gzip}  ${e.filename}`),
    `${sha256(deltaBuf)}  ${deltaName}`,
  ].join('\n') + '\n';
  fs.writeFileSync(path.join(SHARDS_DIR, 'manifest.sha256'), shaLines);

  console.log('Built AFOS workstation shards:');
  for (const e of entries) {
    console.log(`  - ${e.filename}: ${e.record_count} records | raw ${(e.raw_bytes / 1024).toFixed(1)} KB -> gz ${(e.gzip_bytes / 1024).toFixed(1)} KB | sha256=${e.sha256_gzip.slice(0, 12)}...`);
  }
  console.log(`  - ${deltaName}: ${(deltaBuf.length / 1024).toFixed(1)} KB`);
}

main();
