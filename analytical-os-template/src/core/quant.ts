/* Deterministic quant kernel — pure functions, no randomness without an explicit seed. */

export function normPdf(x: number): number {
  return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
}

/* Abramowitz–Stegun 7.1.26 erf approximation (|err| < 1.5e-7). */
export function normCdf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
  return 0.5 * (1 + sign * y);
}

/* Acklam inverse normal CDF. */
export function normInv(p: number): number {
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  const q = Math.min(Math.max(p, 1e-12), 1 - 1e-12);
  if (q < pl) {
    const r = Math.sqrt(-2 * Math.log(q));
    return (((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / ((((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1);
  }
  if (q > 1 - pl) {
    const r = Math.sqrt(-2 * Math.log(1 - q));
    return -(((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / ((((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1);
  }
  const r = q - 0.5;
  const s = r * r;
  return ((((((a[0] * s + a[1]) * s + a[2]) * s + a[3]) * s + a[4]) * s + a[5]) * r) / (((((b[0] * s + b[1]) * s + b[2]) * s + b[3]) * s + b[4]) * s + 1);
}

export interface BsmInput {
  spot: number;
  strike: number;
  timeYears: number;
  riskFreeRatePct: number;
  volatilityPct: number;
  optionType: 'call' | 'put';
}

export interface BsmResult {
  price: number;
  delta: number;
  gamma: number;
  vega: number;
  theta: number;
  d1: number;
  d2: number;
}

/* Black–Scholes–Merton price and Greeks. vega per 1 vol pt, theta per calendar day. */
export function bsm(input: BsmInput): BsmResult {
  const S = input.spot;
  const K = input.strike;
  const T = Math.max(input.timeYears, 1e-6);
  const r = input.riskFreeRatePct / 100;
  const v = Math.max(input.volatilityPct / 100, 1e-6);
  const sqrtT = Math.sqrt(T);
  const d1 = (Math.log(S / K) + (r + 0.5 * v * v) * T) / (v * sqrtT);
  const d2 = d1 - v * sqrtT;
  const disc = Math.exp(-r * T);
  const pdf = normPdf(d1);
  const isCall = input.optionType === 'call';
  const price = isCall ? S * normCdf(d1) - K * disc * normCdf(d2) : K * disc * normCdf(-d2) - S * normCdf(-d1);
  const delta = isCall ? normCdf(d1) : normCdf(d1) - 1;
  const gamma = pdf / (S * v * sqrtT);
  const vega = (S * pdf * sqrtT) / 100;
  const thetaAnnual = isCall
    ? -(S * pdf * v) / (2 * sqrtT) - r * K * disc * normCdf(d2)
    : -(S * pdf * v) / (2 * sqrtT) + r * K * disc * normCdf(-d2);
  return { price, delta, gamma, vega, theta: thetaAnnual / 365, d1, d2 };
}

export interface DscrInput {
  ebitdaMm: number;
  capexMm: number;
  cashTaxesMm: number;
  seniorDebtMm: number;
  seniorAprPct: number;
  seniorAmortPct: number;
  mezzDebtMm: number;
  mezzAprPct: number;
  minDscrCovenant: number;
}

export interface WaterfallStep {
  label: string;
  amountMm: number;
  remainingMm: number;
}

export interface DscrResult {
  cfadsMm: number;
  seniorInterestMm: number;
  seniorAmortMm: number;
  mezzInterestMm: number;
  seniorDscr: number;
  totalDscr: number;
  covenantHeadroomPct: number;
  breach: boolean;
  residualMm: number;
  steps: WaterfallStep[];
}

/* Deterministic DSCR / APR cash waterfall. spreadShockBps is added to both tranche APRs. */
export function dscrWaterfall(p: DscrInput, spreadShockBps = 0): DscrResult {
  const shock = spreadShockBps / 10000;
  const cfads = p.ebitdaMm - p.capexMm - p.cashTaxesMm;
  const seniorInterest = p.seniorDebtMm * (p.seniorAprPct / 100 + shock);
  const seniorAmort = p.seniorDebtMm * (p.seniorAmortPct / 100);
  const mezzInterest = p.mezzDebtMm * (p.mezzAprPct / 100 + shock);
  const seniorDs = seniorInterest + seniorAmort;
  const totalDs = seniorDs + mezzInterest;
  const seniorDscr = seniorDs > 0 ? cfads / seniorDs : Infinity;
  const totalDscr = totalDs > 0 ? cfads / totalDs : Infinity;
  let rem = cfads;
  const steps: WaterfallStep[] = [{ label: 'CFADS', amountMm: cfads, remainingMm: rem }];
  rem -= seniorInterest;
  steps.push({ label: 'Senior Interest', amountMm: -seniorInterest, remainingMm: rem });
  rem -= seniorAmort;
  steps.push({ label: 'Senior Amort', amountMm: -seniorAmort, remainingMm: rem });
  rem -= mezzInterest;
  steps.push({ label: 'Mezz Interest', amountMm: -mezzInterest, remainingMm: rem });
  steps.push({ label: 'Residual to Equity', amountMm: rem, remainingMm: rem });
  return {
    cfadsMm: cfads,
    seniorInterestMm: seniorInterest,
    seniorAmortMm: seniorAmort,
    mezzInterestMm: mezzInterest,
    seniorDscr,
    totalDscr,
    covenantHeadroomPct: ((totalDscr - p.minDscrCovenant) / p.minDscrCovenant) * 100,
    breach: totalDscr < p.minDscrCovenant,
    residualMm: rem,
    steps,
  };
}

export interface BarbellInput {
  notionalMm: number;
  frontYieldPct: number;
  longYieldPct: number;
  fundingRepoPct: number;
  durationFrontYrs: number;
  durationLongYrs: number;
}

export interface BarbellResult {
  label: string;
  frontWeight: number;
  longWeight: number;
  netCarryBps: number;
  annualCarryMm: number;
  blendedDurationYrs: number;
  dv01K: number;
}

/* Barbell carry: weighted (yield − repo) per leg, DV01 in $K per bp. */
export function barbellCarry(p: BarbellInput, label: string, frontWeight: number, longWeight: number, yieldShockBps = 0): BarbellResult {
  const s = yieldShockBps / 100;
  const frontCarry = p.frontYieldPct + s - p.fundingRepoPct;
  const longCarry = p.longYieldPct + s - p.fundingRepoPct;
  const netCarryPct = frontWeight * frontCarry + longWeight * longCarry;
  const blendedDur = frontWeight * p.durationFrontYrs + longWeight * p.durationLongYrs;
  return {
    label,
    frontWeight,
    longWeight,
    netCarryBps: round(netCarryPct * 100, 2),
    annualCarryMm: round((p.notionalMm * netCarryPct) / 100, 4),
    blendedDurationYrs: round(blendedDur, 3),
    dv01K: round(p.notionalMm * 1e6 * blendedDur * 0.0001 / 1000, 2),
  };
}

export interface L0GateInput {
  l0Binary: number;
  groundingG: number;
  reliabilityR: number;
  lineageL: number;
  autonomousMin: number;
  hitlMin: number;
}

export type GateTier = 'AUTONOMOUS' | 'HITL_REQUIRED' | 'HARD_ABORT';

export interface L0GateResult {
  final: number;
  tier: GateTier;
  formula: string;
}

/* Final = L0 × (0.45G + 0.35R + 0.20L) — multiplicative safety: L0 = 0 zeroes the score. */
export function l0Gate(p: L0GateInput): L0GateResult {
  const l0 = p.l0Binary >= 1 ? 1 : 0;
  const final = round(l0 * (0.45 * p.groundingG + 0.35 * p.reliabilityR + 0.2 * p.lineageL), 6);
  const tier: GateTier = final >= p.autonomousMin ? 'AUTONOMOUS' : final >= p.hitlMin ? 'HITL_REQUIRED' : 'HARD_ABORT';
  return { final, tier, formula: 'Final = L0 × (0.45G + 0.35R + 0.20L)' };
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97];

export function vanDerCorput(index: number, base: number): number {
  let f = 1;
  let r = 0;
  let i = index;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

export interface FanInput {
  startVal: number;
  driftAnnual: number;
  volAnnual: number;
  horizonMonths: number;
  paths: number;
  seed: number;
  mode: 'MC' | 'QMC';
}

export interface FanResult {
  labels: string[];
  p05: number[];
  p50: number[];
  p95: number[];
}

function percentile(sorted: number[], q: number): number {
  const idx = (sorted.length - 1) * q;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/* GBM fan chart. MC uses seeded mulberry32 + inverse CDF; QMC uses Halton (prime base per step). */
export function monteCarloFan(p: FanInput): FanResult {
  const steps = Math.max(1, Math.round(p.horizonMonths));
  const dt = 1 / 12;
  const drift = (p.driftAnnual - 0.5 * p.volAnnual * p.volAnnual) * dt;
  const diff = p.volAnnual * Math.sqrt(dt);
  const rng = mulberry32(p.seed);
  const values: number[][] = Array.from({ length: steps + 1 }, () => new Array(p.paths));
  for (let i = 0; i < p.paths; i++) {
    let s = p.startVal;
    values[0][i] = s;
    for (let t = 1; t <= steps; t++) {
      const u = p.mode === 'QMC' ? vanDerCorput(i + 1, PRIMES[(t - 1) % PRIMES.length]) : rng();
      s *= Math.exp(drift + diff * normInv(u));
      values[t][i] = s;
    }
  }
  const out: FanResult = { labels: [], p05: [], p50: [], p95: [] };
  for (let t = 0; t <= steps; t++) {
    const sorted = values[t].slice().sort((a, b) => a - b);
    out.labels.push(`M${t}`);
    out.p05.push(round(percentile(sorted, 0.05), 2));
    out.p50.push(round(percentile(sorted, 0.5), 2));
    out.p95.push(round(percentile(sorted, 0.95), 2));
  }
  return out;
}

export function round(x: number, dp: number): number {
  const m = 10 ** dp;
  return Math.round(x * m) / m;
}
