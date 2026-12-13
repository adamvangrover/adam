/**
 * Deterministic financial math & seeded Monte Carlo kernel (mirrors PR-1 assets/js/deterministic-math.js).
 * Zero LLM, pure deterministic TS.
 */

export function round(x: number, dp = 4): number {
  const f = 10 ** dp;
  return Math.round((x + Number.EPSILON) * f) / f;
}

export interface CreditWaterfallInput {
  ebitda: number;
  capex: number;
  seniorDebt: number;
  mezzDebt: number;
  sofrPct: number;
  seniorSpreadBps: number;
  mezzCouponPct: number;
  amortPct: number;
  ebitdaHaircutPct?: number;
  rateShockBps?: number;
  spreadShockBps?: number;
}

export interface WaterfallStep {
  tier: string;
  due: number;
  paid: number;
  shortfall: number;
  residual: number;
}

export interface CreditWaterfallResult {
  cfads: number;
  stressedEbitda: number;
  seniorAprPct: number;
  blendedAprPct: number;
  totalDebtService: number;
  dscr: number | "INF";
  leverage: number;
  breach: boolean;
  waterfall: WaterfallStep[];
}

export function creditWaterfall(p: CreditWaterfallInput): CreditWaterfallResult {
  const ebitda = Number(p.ebitda);
  const capex = Number(p.capex);
  const seniorDebt = Number(p.seniorDebt);
  const mezzDebt = Number(p.mezzDebt);
  const sofrPct = Number(p.sofrPct);
  const seniorSpreadBps = Number(p.seniorSpreadBps);
  const mezzCouponPct = Number(p.mezzCouponPct);
  const amortPct = Number(p.amortPct);
  const ebitdaHaircutPct = Number(p.ebitdaHaircutPct ?? 0);
  const rateShockBps = Number(p.rateShockBps ?? 0);
  const spreadShockBps = Number(p.spreadShockBps ?? 0);

  const stressedEbitda = ebitda * (1 - ebitdaHaircutPct / 100);
  const seniorAprPct = sofrPct + rateShockBps / 100 + (seniorSpreadBps + spreadShockBps) / 100;
  const cfads = stressedEbitda - capex;
  const seniorInterest = (seniorDebt * seniorAprPct) / 100;
  const seniorAmort = (seniorDebt * amortPct) / 100;
  const mezzInterest = (mezzDebt * mezzCouponPct) / 100;
  const totalService = seniorInterest + seniorAmort + mezzInterest;
  const totalDebt = seniorDebt + mezzDebt;

  let remaining = cfads;
  const waterfall: WaterfallStep[] = [];
  const pay = (tier: string, due: number) => {
    const paid = Math.max(0, Math.min(remaining, due));
    remaining -= paid;
    waterfall.push({
      tier,
      due: round(due, 2),
      paid: round(paid, 2),
      shortfall: round(due - paid, 2),
      residual: round(remaining, 2),
    });
  };
  pay("SENIOR_INTEREST", seniorInterest);
  pay("SENIOR_AMORTIZATION", seniorAmort);
  pay("MEZZ_INTEREST", mezzInterest);
  waterfall.push({
    tier: "EQUITY_RESIDUAL",
    due: 0,
    paid: round(Math.max(0, remaining), 2),
    shortfall: 0,
    residual: round(remaining, 2),
  });

  const finite = Number.isFinite(totalService) && Number.isFinite(cfads);
  const rawDscr = totalService > 0 ? cfads / totalService : cfads >= 0 ? Infinity : 0;
  const dscr: number | "INF" = !finite
    ? 0
    : totalService > 0
      ? round(rawDscr, 3)
      : cfads >= 0
        ? "INF"
        : 0;
  const breach = !finite ? true : totalService > 0 ? rawDscr < 1.0 : cfads < 0;

  return {
    cfads: round(cfads, 2),
    stressedEbitda: round(stressedEbitda, 2),
    seniorAprPct: round(seniorAprPct, 3),
    blendedAprPct: totalDebt > 0 ? round(((seniorInterest + mezzInterest) / totalDebt) * 100, 3) : 0,
    totalDebtService: round(totalService, 2),
    dscr,
    leverage: stressedEbitda > 0 ? round(totalDebt / stressedEbitda, 2) : 0,
    breach,
    waterfall,
  };
}

export function barbellCarry(p: {
  notionalUsdM: number;
  frontWeight: number;
  longWeight: number;
  frontYieldPct: number;
  longYieldPct: number;
  frontDuration: number;
  longDuration: number;
  shockBps?: number;
}) {
  const blendedYieldPct = p.frontWeight * p.frontYieldPct + p.longWeight * p.longYieldPct;
  const durationYears = p.frontWeight * p.frontDuration + p.longWeight * p.longDuration;
  const annualCarryUsdM = (p.notionalUsdM * blendedYieldPct) / 100;
  const shockPnlUsdM = -durationYears * ((p.shockBps ?? 0) / 10000) * p.notionalUsdM;
  return {
    blendedYieldPct: round(blendedYieldPct, 3),
    durationYears: round(durationYears, 2),
    annualCarryUsdM: round(annualCarryUsdM, 2),
    shockPnlUsdM: round(shockPnlUsdM, 2),
    netUsdM: round(annualCarryUsdM + shockPnlUsdM, 2),
  };
}

function erf(x: number): number {
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-a * a);
  return s * y;
}
const normCdf = (x: number) => 0.5 * (1 + erf(x / Math.SQRT2));
const normPdf = (x: number) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);

export function bsmGreeks(p: {
  spot: number;
  strike: number;
  rate: number;
  vol: number;
  tenorYears: number;
  type?: "call" | "put";
}) {
  const sqrtT = Math.sqrt(Math.max(p.tenorYears, 1e-6));
  const v = Math.max(p.vol, 1e-4);
  const d1 = (Math.log(p.spot / p.strike) + (p.rate + 0.5 * v * v) * p.tenorYears) / (v * sqrtT);
  const d2 = d1 - v * sqrtT;
  const disc = Math.exp(-p.rate * p.tenorYears);
  const isPut = p.type === "put";
  const price = isPut
    ? p.strike * disc * normCdf(-d2) - p.spot * normCdf(-d1)
    : p.spot * normCdf(d1) - p.strike * disc * normCdf(d2);
  const delta = isPut ? normCdf(d1) - 1 : normCdf(d1);
  const gamma = normPdf(d1) / (p.spot * v * sqrtT);
  const vega = (p.spot * normPdf(d1) * sqrtT) / 100;
  const theta =
    ((-p.spot * normPdf(d1) * v) / (2 * sqrtT) +
      (isPut ? p.rate * p.strike * disc * normCdf(-d2) : -p.rate * p.strike * disc * normCdf(d2))) /
    365;
  return {
    price: round(price, 2),
    delta: round(delta, 4),
    gamma: round(gamma, 6),
    vega: round(vega, 3),
    theta: round(theta, 3),
  };
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface FanPoint {
  step: number;
  label: string;
  p05: number;
  p50: number;
  p95: number;
}

export function monteCarloFan(p: {
  start: number;
  drift: number;
  vol: number;
  steps?: number;
  paths?: number;
  seed?: number;
}): FanPoint[] {
  const steps = p.steps ?? 12;
  const paths = p.paths ?? 400;
  const dt = 1 / 12;
  const rng = mulberry32(p.seed ?? 42);
  const gauss = () => {
    let u = 0;
    let w = 0;
    while (u === 0) u = rng();
    while (w === 0) w = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * w);
  };
  const pct = (arr: number[], q: number) => {
    const idx = (arr.length - 1) * q;
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    return arr[lo] + (arr[hi] - arr[lo]) * (idx - lo);
  };
  const cur = new Array<number>(paths).fill(p.start);
  const out: FanPoint[] = [{ step: 0, label: "M0", p05: p.start, p50: p.start, p95: p.start }];
  for (let s = 1; s <= steps; s++) {
    for (let i = 0; i < paths; i++) {
      cur[i] = cur[i] * Math.exp((p.drift - 0.5 * p.vol * p.vol) * dt + p.vol * Math.sqrt(dt) * gauss());
    }
    const sorted = [...cur].sort((a, b) => a - b);
    out.push({
      step: s,
      label: `M${s}`,
      p05: round(pct(sorted, 0.05), 1),
      p50: round(pct(sorted, 0.5), 1),
      p95: round(pct(sorted, 0.95), 1),
    });
  }
  return out;
}

export function simpleDigest(payload: unknown): string {
  const str = JSON.stringify(payload);
  let h1 = 0xdeadbeef;
  let h2 = 0x41c6ce57;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  return (
    (h1 >>> 0).toString(16).padStart(8, "0") +
    (h2 >>> 0).toString(16).padStart(8, "0")
  );
}
