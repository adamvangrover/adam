/* ADAM OS Deterministic Math Kernel (PR-1 Contract)
 * Pure JavaScript, no network, no LLM. Same inputs -> same outputs (PDIL mandate).
 * Exposes: creditWaterfall, capitalStructureStress, barbellCarry, barbellStress, BARBELL_PRESETS, bsmGreeks, normCdf, normPdf,
 *          mulberry32, monteCarloFan, percentile, round.
 * UMD: window.AdamMath in browsers, module.exports in Node.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.AdamMath = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var VERSION = "adam.deterministic-math.v1";

  function round(x, dp) {
    var f = Math.pow(10, dp === undefined ? 4 : dp);
    return Math.round((x + Number.EPSILON) * f) / f;
  }

  function num(v, name) {
    var n = Number(v);
    if (!isFinite(n)) throw new TypeError("AdamMath: '" + name + "' must be a finite number");
    return n;
  }

  /* ---------- Credit: DSCR / APR waterfall ---------- */
  function creditWaterfall(p) {
    var ebitda = num(p.ebitda, "ebitda");
    var capex = num(p.capex || 0, "capex");
    var seniorDebt = num(p.seniorDebt, "seniorDebt");
    var mezzDebt = num(p.mezzDebt || 0, "mezzDebt");
    var sofrPct = num(p.sofrPct, "sofrPct");
    var spreadBps = num(p.seniorSpreadBps, "seniorSpreadBps");
    var mezzCouponPct = num(p.mezzCouponPct || 0, "mezzCouponPct");
    var amortPct = num(p.amortPct || 0, "amortPct");
    var ebitdaHaircutPct = num(p.ebitdaHaircutPct || 0, "ebitdaHaircutPct");
    var rateShockBps = num(p.rateShockBps || 0, "rateShockBps");

    var stressedEbitda = ebitda * (1 - ebitdaHaircutPct / 100);
    var seniorAprPct = sofrPct + rateShockBps / 100 + spreadBps / 100;
    var cfads = stressedEbitda - capex;
    var seniorInterest = seniorDebt * seniorAprPct / 100;
    var seniorAmort = seniorDebt * amortPct / 100;
    var mezzInterest = mezzDebt * mezzCouponPct / 100;
    var seniorService = seniorInterest + seniorAmort;
    var totalService = seniorService + mezzInterest;
    var totalDebt = seniorDebt + mezzDebt;

    var remaining = cfads;
    var steps = [];
    function pay(label, due) {
      var paid = Math.max(0, Math.min(remaining, due));
      remaining -= paid;
      steps.push({ tier: label, due: round(due, 4), paid: round(paid, 4), shortfall: round(due - paid, 4), residual: round(remaining, 4) });
    }
    pay("SENIOR_INTEREST", seniorInterest);
    pay("SENIOR_AMORTIZATION", seniorAmort);
    pay("MEZZ_INTEREST", mezzInterest);
    steps.push({ tier: "EQUITY_RESIDUAL", due: 0, paid: round(Math.max(0, remaining), 4), shortfall: 0, residual: round(remaining, 4) });

    var dscr = totalService > 0 ? cfads / totalService : Infinity;
    var seniorDscr = seniorService > 0 ? cfads / seniorService : Infinity;
    return {
      version: VERSION,
      cfads: round(cfads, 4),
      stressedEbitda: round(stressedEbitda, 4),
      seniorAprPct: round(seniorAprPct, 4),
      blendedAprPct: totalDebt > 0 ? round((seniorInterest + mezzInterest) / totalDebt * 100, 4) : 0,
      seniorDebtService: round(seniorService, 4),
      totalDebtService: round(totalService, 4),
      dscr: round(dscr, 4),
      seniorDscr: round(seniorDscr, 4),
      leverage: stressedEbitda > 0 ? round(totalDebt / stressedEbitda, 4) : Infinity,
      interestCoverage: (seniorInterest + mezzInterest) > 0 ? round(stressedEbitda / (seniorInterest + mezzInterest), 4) : Infinity,
      breach: dscr < 1.0 - 1e-9, // tolerance: exact breakeven can land a float step below 1
      waterfall: steps
    };
  }

  /* ---------- Credit: DSCR waterfall + EV-multiple recovery + breakeven SOFR ---------- */
  function capitalStructureStress(p) {
    var w = creditWaterfall(p);
    var multiple = num(p.evMultiple, "evMultiple");
    var senior = num(p.seniorDebt, "seniorDebt");
    var junior = num(p.mezzDebt || 0, "mezzDebt");
    if (senior <= 0 || multiple < 0) throw new RangeError("AdamMath: seniorDebt must be > 0 and evMultiple >= 0");
    var ev = Math.max(0, w.stressedEbitda * multiple);
    var seniorPaid = Math.min(ev, senior);
    var juniorPaid = Math.min(ev - seniorPaid, junior);
    var fixedCharges = senior * num(p.amortPct || 0, "amortPct") / 100 + junior * num(p.mezzCouponPct || 0, "mezzCouponPct") / 100;
    return {
      version: VERSION,
      credit: w,
      netCashFlow: round(w.cfads - w.totalDebtService, 4),
      breakevenSofrPct: round((w.cfads - fixedCharges) / senior * 100 - num(p.seniorSpreadBps, "seniorSpreadBps") / 100
        - num(p.rateShockBps || 0, "rateShockBps") / 100, 4),
      enterpriseValue: round(ev, 4),
      seniorRecoveryPct: round(seniorPaid / senior * 100, 2),
      juniorRecoveryPct: junior > 0 ? round(juniorPaid / junior * 100, 2) : null,
      totalRecoveryPct: round((seniorPaid + juniorPaid) / (senior + junior) * 100, 2),
      equityValue: round(ev - seniorPaid - juniorPaid, 4),
      loanToValuePct: ev > 0 ? round((senior + junior) / ev * 100, 2) : null
    };
  }

  /* ---------- Rates: barbell carry ---------- */
  var BARBELL_PRESETS = [
    { id: "barbell-65-35", label: "65/35 Barbell", frontWeight: 0.65, longWeight: 0.35 },
    { id: "barbell-75-25", label: "75/25 Barbell", frontWeight: 0.75, longWeight: 0.25 }
  ];

  function barbellCarry(p) {
    var notional = num(p.notionalUsdM, "notionalUsdM");
    var wF = num(p.frontWeight, "frontWeight");
    var wL = num(p.longWeight, "longWeight");
    if (Math.abs(wF + wL - 1) > 1e-9) throw new RangeError("AdamMath: barbell weights must sum to 1");
    var yF = num(p.frontYieldPct, "frontYieldPct");
    var yL = num(p.longYieldPct, "longYieldPct");
    var dF = num(p.frontDuration, "frontDuration");
    var dL = num(p.longDuration, "longDuration");
    var shock = num(p.shockBps || 0, "shockBps");

    var blendedYield = wF * yF + wL * yL;
    var duration = wF * dF + wL * dL;
    var annualCarry = notional * blendedYield / 100;
    var dv01 = notional * 1e6 * duration * 0.0001;
    var shockPnl = -duration * (shock / 10000) * notional;
    var breakevenBps = duration > 0 ? blendedYield * 100 / duration : 0;
    return {
      version: VERSION,
      frontWeight: wF,
      longWeight: wL,
      blendedYieldPct: round(blendedYield, 4),
      durationYears: round(duration, 4),
      annualCarryUsdM: round(annualCarry, 4),
      dv01Usd: round(dv01, 2),
      shockPnlUsdM: round(shockPnl, 4),
      netUsdM: round(annualCarry + shockPnl, 4),
      breakevenShockBps: round(breakevenBps, 2)
    };
  }

  /* ---------- Ballast/alpha barbell: rate shock on both sleeves, price shock on the alpha sleeve ---------- */
  function barbellStress(p) {
    var carry = barbellCarry(p);
    var alphaNotional = num(p.notionalUsdM, "notionalUsdM") * num(p.longWeight, "longWeight");
    var alphaPnl = alphaNotional * num(p.alphaShockPct || 0, "alphaShockPct") / 100;
    var beforeAlpha = carry.annualCarryUsdM + carry.shockPnlUsdM;
    return {
      version: VERSION,
      carry: carry,
      alphaShockPnlUsdM: round(alphaPnl, 4),
      netUsdM: round(beforeAlpha + alphaPnl, 4),
      netPct: round((beforeAlpha + alphaPnl) / num(p.notionalUsdM, "notionalUsdM") * 100, 4),
      breakevenAlphaShockPct: alphaNotional > 0 ? round(-beforeAlpha / alphaNotional * 100, 2) : null
    };
  }

  /* ---------- Options: Black-Scholes-Merton Greeks ---------- */
  function erf(x) {
    // Abramowitz & Stegun 7.1.26 (max abs error 1.5e-7) — deterministic.
    var s = x < 0 ? -1 : 1;
    var a = Math.abs(x);
    var t = 1 / (1 + 0.3275911 * a);
    var y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return s * y;
  }
  function normCdf(x) { return 0.5 * (1 + erf(x / Math.SQRT2)); }
  function normPdf(x) { return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI); }

  function bsmGreeks(p) {
    var S = num(p.spot, "spot");
    var K = num(p.strike, "strike");
    var r = num(p.rate, "rate");
    var v = num(p.vol, "vol");
    var T = num(p.tenorYears, "tenorYears");
    var type = p.type === "put" ? "put" : "call";
    if (S <= 0 || K <= 0 || v <= 0 || T <= 0) throw new RangeError("AdamMath: spot, strike, vol and tenor must be > 0");
    var sqrtT = Math.sqrt(T);
    var d1 = (Math.log(S / K) + (r + 0.5 * v * v) * T) / (v * sqrtT);
    var d2 = d1 - v * sqrtT;
    var disc = Math.exp(-r * T);
    var price, delta, theta;
    if (type === "call") {
      price = S * normCdf(d1) - K * disc * normCdf(d2);
      delta = normCdf(d1);
      theta = (-S * normPdf(d1) * v / (2 * sqrtT) - r * K * disc * normCdf(d2)) / 365;
    } else {
      price = K * disc * normCdf(-d2) - S * normCdf(-d1);
      delta = normCdf(d1) - 1;
      theta = (-S * normPdf(d1) * v / (2 * sqrtT) + r * K * disc * normCdf(-d2)) / 365;
    }
    var gamma = normPdf(d1) / (S * v * sqrtT);
    var vega = S * normPdf(d1) * sqrtT / 100;
    return {
      version: VERSION,
      type: type,
      d1: round(d1, 6),
      d2: round(d2, 6),
      price: round(price, 4),
      delta: round(delta, 6),
      gamma: round(gamma, 6),
      vega: round(vega, 6),
      theta: round(theta, 6)
    };
  }

  /* ---------- Seeded Monte Carlo (fan chart P05/P50/P95) ---------- */
  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function percentile(sorted, q) {
    if (!sorted.length) return NaN;
    var idx = (sorted.length - 1) * q;
    var lo = Math.floor(idx);
    var hi = Math.ceil(idx);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
  }

  function monteCarloFan(p) {
    var start = num(p.start, "start");
    var drift = num(p.drift || 0, "drift");
    var vol = num(p.vol, "vol");
    var steps = Math.max(1, Math.floor(num(p.steps || 12, "steps")));
    var paths = Math.max(10, Math.floor(num(p.paths || 500, "paths")));
    var dt = num(p.dt || 1 / 12, "dt");
    var rng = mulberry32(p.seed === undefined ? 42 : p.seed);
    function gauss() {
      var u = 0, w = 0;
      while (u === 0) u = rng();
      while (w === 0) w = rng();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * w);
    }
    var current = new Array(paths).fill(start);
    var fan = [{ step: 0, p05: start, p50: start, p95: start }];
    for (var s = 1; s <= steps; s++) {
      for (var i = 0; i < paths; i++) {
        current[i] = current[i] * Math.exp((drift - 0.5 * vol * vol) * dt + vol * Math.sqrt(dt) * gauss());
      }
      var sorted = current.slice().sort(function (a, b) { return a - b; });
      fan.push({ step: s, p05: round(percentile(sorted, 0.05), 4), p50: round(percentile(sorted, 0.5), 4), p95: round(percentile(sorted, 0.95), 4) });
    }
    return { version: VERSION, seed: p.seed === undefined ? 42 : p.seed, paths: paths, fan: fan };
  }

  return {
    VERSION: VERSION,
    round: round,
    creditWaterfall: creditWaterfall,
    capitalStructureStress: capitalStructureStress,
    BARBELL_PRESETS: BARBELL_PRESETS,
    barbellCarry: barbellCarry,
    barbellStress: barbellStress,
    normCdf: normCdf,
    normPdf: normPdf,
    bsmGreeks: bsmGreeks,
    mulberry32: mulberry32,
    percentile: percentile,
    monteCarloFan: monteCarloFan
  };
});
