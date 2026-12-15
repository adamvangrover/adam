import type { CartridgeConfig } from "./schema";

export const BLANK_STARTER_CARTRIDGE: CartridgeConfig = {
  meta: {
    id: "blank-starter",
    name: "Blank Starter Cartridge",
    version: "1.0.0",
    domain: "custom",
    tapeDate: "2026-12-11",
    defaultSkin: "swiss-editorial",
    epistemicPolicy: "Template cartridge with placeholder FEED_REQ slots.",
    jsonLogicVersion: "pdil_v30.next.2026-11-25",
    description: "Minimal schema-compliant starter cartridge for custom analytical domains.",
  },
  ticker: [
    { symbol: "BENCH", label: "Benchmark Index", value: 100.0, delta: "0.00%", unit: "idx", epistemicTag: "FEED_REQ", source: "Custom Feed" },
  ],
  kpis: [
    { id: "k1", label: "Primary Metric", value: 100, formatted: "100.0", delta: "0%", unit: "idx", status: "info", epistemicTag: "FEED_REQ", source: "Starter" },
    { id: "k2", label: "Benchmark Rate", value: 4.0, formatted: "4.00%", delta: "0 bps", unit: "%", status: "ok", epistemicTag: "FEED_REQ", source: "Starter" },
    { id: "k3", label: "Credit Spread", value: 300, formatted: "300 bps", delta: "0 bps", unit: "bps", status: "ok", epistemicTag: "FEED_REQ", source: "Starter" },
    { id: "k4", label: "Implied Vol", value: 18.0, formatted: "18.0", delta: "0", unit: "idx", status: "ok", epistemicTag: "FEED_REQ", source: "Starter" },
    { id: "k5", label: "Coverage Ratio", value: 1.5, formatted: "1.50x", delta: "PASS", unit: "x", status: "ok", epistemicTag: "API_HYDRATE", source: "Starter" },
    { id: "k6", label: "Carry Yield", value: 4.2, formatted: "4.20%", delta: "Dur 2.0y", unit: "%", status: "info", epistemicTag: "API_HYDRATE", source: "Starter" },
  ],
  topology: {
    nodes: [
      { id: "l0", label: "Layer 0 Gate", layer: "L0", role: "Invariants", status: "active", epistemicTag: "LIVE_OBSERVED" },
      { id: "l1", label: "Compute Kernel", layer: "L1", role: "Deterministic Math", status: "active", epistemicTag: "API_HYDRATE" },
    ],
    edges: [{ source: "l1", target: "l0", relation: "verifies", weight: 1.0, epistemicTag: "LIVE_OBSERVED" }],
  },
  scenarios: [
    { id: "s1", name: "Base Case", probability: 0.4, regime: "BASE", narrative: "Baseline trajectory.", shockBps: 0, sofr: 4.0, ust10y: 4.5, brent: 80, spx: 100, hyOas: 300, dscrImpact: 1.5, epistemicTag: "API_HYDRATE" },
    { id: "s2", name: "Upside", probability: 0.2, regime: "BULL", narrative: "Growth acceleration.", shockBps: -25, sofr: 3.75, ust10y: 4.2, brent: 75, spx: 112, hyOas: 250, dscrImpact: 1.65, epistemicTag: "STRESS_SIM_TAIL" },
    { id: "s3", name: "Mild Stress", probability: 0.15, regime: "STRESS_1", narrative: "Modest spread widening.", shockBps: 50, sofr: 4.5, ust10y: 5.0, brent: 95, spx: 92, hyOas: 420, dscrImpact: 1.25, epistemicTag: "STRESS_SIM_TAIL" },
    { id: "s4", name: "Rate Shock", probability: 0.1, regime: "RATE_SHOCK", narrative: "Parallel curve shift.", shockBps: 100, sofr: 5.0, ust10y: 5.5, brent: 100, spx: 88, hyOas: 480, dscrImpact: 1.1, epistemicTag: "STRESS_SIM_TAIL" },
    { id: "s5", name: "Credit Crunch", probability: 0.1, regime: "CREDIT", narrative: "Refinancing freeze.", shockBps: 150, sofr: 4.75, ust10y: 5.1, brent: 70, spx: 80, hyOas: 650, dscrImpact: 0.95, epistemicTag: "STRESS_SIM_TAIL" },
    { id: "s6", name: "Tail Contraction", probability: 0.05, regime: "TAIL", narrative: "Severe left-tail shock.", shockBps: 200, sofr: 3.0, ust10y: 3.6, brent: 60, spx: 72, hyOas: 850, dscrImpact: 0.8, epistemicTag: "STRESS_SIM_TAIL" },
  ],
  parametricModels: {
    creditWaterfall: { ebitda: 100, capex: 15, seniorDebt: 350, mezzDebt: 75, sofrPct: 4.0, seniorSpreadBps: 350, mezzCouponPct: 10.0, amortPct: 5, epistemicTag: "API_HYDRATE" },
    barbellCarry: {
      notionalUsdM: 100, frontYieldPct: 4.0, longYieldPct: 4.6, frontDuration: 0.25, longDuration: 7.0,
      presets: [
        { id: "barbell-65-35", label: "65/35 Barbell", frontWeight: 0.65, longWeight: 0.35 },
        { id: "barbell-75-25", label: "75/25 Barbell", frontWeight: 0.75, longWeight: 0.25 },
      ],
      epistemicTag: "API_HYDRATE",
    },
    bsmGreeks: { spot: 100, strike: 100, rate: 0.04, vol: 0.2, tenorYears: 0.5, epistemicTag: "API_HYDRATE" },
  },
  arsenal: [
    { id: "a1", name: "Core Carry Hedge", category: "CARRY", trigger: "Always-on baseline", status: "STANDBY", conviction: 0.7, epistemicTag: "FEED_REQ", description: "Starter hedge slot." },
  ],
  timeMachine: [
    { id: "tm-base", year: 2008, name: "2008 Reference Shock", peakDrawdownPct: -56.8, hyOasPeakBps: 1988, vixPeak: 80.9, sofrOrFedFunds: 0.25, shockParams: { rateShockBps: -100, spreadShockBps: 520, volMultiplier: 2.6, ebitdaHaircutPct: 28 }, narrative: "Historical reference crisis.", epistemicTag: "STRESS_SIM_TAIL" },
  ],
  deliverables: [
    { id: "d1", title: "Starter Summary", type: "MEMO", status: "DRAFT", path: "#", epistemicTag: "FEED_REQ", summary: "Replace with domain deliverables." },
  ],
  dossiers: [
    {
      id: "dos-starter",
      title: "Starter Dossier",
      date: "2026-12-11",
      bluf: "Starter executive summary. Hydrate with live cartridge JSON.",
      macroRegime: "BASELINE",
      marketPulse: [{ metric: "Benchmark", reading: "100.0", signal: "NEUTRAL", epistemicTag: "FEED_REQ" }],
      longShortConviction: [{ side: "LONG", theme: "Baseline Carry", instrument: "CASH", conviction: 0.7, epistemicTag: "FEED_REQ" }],
      tape: [{ ts: "2026-12-11 09:00 EST", headline: "Starter cartridge loaded.", impact: "INFO", epistemicTag: "API_HYDRATE" }],
      epistemicTag: "API_HYDRATE",
    },
  ],
};
