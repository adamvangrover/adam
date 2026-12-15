import type { CartridgeConfig } from "./schema";

export const FINANCE_MACRO_CARTRIDGE: CartridgeConfig = {
  meta: {
    id: "finance-macro-2026-12",
    name: "ADAM Institutional Credit & Global Macro",
    version: "31.1.0",
    domain: "finance-macro",
    tapeDate: "2026-12-11",
    generatedAt: "2026-12-11T21:15:00Z",
    defaultSkin: "obsidian-quant",
    epistemicPolicy:
      "Every numeric datum carries an explicit epistemicTag: LIVE_OBSERVED, STRESS_SIM_TAIL, FEED_REQ, or API_HYDRATE.",
    jsonLogicVersion: "pdil_v30.next.2026-11-25",
    description:
      "Dec 10-11 2026 institutional credit, sovereign rates, and global macro cartridge for ADAM OS.",
  },
  ticker: [
    { symbol: "SPX", label: "S&P 500", value: 7248.4, delta: "+0.42%", unit: "pts", epistemicTag: "LIVE_OBSERVED", source: "Dec 11 2026 Tape" },
    { symbol: "UST10Y", label: "US 10Y", value: 4.86, delta: "+3 bps", unit: "%", epistemicTag: "LIVE_OBSERVED", source: "FRED DGS10" },
    { symbol: "SOFR", label: "SOFR", value: 3.92, delta: "0 bps", unit: "%", epistemicTag: "LIVE_OBSERVED", source: "NY Fed" },
    { symbol: "HY_OAS", label: "US HY OAS", value: 374, delta: "+5 bps", unit: "bps", epistemicTag: "LIVE_OBSERVED", source: "ICE BofA" },
    { symbol: "VIX", label: "CBOE VIX", value: 24.85, delta: "-1.15 pts", unit: "idx", epistemicTag: "LIVE_OBSERVED", source: "CBOE" },
    { symbol: "BRENT", label: "Brent Crude", value: 92.4, delta: "+0.65%", unit: "$/bbl", epistemicTag: "LIVE_OBSERVED", source: "ICE" },
    { symbol: "BLTC_DSCR", label: "BLTC Tail DSCR", value: 0.994, delta: "-0.04x", unit: "x", epistemicTag: "STRESS_SIM_TAIL", source: "PDIL Waterfall" },
    { symbol: "EDGAR_10Q", label: "SEC 10-Q Feed", value: 14, delta: "queued", unit: "filings", epistemicTag: "FEED_REQ", source: "EDGAR Connector" },
  ],
  kpis: [
    { id: "kpi-spx", label: "S&P 500 Spot", value: 7248.4, formatted: "7,248.40", delta: "+0.42%", unit: "pts", status: "ok", epistemicTag: "LIVE_OBSERVED", source: "Dec 11 2026 Close" },
    { id: "kpi-ust10y", label: "US 10Y Yield", value: 4.86, formatted: "4.86%", delta: "+3 bps", unit: "%", status: "warn", epistemicTag: "LIVE_OBSERVED", source: "FRED DGS10" },
    { id: "kpi-hy-oas", label: "US HY OAS", value: 374, formatted: "374 bps", delta: "+5 bps", unit: "bps", status: "warn", epistemicTag: "LIVE_OBSERVED", source: "ICE BofA HY" },
    { id: "kpi-vix", label: "CBOE VIX", value: 24.85, formatted: "24.85", delta: "-1.15 pts", unit: "idx", status: "warn", epistemicTag: "LIVE_OBSERVED", source: "CBOE" },
    { id: "kpi-dscr", label: "Tail Stressed DSCR", value: 0.994, formatted: "0.994x", delta: "BREACH < 1.0x", unit: "x", status: "danger", epistemicTag: "STRESS_SIM_TAIL", source: "PDIL Waterfall" },
    { id: "kpi-barbell", label: "65/35 Barbell Carry", value: 4.35, formatted: "4.35%", delta: "Dur 2.84y", unit: "%", status: "info", epistemicTag: "API_HYDRATE", source: "Deterministic Barbell" },
  ],
  topology: {
    nodes: [
      { id: "l0-constitution", label: "Layer 0 Invariants", layer: "L0", role: "Zero-trust kill latch & PDIL gate", status: "active", epistemicTag: "LIVE_OBSERVED" },
      { id: "l1-pdil", label: "PDIL Compute Kernel", layer: "L1", role: "Deterministic JSONLogic + Math", status: "active", epistemicTag: "LIVE_OBSERVED" },
      { id: "sys1-mesh", label: "System 1 NeuralMesh", layer: "SYS1", role: "Async telemetry & 10-Q pub/sub", status: "active", epistemicTag: "FEED_REQ" },
      { id: "sys2-graph", label: "System 2 Underwriting DAG", layer: "SYS2", role: "Neuro-symbolic credit synthesis", status: "guarded", epistemicTag: "API_HYDRATE" },
      { id: "exec-prov", label: "W3C PROV-O Audit Sink", layer: "EXEC", role: "SHA-256 bitemporal ledger", status: "active", epistemicTag: "LIVE_OBSERVED" },
    ],
    edges: [
      { source: "sys1-mesh", target: "sys2-graph", relation: "emits_telemetry", weight: 0.85, epistemicTag: "FEED_REQ" },
      { source: "sys2-graph", target: "l1-pdil", relation: "delegates_math", weight: 1.0, epistemicTag: "LIVE_OBSERVED" },
      { source: "l1-pdil", target: "l0-constitution", relation: "verifies_invariants", weight: 1.0, epistemicTag: "LIVE_OBSERVED" },
      { source: "l0-constitution", target: "exec-prov", relation: "seals_trace", weight: 1.0, epistemicTag: "LIVE_OBSERVED" },
    ],
  },
  scenarios: [
    { id: "scn-base-gridlock", name: "Base: Sticky Disinflation", probability: 0.34, regime: "SOFT_LANDING_HIGHER_LONGER", narrative: "SOFR holds near 3.92% through Q1 2027; HY OAS oscillates 360-390 bps.", shockBps: 0, sofr: 3.92, ust10y: 4.86, brent: 92.4, spx: 7248, hyOas: 374, dscrImpact: 1.18, epistemicTag: "API_HYDRATE" },
    { id: "scn-reflation-oil", name: "Energy Corridor Shock", probability: 0.2, regime: "STAGFLATION_RISK", narrative: "Transit disruption lifts Brent toward $132; 10Y breaks 5.40%.", shockBps: 75, sofr: 4.45, ust10y: 5.42, brent: 132.0, spx: 6680, hyOas: 525, dscrImpact: 0.94, epistemicTag: "STRESS_SIM_TAIL" },
    { id: "scn-dovish-pivot", name: "Productivity Disinflation", probability: 0.16, regime: "GOLDILOCKS_EASE", narrative: "Energy relief + AI margin expansion allow 50 bps of easing.", shockBps: -50, sofr: 3.42, ust10y: 4.45, brent: 82.0, spx: 7740, hyOas: 310, dscrImpact: 1.32, epistemicTag: "STRESS_SIM_TAIL" },
    { id: "scn-private-credit-wall", name: "2027 Refinancing Wall", probability: 0.14, regime: "CREDIT_CRUNCH", narrative: "Floating-rate BSL maturity wall triggers PIK toggles; HY OAS +240 bps.", shockBps: 125, sofr: 4.25, ust10y: 5.15, brent: 86.0, spx: 6420, hyOas: 615, dscrImpact: 0.86, epistemicTag: "STRESS_SIM_TAIL" },
    { id: "scn-fiscal-term-premium", name: "Term Premium Blowout", probability: 0.1, regime: "SOVEREIGN_DURATION_SHOCK", narrative: "Auction tail pushes 10Y to 5.75%; duration multiples compress.", shockBps: 90, sofr: 4.1, ust10y: 5.75, brent: 98.0, spx: 6510, hyOas: 495, dscrImpact: 0.98, epistemicTag: "STRESS_SIM_TAIL" },
    { id: "scn-hard-landing", name: "Systemic Deleveraging", probability: 0.06, regime: "TAIL_RECESSION", narrative: "Capex air-pocket + credit contagion force emergency cuts; VIX > 45.", shockBps: 200, sofr: 2.75, ust10y: 3.85, brent: 68.0, spx: 5690, hyOas: 790, dscrImpact: 0.74, epistemicTag: "STRESS_SIM_TAIL" },
  ],
  parametricModels: {
    creditWaterfall: { ebitda: 185, capex: 28, seniorDebt: 820, mezzDebt: 210, sofrPct: 3.92, seniorSpreadBps: 425, mezzCouponPct: 11.75, amortPct: 5, epistemicTag: "API_HYDRATE" },
    barbellCarry: {
      notionalUsdM: 250, frontYieldPct: 4.08, longYieldPct: 4.86, frontDuration: 0.25, longDuration: 7.65,
      presets: [
        { id: "barbell-65-35", label: "65/35 Barbell", frontWeight: 0.65, longWeight: 0.35 },
        { id: "barbell-75-25", label: "75/25 Barbell", frontWeight: 0.75, longWeight: 0.25 },
      ],
      epistemicTag: "API_HYDRATE",
    },
    bsmGreeks: { spot: 7248.4, strike: 7200, rate: 0.0392, vol: 0.2485, tenorYears: 0.25, epistemicTag: "API_HYDRATE" },
  },
  arsenal: [
    { id: "ars-barbell-65-35", name: "65/35 Front-End / Belly Barbell", category: "RATES_CARRY", trigger: "UST10Y >= 4.75% and 2s10s >= +15 bps", status: "ACTIVE", conviction: 0.86, epistemicTag: "LIVE_OBSERVED", description: "Harvests 4.08% front-end carry while capping duration below 3.0y." },
    { id: "ars-cdx-hy-payer", name: "CDX HY 5Y Payer Spread", category: "CREDIT_HEDGE", trigger: "HY OAS < 390 bps while VIX > 23", status: "ARMED", conviction: 0.81, epistemicTag: "STRESS_SIM_TAIL", description: "Convex protection against 2027 floating-rate refinancing stress." },
    { id: "ars-spx-put-collar", name: "SPX 90-Day Zero-Cost Put Collar", category: "EQUITY_TAIL", trigger: "VIX in 22-28 band", status: "ARMED", conviction: 0.78, epistemicTag: "API_HYDRATE", description: "Finances 92% strike downside put with 106% OTM call overwrite." },
    { id: "ars-sec-10q-triage", name: "Whalescanner 10-Q Covenant Triage", category: "SURVEILLANCE", trigger: "New EDGAR 10-Q / 8-K filing", status: "STANDBY", conviction: 0.9, epistemicTag: "FEED_REQ", description: "Flags EBITDA add-back creep, PIK elections, and revolver draws." },
  ],
  timeMachine: [
    { id: "tm-1929", year: 1929, name: "1929 Great Contraction", peakDrawdownPct: -86.0, hyOasPeakBps: 1450, vixPeak: 85.0, sofrOrFedFunds: 6.0, shockParams: { rateShockBps: 150, spreadShockBps: 600, volMultiplier: 2.8, ebitdaHaircutPct: 35.0 }, narrative: "Deflationary banking contraction and forced margin liquidation.", epistemicTag: "STRESS_SIM_TAIL" },
    { id: "tm-2008", year: 2008, name: "2008 Global Financial Crisis", peakDrawdownPct: -56.8, hyOasPeakBps: 1988, vixPeak: 80.9, sofrOrFedFunds: 0.25, shockParams: { rateShockBps: -100, spreadShockBps: 520, volMultiplier: 2.6, ebitdaHaircutPct: 28.0 }, narrative: "Structured credit freeze and leveraged loan secondary collapse.", epistemicTag: "STRESS_SIM_TAIL" },
    { id: "tm-2020", year: 2020, name: "2020 Pandemic Liquidity Shock", peakDrawdownPct: -33.9, hyOasPeakBps: 1087, vixPeak: 82.7, sofrOrFedFunds: 0.1, shockParams: { rateShockBps: -125, spreadShockBps: 380, volMultiplier: 2.5, ebitdaHaircutPct: 22.0 }, narrative: "Sudden global cash-flow stop met with sovereign liquidity backstops.", epistemicTag: "STRESS_SIM_TAIL" },
    { id: "tm-2022", year: 2022, name: "2022 Inflation & Duration Reset", peakDrawdownPct: -25.4, hyOasPeakBps: 599, vixPeak: 36.5, sofrOrFedFunds: 4.3, shockParams: { rateShockBps: 225, spreadShockBps: 180, volMultiplier: 1.45, ebitdaHaircutPct: 10.0 }, narrative: "Simultaneous equity and Treasury drawdown on 425 bps rate reset.", epistemicTag: "STRESS_SIM_TAIL" },
    { id: "tm-2026", year: 2026, name: "Dec 2026 Higher-for-Longer Refi Stress", peakDrawdownPct: -14.2, hyOasPeakBps: 495, vixPeak: 31.4, sofrOrFedFunds: 3.92, shockParams: { rateShockBps: 100, spreadShockBps: 140, volMultiplier: 1.35, ebitdaHaircutPct: 12.0 }, narrative: "Floating-rate LBO coverage compression as 2021 debt rolls into 8%+ coupons.", epistemicTag: "STRESS_SIM_TAIL" },
  ],
  deliverables: [
    { id: "del-mm-hub", title: "Market Mayhem Hub (Dec 2026)", type: "DISPATCH", status: "PUBLISHED", path: "market-mayhem/", epistemicTag: "LIVE_OBSERVED", summary: "Cross-asset regime radar and catalyst state machine." },
    { id: "del-fortress-hunt", title: "Fortress & Hunt Credit Waterfall", type: "CREDIT_MEMO", status: "PUBLISHED", path: "fortress-hunt/", epistemicTag: "STRESS_SIM_TAIL", summary: "Deterministic DSCR/APR waterfall and LMT contagion screening." },
    { id: "del-portal-v31", title: "ADAM OS v31.1 Portal Terminal", type: "TERMINAL", status: "PUBLISHED", path: "adam_os_v31_1_portal.html", epistemicTag: "API_HYDRATE", summary: "Zero-build 6-workspace institutional portal with JSON hydrator." },
    { id: "del-edgar-feed", title: "EDGAR 10-Q Live Delta Stream", type: "DATA_FEED", status: "PENDING_FEED", path: "data/terminal/", epistemicTag: "FEED_REQ", summary: "Requires live SEC EDGAR connector for automated ingestion." },
  ],
  dossiers: [
    {
      id: "dossier-2026-12-11",
      title: "Institutional Credit & Macro Dossier — Dec 10-11, 2026",
      date: "2026-12-11",
      bluf: "Equities stabilized (SPX 7,248.40, +0.42%) while rate and credit pressure persisted (UST 10Y 4.86%, HY OAS 374 bps, VIX 24.85). Maintain 65/35 barbell carry and keep CDX HY payer hedges armed against sub-1.0x stressed DSCR tails.",
      macroRegime: "LATE-CYCLE HIGHER-FOR-LONGER // STRESSED VOLATILITY REGIME",
      marketPulse: [
        { metric: "S&P 500", reading: "7,248.40 (+0.42%)", signal: "NEUTRAL_DEFENSIVE", epistemicTag: "LIVE_OBSERVED" },
        { metric: "UST 10Y / SOFR", reading: "4.86% / 3.92%", signal: "STEEPENING_PRESSURE", epistemicTag: "LIVE_OBSERVED" },
        { metric: "US HY OAS", reading: "374 bps (+5 bps)", signal: "WATCH_REFI_WALL", epistemicTag: "LIVE_OBSERVED" },
        { metric: "Tail DSCR (BLTC)", reading: "0.994x (< 1.0x)", signal: "COVENANT_BREACH_SIM", epistemicTag: "STRESS_SIM_TAIL" },
      ],
      longShortConviction: [
        { side: "LONG", theme: "Front-end T-bill / SOFR carry (65/35 barbell)", instrument: "SHV / IEF 65:35", conviction: 0.86, epistemicTag: "LIVE_OBSERVED" },
        { side: "SHORT", theme: "Unhedged floating-rate B- / CCC LBO credit", instrument: "CDX HY 5Y Payer", conviction: 0.81, epistemicTag: "STRESS_SIM_TAIL" },
        { side: "HEDGE", theme: "Equity left-tail gamma", instrument: "SPX 90d Put Collar", conviction: 0.78, epistemicTag: "API_HYDRATE" },
      ],
      tape: [
        { ts: "2026-12-10 16:00 EST", headline: "10Y auction tails 2.1 bps; yields firm to 4.83%.", impact: "RATE_PRESSURE", epistemicTag: "LIVE_OBSERVED" },
        { ts: "2026-12-11 08:30 EST", headline: "Core services inflation prints sticky; SOFR removes Q1 cut.", impact: "HIGHER_LONGER", epistemicTag: "LIVE_OBSERVED" },
        { ts: "2026-12-11 14:15 EST", headline: "PDIL waterfall flags 0.994x stressed DSCR on 2021 BSL cohort.", impact: "CREDIT_ALERT", epistemicTag: "STRESS_SIM_TAIL" },
      ],
      epistemicTag: "LIVE_OBSERVED",
    },
  ],
};
