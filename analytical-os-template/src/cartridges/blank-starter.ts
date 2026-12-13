import type { CartridgeConfig } from './schema';

const flatShocks = { brentUsd: 80, ust10yPct: 4.0, vix: 18, dxy: 100, spxShockPct: 0, creditSpreadBps: 120 };

export const blankStarterCartridge: CartridgeConfig = {
  schemaVersion: '1.0.0',
  id: 'blank-starter',
  meta: {
    title: 'ADAM OS // Blank Starter',
    subtitle: 'Empty cartridge scaffold — paste or hydrate your own CartridgeConfig',
    protocol: 'adam://blank-starter',
    runtimeDate: '2026-12-11',
    jsonLogicVersion: 'pdil_v30.next.2026-12-11',
  },
  ticker: [{ symbol: 'DEMO', label: 'Placeholder', value: '—', delta: 'hydrate me', epistemic: 'FEED_REQ' }],
  kpis: Array.from({ length: 6 }, (_, i) => ({
    id: `blank-${i}`,
    label: `KPI Slot ${i + 1}`,
    value: '—',
    numericValue: 0,
    unit: '',
    delta: 'FEED_REQ',
    epistemic: 'FEED_REQ' as const,
    status: 'normal' as const,
  })),
  topology: {
    nodes: [{ id: 'root', label: 'Root Node', layer: 'Scaffold', epistemic: 'FEED_REQ', status: 'IDLE', latencyMs: 0 }],
    edges: [],
    virtualFiles: [
      { path: 'adam://blank/README.md', language: 'markdown', epistemic: 'FEED_REQ', content: '# Blank Starter\nHydrate via Ctrl+K → "Load cartridge".' },
    ],
  },
  scenarios: [
    {
      id: 'blank-base',
      name: '00 // Flat Baseline',
      epistemic: 'STRESS_SIM_TAIL',
      regime: 'Neutral',
      shocks: flatShocks,
      forwardCurve: { labels: ['M0', 'M3', 'M6', 'M12'], values: [4, 4, 4, 4] },
      monteCarloParams: { startVal: 100, driftAnnual: 0.05, volAnnual: 0.2, horizonMonths: 12 },
      narrative: 'Neutral placeholder scenario.',
    },
  ],
  parametricModels: {
    dscrWaterfall: {
      ebitdaMm: 100, capexMm: 10, cashTaxesMm: 10, seniorDebtMm: 300, seniorAprPct: 8, seniorAmortPct: 5,
      mezzDebtMm: 50, mezzAprPct: 12, minDscrCovenant: 1.25, epistemic: 'STRESS_SIM_TAIL',
    },
    barbellCarry: {
      notionalMm: 100, frontYieldPct: 4, longYieldPct: 4.5, fundingRepoPct: 4, durationFrontYrs: 2, durationLongYrs: 8,
      allocations: [
        { label: '65/35 Core Barbell', frontWeight: 0.65, longWeight: 0.35 },
        { label: '75/25 Defensive Front-Load', frontWeight: 0.75, longWeight: 0.25 },
      ],
      epistemic: 'STRESS_SIM_TAIL',
    },
    bsmOption: { spot: 100, strike: 100, timeYears: 0.5, riskFreeRatePct: 4, volatilityPct: 20, optionType: 'call', epistemic: 'API_HYDRATE' },
    l0Gate: { l0Binary: 1, groundingG: 0.8, reliabilityR: 0.8, lineageL: 0.8, weights: { G: 0.45, R: 0.35, L: 0.2 }, autonomousMin: 0.85, hitlMin: 0.5 },
  },
  arsenal: { prompts: [], schemas: [] },
  timeMachine: { events: [] },
  deliverables: { executiveHeadline: 'Blank Starter', bluf: 'No content hydrated yet.', pythonVerifySnippet: 'print("hydrate me")\n' },
  dossiers: [],
};
