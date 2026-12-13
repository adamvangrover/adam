export type EpistemicTag = 'LIVE_OBSERVED' | 'STRESS_SIM_TAIL' | 'FEED_REQ' | 'API_HYDRATE';

export interface CartridgeMeta {
  title: string;
  subtitle?: string;
  protocol: string;
  runtimeDate: string;
  tapeWindow?: string;
  jsonLogicVersion?: string;
  epistemicPolicy?: string;
  author?: string;
}

export interface TickerItem {
  symbol: string;
  label: string;
  value: string;
  delta: string;
  epistemic: EpistemicTag;
  source?: string;
}

export interface KpiCard {
  id: string;
  label: string;
  value: string;
  numericValue: number;
  unit: string;
  delta: string;
  epistemic: EpistemicTag;
  source?: string;
  status: 'normal' | 'warn' | 'danger';
}

export interface TopologyNode {
  id: string;
  label: string;
  layer: string;
  epistemic: EpistemicTag;
  status: string;
  latencyMs: number;
}

export interface TopologyEdge {
  from: string;
  to: string;
  label: string;
}

export interface VirtualFile {
  path: string;
  language: string;
  epistemic: EpistemicTag;
  content: string;
}

export interface ScenarioShocks {
  brentUsd: number;
  ust10yPct: number;
  vix: number;
  dxy: number;
  spxShockPct: number;
  creditSpreadBps: number;
}

export interface Scenario {
  id: string;
  name: string;
  epistemic: EpistemicTag;
  regime: string;
  shocks: ScenarioShocks;
  forwardCurve: { labels: string[]; values: number[] };
  monteCarloParams: { startVal: number; driftAnnual: number; volAnnual: number; horizonMonths: number };
  narrative: string;
}

export interface DscrWaterfallParams {
  ebitdaMm: number;
  capexMm: number;
  cashTaxesMm: number;
  seniorDebtMm: number;
  seniorAprPct: number;
  seniorAmortPct: number;
  mezzDebtMm: number;
  mezzAprPct: number;
  minDscrCovenant: number;
  epistemic: EpistemicTag;
}

export interface BarbellParams {
  notionalMm: number;
  frontYieldPct: number;
  longYieldPct: number;
  fundingRepoPct: number;
  durationFrontYrs: number;
  durationLongYrs: number;
  allocations: { label: string; frontWeight: number; longWeight: number }[];
  epistemic: EpistemicTag;
}

export interface BsmParams {
  spot: number;
  strike: number;
  timeYears: number;
  riskFreeRatePct: number;
  volatilityPct: number;
  optionType: 'call' | 'put';
  epistemic: EpistemicTag;
  note?: string;
}

export interface L0GateParams {
  l0Binary: number;
  groundingG: number;
  reliabilityR: number;
  lineageL: number;
  weights: { G: number; R: number; L: number };
  autonomousMin: number;
  hitlMin: number;
}

export interface ParametricModels {
  dscrWaterfall: DscrWaterfallParams;
  barbellCarry: BarbellParams;
  bsmOption: BsmParams;
  l0Gate: L0GateParams;
}

export interface ArsenalPrompt {
  id: string;
  title: string;
  category: string;
  epistemic: EpistemicTag;
  template: string;
}

export interface ArsenalSchema {
  id: string;
  title: string;
  required: string[];
  jsonSchema: Record<string, unknown>;
}

export interface TimeMachineEvent {
  id: string;
  date: string;
  title: string;
  epistemic: EpistemicTag;
  summary: string;
  shocks: ScenarioShocks;
}

export interface MarketPulseRow {
  instrument: string;
  level: string;
  change: string;
  signal: string;
  epistemic: EpistemicTag;
}

export interface DeepDive {
  ticker: string;
  company: string;
  side: 'LONG' | 'SHORT';
  conviction: number;
  epistemic: EpistemicTag;
  consensus12mPt: string;
  thesis: string;
  catalyst: string;
}

export interface Dossier {
  slug: string;
  issueNumber: string;
  title: string;
  subtitle: string;
  date: string;
  author: string;
  epistemic: EpistemicTag;
  bluf: string[];
  macroRegime: { regimeLabel: string; glitchTitle: string; analysis: string; stressTailNote: string };
  marketPulse: MarketPulseRow[];
  longShortDeepDives: DeepDive[];
  sovereignFxTape: { market: string; metric: string; regime: string; epistemic: EpistemicTag }[];
}

export interface CartridgeConfig {
  schemaVersion: string;
  id: string;
  meta: CartridgeMeta;
  ticker: TickerItem[];
  kpis: KpiCard[];
  topology: { nodes: TopologyNode[]; edges: TopologyEdge[]; virtualFiles: VirtualFile[] };
  scenarios: Scenario[];
  parametricModels: ParametricModels;
  arsenal: { prompts: ArsenalPrompt[]; schemas: ArsenalSchema[] };
  timeMachine: { events: TimeMachineEvent[] };
  deliverables: { executiveHeadline: string; bluf: string; pythonVerifySnippet: string };
  dossiers: Dossier[];
}

export const REQUIRED_KEYS: (keyof CartridgeConfig)[] = [
  'schemaVersion',
  'id',
  'meta',
  'ticker',
  'kpis',
  'scenarios',
  'parametricModels',
];

export function validateCartridge(input: unknown): { ok: boolean; errors: string[] } {
  const errors: string[] = [];
  if (!input || typeof input !== 'object') return { ok: false, errors: ['Cartridge must be a JSON object'] };
  const obj = input as Record<string, unknown>;
  for (const key of REQUIRED_KEYS) {
    if (!(key in obj)) errors.push(`Missing required key: ${key}`);
  }
  const meta = obj.meta as Record<string, unknown> | undefined;
  if (meta) {
    for (const k of ['title', 'protocol', 'runtimeDate']) if (!(k in meta)) errors.push(`meta.${k} is required`);
  }
  for (const arr of ['ticker', 'kpis', 'scenarios']) {
    if (arr in obj && (!Array.isArray(obj[arr]) || (obj[arr] as unknown[]).length === 0)) {
      errors.push(`${arr} must be a non-empty array`);
    }
  }
  return { ok: errors.length === 0, errors };
}
