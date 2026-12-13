export type EpistemicTag =
  | "LIVE_OBSERVED"
  | "STRESS_SIM_TAIL"
  | "FEED_REQ"
  | "API_HYDRATE";

export type SkinId =
  | "obsidian-quant"
  | "cyber-retro-95"
  | "swiss-editorial"
  | "phosphor-terminal"
  | "spatial-glass";

export const VALID_EPISTEMIC_TAGS: readonly EpistemicTag[] = [
  "LIVE_OBSERVED",
  "STRESS_SIM_TAIL",
  "FEED_REQ",
  "API_HYDRATE",
] as const;

export const VALID_SKINS: readonly { id: SkinId; label: string; mode: "dark" | "light" }[] = [
  { id: "obsidian-quant", label: "Obsidian Quant", mode: "dark" },
  { id: "cyber-retro-95", label: "Cyber Retro 95", mode: "dark" },
  { id: "swiss-editorial", label: "Swiss Editorial", mode: "light" },
  { id: "phosphor-terminal", label: "Phosphor Terminal", mode: "dark" },
  { id: "spatial-glass", label: "Spatial Glass", mode: "dark" },
] as const;

export interface CartridgeMeta {
  id: string;
  name: string;
  version: string;
  domain: string;
  tapeDate: string;
  generatedAt?: string;
  defaultSkin: SkinId;
  epistemicPolicy: string;
  jsonLogicVersion: string;
  description?: string;
}

export interface TickerItem {
  symbol: string;
  label: string;
  value: number;
  delta: string;
  unit: string;
  epistemicTag: EpistemicTag;
  source: string;
}

export interface KpiItem {
  id: string;
  label: string;
  value: number;
  formatted: string;
  delta: string;
  unit: string;
  status: "ok" | "warn" | "danger" | "info";
  epistemicTag: EpistemicTag;
  source: string;
  tooltip?: string;
}

export interface TopologyNode {
  id: string;
  label: string;
  layer: "L0" | "L1" | "SYS1" | "SYS2" | "EXEC";
  role: string;
  status: "active" | "guarded" | "standby" | "halted";
  epistemicTag: EpistemicTag;
}

export interface TopologyEdge {
  source: string;
  target: string;
  relation: string;
  weight: number;
  epistemicTag?: EpistemicTag;
}

export interface ScenarioItem {
  id: string;
  name: string;
  probability: number;
  regime: string;
  narrative: string;
  shockBps: number;
  sofr: number;
  ust10y: number;
  brent: number;
  spx: number;
  hyOas: number;
  dscrImpact: number;
  epistemicTag: EpistemicTag;
}

export interface ParametricModels {
  creditWaterfall: {
    ebitda: number;
    capex: number;
    seniorDebt: number;
    mezzDebt: number;
    sofrPct: number;
    seniorSpreadBps: number;
    mezzCouponPct: number;
    amortPct: number;
    epistemicTag: EpistemicTag;
  };
  barbellCarry: {
    notionalUsdM: number;
    frontYieldPct: number;
    longYieldPct: number;
    frontDuration: number;
    longDuration: number;
    presets: { id: string; label: string; frontWeight: number; longWeight: number }[];
    epistemicTag: EpistemicTag;
  };
  bsmGreeks: {
    spot: number;
    strike: number;
    rate: number;
    vol: number;
    tenorYears: number;
    epistemicTag: EpistemicTag;
  };
}

export interface ArsenalItem {
  id: string;
  name: string;
  category: string;
  trigger: string;
  status: "ARMED" | "ACTIVE" | "STANDBY" | "QUARANTINED";
  conviction: number;
  epistemicTag: EpistemicTag;
  description: string;
}

export interface TimeMachineItem {
  id: string;
  year: number;
  name: string;
  peakDrawdownPct: number;
  hyOasPeakBps: number;
  vixPeak: number;
  sofrOrFedFunds: number;
  shockParams: {
    rateShockBps: number;
    spreadShockBps: number;
    volMultiplier: number;
    ebitdaHaircutPct: number;
  };
  narrative: string;
  epistemicTag: EpistemicTag;
}

export interface DeliverableItem {
  id: string;
  title: string;
  type: string;
  status: "PUBLISHED" | "DRAFT" | "SIMULATED" | "PENDING_FEED";
  path: string;
  epistemicTag: EpistemicTag;
  summary: string;
}

export interface DossierItem {
  id: string;
  title: string;
  date: string;
  bluf: string;
  macroRegime: string;
  marketPulse: { metric: string; reading: string; signal: string; epistemicTag: EpistemicTag }[];
  longShortConviction: {
    side: "LONG" | "SHORT" | "HEDGE";
    theme: string;
    instrument: string;
    conviction: number;
    epistemicTag: EpistemicTag;
  }[];
  tape: { ts: string; headline: string; impact: string; epistemicTag: EpistemicTag }[];
  epistemicTag: EpistemicTag;
}

export interface CartridgeConfig {
  meta: CartridgeMeta;
  ticker: TickerItem[];
  kpis: KpiItem[];
  topology: { nodes: TopologyNode[]; edges: TopologyEdge[] };
  scenarios: ScenarioItem[];
  parametricModels: ParametricModels;
  arsenal: ArsenalItem[];
  timeMachine: TimeMachineItem[];
  deliverables: DeliverableItem[];
  dossiers: DossierItem[];
}

export function validateCartridge(candidate: unknown): { ok: boolean; errors: string[] } {
  const errors: string[] = [];
  if (!candidate || typeof candidate !== "object") {
    return { ok: false, errors: ["Cartridge must be a JSON object"] };
  }
  const c = candidate as Record<string, unknown>;
  const reqKeys = [
    "meta",
    "ticker",
    "kpis",
    "topology",
    "scenarios",
    "parametricModels",
    "arsenal",
    "timeMachine",
    "deliverables",
    "dossiers",
  ];
  for (const key of reqKeys) {
    if (!(key in c) || c[key] === null || c[key] === undefined) {
      errors.push(`Missing required top-level key: ${key}`);
    }
  }
  const arrayKeys = ["ticker", "kpis", "scenarios", "arsenal", "timeMachine", "deliverables", "dossiers"];
  for (const key of arrayKeys) {
    if (key in c && !Array.isArray(c[key])) {
      errors.push(`${key} must be an array`);
    }
  }
  if (!c.meta || typeof c.meta !== "object" || Array.isArray(c.meta)) {
    errors.push("meta must be an object");
  }
  const topo = c.topology as Record<string, unknown> | undefined;
  if (!topo || typeof topo !== "object" || !Array.isArray(topo.nodes) || !Array.isArray(topo.edges)) {
    errors.push("topology must contain nodes[] and edges[] arrays");
  }
  const pm = c.parametricModels as Record<string, unknown> | undefined;
  if (!pm || typeof pm !== "object" || !pm.creditWaterfall || !pm.barbellCarry || !pm.bsmGreeks) {
    errors.push("parametricModels must include creditWaterfall, barbellCarry, and bsmGreeks");
  }
  if (Array.isArray(c.ticker) && c.ticker.length < 1) {
    errors.push("ticker must contain at least 1 item");
  }
  if (Array.isArray(c.kpis) && c.kpis.length !== 6) {
    errors.push(`kpis must have exactly 6 items (got ${c.kpis.length})`);
  }
  if (Array.isArray(c.scenarios) && c.scenarios.length !== 6) {
    errors.push(`scenarios must have exactly 6 items (got ${c.scenarios.length})`);
  }
  const checkTags = (node: unknown, path: string): void => {
    if (Array.isArray(node)) {
      node.forEach((v, i) => checkTags(v, `${path}[${i}]`));
    } else if (node && typeof node === "object") {
      const rec = node as Record<string, unknown>;
      if ("epistemicTag" in rec && !VALID_EPISTEMIC_TAGS.includes(rec.epistemicTag as EpistemicTag)) {
        errors.push(`Invalid epistemicTag at ${path}: ${String(rec.epistemicTag)}`);
      }
      for (const [k, v] of Object.entries(rec)) checkTags(v, `${path}.${k}`);
    }
  };
  checkTags(candidate, "root");
  return { ok: errors.length === 0, errors };
}
