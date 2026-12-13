import { create } from 'zustand';
import type { CartridgeConfig, ScenarioShocks } from '../cartridges/schema';
import { financeMacroCartridge } from '../cartridges/finance-macro';
import { blankStarterCartridge } from '../cartridges/blank-starter';

export type SkinId = 'obsidian-quant' | 'cyber-retro-95' | 'swiss-editorial' | 'phosphor-terminal' | 'spatial-glass';
export type WorkspaceId = '00' | '01' | '02' | '03' | '04' | '05';
export type FxCurrency = 'USD' | 'EUR' | 'GBP' | 'JPY';

export const SKINS: { id: SkinId; label: string }[] = [
  { id: 'obsidian-quant', label: 'Obsidian Quant' },
  { id: 'cyber-retro-95', label: 'Cyber Retro 95' },
  { id: 'swiss-editorial', label: 'Swiss Editorial' },
  { id: 'phosphor-terminal', label: 'Phosphor Terminal' },
  { id: 'spatial-glass', label: 'Spatial Glass' },
];

export const WORKSPACES: { id: WorkspaceId; label: string; short: string }[] = [
  { id: '00', label: '00 // Split OS', short: 'Split' },
  { id: '01', label: '01 // Neural IDE', short: 'IDE' },
  { id: '02', label: '02 // Scenario Lab', short: 'Scenarios' },
  { id: '03', label: '03 // Arsenal Oracle', short: 'Arsenal' },
  { id: '04', label: '04 // Time Machine', short: 'Time' },
  { id: '05', label: '05 // Artifact Studio', short: 'Studio' },
];

export const FX_RATES: Record<FxCurrency, number> = {
  USD: 1.0,
  EUR: 0.94,
  GBP: 0.79,
  JPY: 154.2,
};

export interface SimParams {
  spreadShockBps: number;
  yieldShockBps: number;
  mcMode: 'QMC' | 'MC';
  mcPaths: number;
  mcSeed: number;
  volMultiplier: number;
  l0Binary: number;
  groundingG: number;
  reliabilityR: number;
  lineageL: number;
  shockOverrides: Partial<ScenarioShocks> | null;
  injectedLabel: string | null;
}

export interface FxPreferences {
  currency: FxCurrency;
  rate: number;
}

interface StoreState {
  activeSkin: SkinId;
  activeCartridgeId: string;
  cartridges: Record<string, CartridgeConfig>;
  activeWorkspace: WorkspaceId;
  activeScenarioId: string;
  simParams: SimParams;
  fxPreferences: FxPreferences;
  paletteOpen: boolean;
  hudExpanded: boolean;
  audioEnabled: boolean;
  setSkin: (skin: SkinId) => void;
  setCartridge: (id: string) => void;
  registerCartridge: (c: CartridgeConfig) => void;
  setWorkspace: (ws: WorkspaceId) => void;
  setScenario: (id: string) => void;
  updateSimParams: (patch: Partial<SimParams>) => void;
  injectShock: (label: string, shocks: ScenarioShocks) => void;
  clearInjectedShock: () => void;
  setFxCurrency: (currency: FxCurrency) => void;
  setPaletteOpen: (open: boolean) => void;
  setHudExpanded: (open: boolean) => void;
  toggleAudio: () => void;
}

const VALID_SKINS = new Set<string>(SKINS.map((s) => s.id));
const VALID_WS = new Set<string>(WORKSPACES.map((w) => w.id));

function readInitialSkin(): SkinId {
  try {
    const p = new URLSearchParams(window.location.search).get('skin');
    if (p && VALID_SKINS.has(p)) return p as SkinId;
    const saved = localStorage.getItem('adam_os_skin');
    if (saved && VALID_SKINS.has(saved)) return saved as SkinId;
  } catch {
    /* ignore */
  }
  return 'obsidian-quant';
}

function readInitialWorkspace(): WorkspaceId {
  try {
    const p = new URLSearchParams(window.location.search).get('ws');
    if (p && VALID_WS.has(p)) return p as WorkspaceId;
    const saved = localStorage.getItem('adam_os_ws');
    if (saved && VALID_WS.has(saved)) return saved as WorkspaceId;
  } catch {
    /* ignore */
  }
  return '00';
}

function readInitialCartridge(): string {
  try {
    const p = new URLSearchParams(window.location.search).get('cartridge');
    if (p === 'finance-macro' || p === 'blank-starter') return p;
    const saved = localStorage.getItem('adam_os_cartridge');
    if (saved === 'finance-macro' || saved === 'blank-starter') return saved;
  } catch {
    /* ignore */
  }
  return 'finance-macro';
}

function applyDomSkin(skin: SkinId) {
  if (typeof document !== 'undefined') {
    document.documentElement.setAttribute('data-skin', skin);
  }
  try {
    localStorage.setItem('adam_os_skin', skin);
  } catch {
    /* ignore */
  }
}

const initialSkin = readInitialSkin();
applyDomSkin(initialSkin);

const initialCartridgeId = readInitialCartridge();
const initialCartridges: Record<string, CartridgeConfig> = {
  [financeMacroCartridge.id]: financeMacroCartridge,
  [blankStarterCartridge.id]: blankStarterCartridge,
};
const activeInitCartridge = initialCartridges[initialCartridgeId] ?? financeMacroCartridge;
const initGate = activeInitCartridge.parametricModels.l0Gate;

export const useOsStore = create<StoreState>((set) => ({
  activeSkin: initialSkin,
  activeCartridgeId: activeInitCartridge.id,
  cartridges: initialCartridges,
  activeWorkspace: readInitialWorkspace(),
  activeScenarioId: activeInitCartridge.scenarios[0]?.id ?? '',
  simParams: {
    spreadShockBps: 0,
    yieldShockBps: 0,
    mcMode: 'QMC',
    mcPaths: 512,
    mcSeed: 20261211,
    volMultiplier: 1.0,
    l0Binary: initGate.l0Binary,
    groundingG: initGate.groundingG,
    reliabilityR: initGate.reliabilityR,
    lineageL: initGate.lineageL,
    shockOverrides: null,
    injectedLabel: null,
  },
  fxPreferences: { currency: 'USD', rate: 1.0 },
  paletteOpen: false,
  hudExpanded: false,
  audioEnabled: false,

  setSkin: (skin) => {
    applyDomSkin(skin);
    set({ activeSkin: skin });
  },

  setCartridge: (id) =>
    set((state) => {
      const target = state.cartridges[id];
      if (!target) return state;
      try {
        localStorage.setItem('adam_os_cartridge', id);
      } catch {
        /* ignore */
      }
      const g = target.parametricModels.l0Gate;
      return {
        activeCartridgeId: id,
        activeScenarioId: target.scenarios[0]?.id ?? '',
        simParams: {
          ...state.simParams,
          l0Binary: g.l0Binary,
          groundingG: g.groundingG,
          reliabilityR: g.reliabilityR,
          lineageL: g.lineageL,
          shockOverrides: null,
          injectedLabel: null,
        },
      };
    }),

  registerCartridge: (c) =>
    set((state) => ({
      cartridges: { ...state.cartridges, [c.id]: c },
      activeCartridgeId: c.id,
      activeScenarioId: c.scenarios[0]?.id ?? '',
    })),

  setWorkspace: (ws) => {
    try {
      localStorage.setItem('adam_os_ws', ws);
    } catch {
      /* ignore */
    }
    set({ activeWorkspace: ws });
  },

  setScenario: (id) =>
    set((state) => ({
      activeScenarioId: id,
      simParams: { ...state.simParams, shockOverrides: null, injectedLabel: null },
    })),

  updateSimParams: (patch) =>
    set((state) => ({ simParams: { ...state.simParams, ...patch } })),

  injectShock: (label, shocks) =>
    set((state) => ({
      activeWorkspace: state.activeWorkspace === '00' ? '00' : '02',
      simParams: {
        ...state.simParams,
        shockOverrides: shocks,
        injectedLabel: label,
        spreadShockBps: Math.max(0, shocks.creditSpreadBps - 145),
        yieldShockBps: Math.round((shocks.ust10yPct - 4.91) * 100),
      },
    })),

  clearInjectedShock: () =>
    set((state) => ({
      simParams: { ...state.simParams, shockOverrides: null, injectedLabel: null, spreadShockBps: 0, yieldShockBps: 0 },
    })),

  setFxCurrency: (currency) => set({ fxPreferences: { currency, rate: FX_RATES[currency] } }),
  setPaletteOpen: (open) => set({ paletteOpen: open }),
  setHudExpanded: (open) => set({ hudExpanded: open }),
  toggleAudio: () => set((state) => ({ audioEnabled: !state.audioEnabled })),
}));

export function selectActiveCartridge(state: StoreState): CartridgeConfig {
  return state.cartridges[state.activeCartridgeId] ?? financeMacroCartridge;
}
