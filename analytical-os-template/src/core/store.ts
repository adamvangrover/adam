import { create } from "zustand";
import { FINANCE_MACRO_CARTRIDGE } from "../cartridges/finance-macro";
import { BLANK_STARTER_CARTRIDGE } from "../cartridges/blank-starter";
import { VALID_SKINS, type CartridgeConfig, type SkinId } from "../cartridges/schema";

export type WorkspaceId = "ide" | "scenario" | "arsenal" | "timemachine" | "artifacts";

export interface SimParams {
  rateShockBps: number;
  spreadShockBps: number;
  volMultiplier: number;
  ebitdaHaircutPct: number;
  driftPct: number;
  seed: number;
}

export interface FxPreferences {
  audioEnabled: boolean;
  reducedMotion: boolean;
  showHud: boolean;
}

export interface AnalyticalOsState {
  skin: SkinId;
  cartridgeId: string;
  cartridge: CartridgeConfig;
  workspace: WorkspaceId;
  selectedScenarioId: string;
  simParams: SimParams;
  fxPreferences: FxPreferences;
  commandPaletteOpen: boolean;
  injectedShockLabel: string | null;
  setSkin: (skin: SkinId) => void;
  setWorkspace: (workspace: WorkspaceId) => void;
  setCartridgeById: (id: "finance-macro" | "blank-starter") => void;
  setCustomCartridge: (cartridge: CartridgeConfig) => void;
  selectScenario: (scenarioId: string) => void;
  updateSimParams: (patch: Partial<SimParams>) => void;
  injectCrisisShock: (label: string, params: Partial<SimParams>) => void;
  toggleFx: (key: keyof FxPreferences) => void;
  setCommandPaletteOpen: (open: boolean) => void;
}

const SKIN_KEY = "adam_os_skin";
const LEGACY_SKIN_KEY = "adam.skin";
const STATE_KEY = "adam.analytical-os.v1";

function isSkin(v: string | null): v is SkinId {
  return Boolean(v && VALID_SKINS.some((s) => s.id === v));
}

function hydrateInitial(): {
  skin: SkinId;
  workspace: WorkspaceId;
  selectedScenarioId: string;
  simParams: SimParams;
  fxPreferences: FxPreferences;
} {
  let skin: SkinId = "obsidian-quant";
  let workspace: WorkspaceId = "scenario";
  let selectedScenarioId: string = FINANCE_MACRO_CARTRIDGE.scenarios[0].id;
  let simParams: SimParams = {
    rateShockBps: 0,
    spreadShockBps: 0,
    volMultiplier: 1.0,
    ebitdaHaircutPct: 0,
    driftPct: 4.5,
    seed: 42,
  };
  let fxPreferences: FxPreferences = {
    audioEnabled: false,
    reducedMotion:
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true,
    showHud: true,
  };

  try {
    const raw = localStorage.getItem(STATE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed.simParams) simParams = { ...simParams, ...parsed.simParams };
      if (parsed.fxPreferences) fxPreferences = { ...fxPreferences, ...parsed.fxPreferences };
      if (parsed.workspace) workspace = parsed.workspace;
      if (typeof parsed.selectedScenarioId === "string") selectedScenarioId = parsed.selectedScenarioId;
    }
    const storedSkin = localStorage.getItem(SKIN_KEY) || localStorage.getItem(LEGACY_SKIN_KEY);
    if (isSkin(storedSkin)) skin = storedSkin;
  } catch {
    /* ignore private mode */
  }

  try {
    const params = new URLSearchParams(window.location.search);
    const qSkin = params.get("skin");
    if (isSkin(qSkin)) skin = qSkin;
    const qWs = params.get("workspace") as WorkspaceId | null;
    if (qWs && ["ide", "scenario", "arsenal", "timemachine", "artifacts"].includes(qWs)) {
      workspace = qWs;
    }
  } catch {
    /* ignore */
  }

  applySkinDom(skin);
  return { skin, workspace, selectedScenarioId, simParams, fxPreferences };
}

function applySkinDom(skin: SkinId): void {
  if (typeof document === "undefined") return;
  document.documentElement.setAttribute("data-skin", skin);
  const meta = VALID_SKINS.find((s) => s.id === skin);
  if (meta) {
    document.documentElement.classList.toggle("dark", meta.mode === "dark");
  }
}

function persistState(partial: {
  workspace: WorkspaceId;
  selectedScenarioId: string;
  simParams: SimParams;
  fxPreferences: FxPreferences;
}): void {
  try {
    localStorage.setItem(STATE_KEY, JSON.stringify(partial));
  } catch {
    /* ignore */
  }
}

const init = hydrateInitial();

export const useAnalyticalStore = create<AnalyticalOsState>((set, get) => ({
  skin: init.skin,
  cartridgeId: FINANCE_MACRO_CARTRIDGE.meta.id,
  cartridge: FINANCE_MACRO_CARTRIDGE,
  workspace: init.workspace,
  selectedScenarioId: init.selectedScenarioId,
  simParams: init.simParams,
  fxPreferences: init.fxPreferences,
  commandPaletteOpen: false,
  injectedShockLabel: null,

  setSkin: (skin) => {
    applySkinDom(skin);
    try {
      localStorage.setItem(SKIN_KEY, skin);
    } catch {
      /* ignore */
    }
    set({ skin });
  },

  setWorkspace: (workspace) => {
    set({ workspace });
    const s = get();
    persistState({
      workspace,
      selectedScenarioId: s.selectedScenarioId,
      simParams: s.simParams,
      fxPreferences: s.fxPreferences,
    });
  },

  setCartridgeById: (id) => {
    const next = id === "blank-starter" ? BLANK_STARTER_CARTRIDGE : FINANCE_MACRO_CARTRIDGE;
    set({
      cartridgeId: next.meta.id,
      cartridge: next,
      selectedScenarioId: next.scenarios[0].id,
    });
  },

  setCustomCartridge: (cartridge) => {
    set({
      cartridgeId: cartridge.meta.id,
      cartridge,
      selectedScenarioId: cartridge.scenarios[0]?.id ?? "",
    });
  },

  selectScenario: (scenarioId) => {
    const scn = get().cartridge.scenarios.find((x) => x.id === scenarioId);
    const nextSim = scn
      ? { ...get().simParams, rateShockBps: scn.shockBps, spreadShockBps: 0 }
      : get().simParams;
    set({ selectedScenarioId: scenarioId, simParams: nextSim, injectedShockLabel: null });
    const s = get();
    persistState({
      workspace: s.workspace,
      selectedScenarioId: scenarioId,
      simParams: nextSim,
      fxPreferences: s.fxPreferences,
    });
  },

  updateSimParams: (patch) => {
    const simParams = { ...get().simParams, ...patch };
    set({ simParams });
    const s = get();
    persistState({
      workspace: s.workspace,
      selectedScenarioId: s.selectedScenarioId,
      simParams,
      fxPreferences: s.fxPreferences,
    });
  },

  injectCrisisShock: (label, params) => {
    const simParams = { ...get().simParams, ...params };
    set({ simParams, injectedShockLabel: label, workspace: "scenario" });
    const s = get();
    persistState({
      workspace: "scenario",
      selectedScenarioId: s.selectedScenarioId,
      simParams,
      fxPreferences: s.fxPreferences,
    });
  },

  toggleFx: (key) => {
    const fxPreferences = { ...get().fxPreferences, [key]: !get().fxPreferences[key] };
    set({ fxPreferences });
    const s = get();
    persistState({
      workspace: s.workspace,
      selectedScenarioId: s.selectedScenarioId,
      simParams: s.simParams,
      fxPreferences,
    });
  },

  setCommandPaletteOpen: (open) => set({ commandPaletteOpen: open }),
}));
