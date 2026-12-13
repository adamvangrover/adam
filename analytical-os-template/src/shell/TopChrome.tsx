import React from "react";
import { VALID_SKINS, type SkinId } from "../cartridges/schema";
import { playTone } from "../core/audio";
import { useAnalyticalStore, type WorkspaceId } from "../core/store";

const TABS: { id: WorkspaceId; label: string; short: string }[] = [
  { id: "ide", label: "01 // Neural IDE", short: "IDE" },
  { id: "scenario", label: "02 // Scenario Lab", short: "Scenarios" },
  { id: "arsenal", label: "03 // Arsenal Oracle", short: "Arsenal" },
  { id: "timemachine", label: "04 // Time Machine", short: "Time" },
  { id: "artifacts", label: "05 // Artifact Studio", short: "Studio" },
];

export const TopChrome: React.FC = () => {
  const {
    skin,
    setSkin,
    cartridge,
    cartridgeId,
    setCartridgeById,
    workspace,
    setWorkspace,
    fxPreferences,
    setCommandPaletteOpen,
  } = useAnalyticalStore();

  const tickerItems = fxPreferences.reducedMotion
    ? cartridge.ticker
    : [...cartridge.ticker, ...cartridge.ticker];

  return (
    <header className="adam-elevated sticky top-0 z-20 border-b">
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2">
        <div className="flex items-center gap-3">
          <span className="font-mono text-sm font-bold tracking-wider" style={{ color: "var(--adam-accent)" }}>
            ADAM ANALYTICAL OS // v{cartridge.meta.version}
          </span>
          <span className="adam-badge" data-epistemic="LIVE_OBSERVED">
            L0 GATE: PASS
          </span>
          <select
            aria-label="Select Cartridge"
            className="adam-skin-select"
            value={cartridgeId === "blank-starter" ? "blank-starter" : "finance-macro"}
            onChange={(e) => {
              playTone("click", fxPreferences.audioEnabled);
              setCartridgeById(e.target.value as "finance-macro" | "blank-starter");
            }}
          >
            <option value="finance-macro">Cartridge: Finance &amp; Macro</option>
            <option value="blank-starter">Cartridge: Blank Starter</option>
          </select>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            className="adam-btn"
            onClick={() => setCommandPaletteOpen(true)}
            aria-label="Open Command Palette"
          >
            Cmd+K
          </button>
          <div data-skin-switcher="react" className="adam-skin-switcher">
            <label htmlFor="react-skin-select" className="opacity-75">
              SKIN
            </label>
            <select
              id="react-skin-select"
              className="adam-skin-select"
              aria-label="Select ADAM OS skin"
              value={skin}
              onChange={(e) => {
                playTone("click", fxPreferences.audioEnabled);
                setSkin(e.target.value as SkinId);
              }}
            >
              {VALID_SKINS.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Live Tape Ticker */}
      <div
        className={`${fxPreferences.reducedMotion ? "overflow-x-auto" : "overflow-hidden"} border-y px-3 py-1 font-mono text-xs`}
        style={{ borderColor: "var(--adam-border)", background: "var(--adam-bg)" }}
      >
        <div
          className="adam-ticker-track"
          style={fxPreferences.reducedMotion ? { animation: "none" } : undefined}
        >
          {tickerItems.map((t, idx) => (
            <span key={`${t.symbol}-${idx}`} className="inline-flex items-center gap-1.5">
              <strong style={{ color: "var(--adam-accent)" }}>{t.symbol}</strong>
              <span>
                {t.value} {t.unit}
              </span>
              <span style={{ color: "var(--adam-fg-muted)" }}>({t.delta})</span>
              <span className="adam-badge" data-epistemic={t.epistemicTag}>
                {t.epistemicTag}
              </span>
            </span>
          ))}
        </div>
      </div>

      {/* Workspace Navigation */}
      <nav aria-label="Workspaces" className="flex flex-wrap gap-1 px-4 py-1.5">
        {TABS.map((t) => {
          const active = workspace === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => {
                playTone("click", fxPreferences.audioEnabled);
                setWorkspace(t.id);
              }}
              className={`adam-btn ${active ? "adam-btn-primary" : ""}`}
              aria-current={active ? "page" : undefined}
            >
              <span className="hidden md:inline">{t.label}</span>
              <span className="md:hidden">{t.short}</span>
            </button>
          );
        })}
      </nav>
    </header>
  );
};
