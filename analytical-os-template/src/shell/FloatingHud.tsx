import React from "react";
import { useAnalyticalStore } from "../core/store";

export const FloatingHud: React.FC = () => {
  const { fxPreferences, toggleFx, injectedShockLabel, simParams } = useAnalyticalStore();

  if (!fxPreferences.showHud) {
    return (
      <button
        type="button"
        aria-label="Show Runtime HUD"
        className="adam-btn fixed bottom-10 right-4 z-30 hidden !text-[10px] lg:block"
        onClick={() => toggleFx("showHud")}
      >
        SHOW HUD
      </button>
    );
  }

  return (
    <aside
      aria-label="Runtime HUD"
      className="adam-surface fixed bottom-10 right-4 z-30 hidden max-w-xs p-3 font-mono text-xs lg:block"
    >
      <div className="flex items-center justify-between gap-3">
        <strong style={{ color: "var(--adam-accent)" }}>HUD // TELEMETRY</strong>
        <button type="button" className="adam-btn !px-1.5 !py-0.5 text-[10px]" onClick={() => toggleFx("showHud")}>
          HIDE
        </button>
      </div>
      <div className="mt-2 space-y-1" style={{ color: "var(--adam-fg-muted)" }}>
        <div>Rate Shock: {simParams.rateShockBps >= 0 ? `+${simParams.rateShockBps}` : simParams.rateShockBps} bps</div>
        <div>Vol Mult: {simParams.volMultiplier.toFixed(2)}x | EBITDA: -{simParams.ebitdaHaircutPct}%</div>
        {injectedShockLabel && (
          <div style={{ color: "var(--adam-warn)" }}>Active Shock: {injectedShockLabel}</div>
        )}
      </div>
      <div className="mt-2 flex gap-1.5">
        <button type="button" className="adam-btn !text-[10px]" onClick={() => toggleFx("audioEnabled")}>
          Audio: {fxPreferences.audioEnabled ? "ON" : "OFF"}
        </button>
        <button type="button" className="adam-btn !text-[10px]" onClick={() => toggleFx("reducedMotion")}>
          Motion: {fxPreferences.reducedMotion ? "REDUCED" : "FULL"}
        </button>
      </div>
    </aside>
  );
};
