import React from "react";
import { playTone } from "../core/audio";
import { useAnalyticalStore } from "../core/store";

export const TimeMachineModule: React.FC = () => {
  const { cartridge, injectCrisisShock, fxPreferences, injectedShockLabel } = useAnalyticalStore();

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-mono text-sm font-bold uppercase" style={{ color: "var(--adam-accent)" }}>
          Historical Crisis Time-Machine (1929–2026)
        </h2>
        {injectedShockLabel && (
          <span className="adam-badge" data-epistemic="STRESS_SIM_TAIL">
            ACTIVE: {injectedShockLabel}
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
        {cartridge.timeMachine.map((crisis) => (
          <div key={crisis.id} className="adam-surface flex flex-col justify-between p-4">
            <div>
              <div className="flex items-center justify-between">
                <span className="font-mono text-lg font-bold" style={{ color: "var(--adam-danger)" }}>
                  {crisis.year}
                </span>
                <span className="adam-badge" data-epistemic={crisis.epistemicTag}>
                  {crisis.epistemicTag}
                </span>
              </div>
              <h3 className="mt-1 font-mono text-sm font-bold">{crisis.name}</h3>
              <p className="mt-1 text-xs" style={{ color: "var(--adam-fg-muted)" }}>
                {crisis.narrative}
              </p>
              <div className="mt-3 grid grid-cols-2 gap-1 font-mono text-[11px]">
                <div>Drawdown: {crisis.peakDrawdownPct}%</div>
                <div>HY Peak: {crisis.hyOasPeakBps} bps</div>
                <div>VIX Peak: {crisis.vixPeak}</div>
                <div>Policy Rate: {crisis.sofrOrFedFunds}%</div>
              </div>
            </div>
            <button
              type="button"
              className="adam-btn adam-btn-primary mt-4 w-full"
              onClick={() => {
                playTone("shock", fxPreferences.audioEnabled);
                injectCrisisShock(crisis.name, crisis.shockParams);
              }}
            >
              Inject Shock &rarr; Scenario Lab
            </button>
          </div>
        ))}
      </div>
    </div>
  );
};
