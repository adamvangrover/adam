import React, { useState } from "react";
import { barbellCarry, bsmGreeks } from "../core/math";
import { useAnalyticalStore } from "../core/store";

export const ArsenalOracleModule: React.FC = () => {
  const { cartridge, simParams } = useAnalyticalStore();
  const [presetIdx, setPresetIdx] = useState(0);
  const [optionType, setOptionType] = useState<"call" | "put">("put");

  const bb = cartridge.parametricModels.barbellCarry;
  const preset = bb.presets[presetIdx] ?? bb.presets[0];
  const carry = barbellCarry({
    notionalUsdM: bb.notionalUsdM,
    frontWeight: preset.frontWeight,
    longWeight: preset.longWeight,
    frontYieldPct: bb.frontYieldPct,
    longYieldPct: bb.longYieldPct,
    frontDuration: bb.frontDuration,
    longDuration: bb.longDuration,
    shockBps: simParams.rateShockBps,
  });

  const greeks = bsmGreeks({
    ...cartridge.parametricModels.bsmGreeks,
    vol: cartridge.parametricModels.bsmGreeks.vol * simParams.volMultiplier,
    type: optionType,
  });

  return (
    <div className="space-y-4">
      <section className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {cartridge.arsenal.map((item) => (
          <div key={item.id} className="adam-surface p-4">
            <div className="flex items-center justify-between gap-2">
              <strong className="font-mono text-sm">{item.name}</strong>
              <span className="adam-badge" data-epistemic={item.epistemicTag}>
                {item.status}
              </span>
            </div>
            <p className="mt-1 text-xs" style={{ color: "var(--adam-fg-muted)" }}>
              {item.description}
            </p>
            <div className="mt-2 flex items-center justify-between font-mono text-xs">
              <span>Trigger: {item.trigger}</span>
              <span style={{ color: "var(--adam-accent)" }}>
                Conviction: {Math.round(item.conviction * 100)}%
              </span>
            </div>
          </div>
        ))}
      </section>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <section className="adam-surface p-4 font-mono text-xs">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold uppercase" style={{ color: "var(--adam-accent)" }}>
              Barbell Carry Kernel
            </h3>
            <div className="flex gap-1">
              {bb.presets.map((p, idx) => (
                <button
                  key={p.id}
                  type="button"
                  className={`adam-btn ${presetIdx === idx ? "adam-btn-primary" : ""}`}
                  onClick={() => setPresetIdx(idx)}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2">
            <div>Blended Yield: {carry.blendedYieldPct}%</div>
            <div>Duration: {carry.durationYears}y</div>
            <div>Annual Carry: ${carry.annualCarryUsdM}M</div>
            <div>Shock PnL ({simParams.rateShockBps}bp): ${carry.shockPnlUsdM}M</div>
          </div>
        </section>

        <section className="adam-surface p-4 font-mono text-xs">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold uppercase" style={{ color: "var(--adam-accent)" }}>
              BSM Greeks Oracle
            </h3>
            <div className="flex gap-1">
              {(["call", "put"] as const).map((t) => (
                <button
                  key={t}
                  type="button"
                  className={`adam-btn ${optionType === t ? "adam-btn-primary" : ""}`}
                  onClick={() => setOptionType(t)}
                >
                  {t.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
          <div className="mt-3 grid grid-cols-3 gap-2">
            <div>Price: {greeks.price}</div>
            <div>Δ Delta: {greeks.delta}</div>
            <div>Γ Gamma: {greeks.gamma}</div>
            <div>ν Vega: {greeks.vega}</div>
            <div>Θ Theta: {greeks.theta}</div>
          </div>
        </section>
      </div>
    </div>
  );
};
