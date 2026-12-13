import { useMemo } from 'react';
import { useOsStore, selectActiveCartridge } from '../core/store';
import { l0Gate } from '../core/quant';
import { buildProvTrace } from '../core/provenance';

export function FloatingHud() {
  const expanded = useOsStore((s) => s.hudExpanded);
  const setExpanded = useOsStore((s) => s.setHudExpanded);
  const simParams = useOsStore((s) => s.simParams);
  const updateSimParams = useOsStore((s) => s.updateSimParams);
  const cartridge = useOsStore(selectActiveCartridge);

  const gate = useMemo(
    () =>
      l0Gate({
        l0Binary: simParams.l0Binary,
        groundingG: simParams.groundingG,
        reliabilityR: simParams.reliabilityR,
        lineageL: simParams.lineageL,
        autonomousMin: cartridge.parametricModels.l0Gate.autonomousMin,
        hitlMin: cartridge.parametricModels.l0Gate.hitlMin,
      }),
    [simParams, cartridge],
  );

  const trace = useMemo(
    () =>
      buildProvTrace({
        activity: 'l0-multiplicative-gate',
        entity: cartridge.id,
        runtimeDate: cartridge.meta.runtimeDate,
        jsonLogicVersion: cartridge.meta.jsonLogicVersion ?? 'pdil_v30.next',
        epistemic: simParams.injectedLabel ? 'STRESS_SIM_TAIL' : 'LIVE_OBSERVED',
        used: { l0: simParams.l0Binary, G: simParams.groundingG, R: simParams.reliabilityR, L: simParams.lineageL },
        generated: { final: gate.final, tier: gate.tier },
        l0Gate: { final: gate.final, tier: gate.tier },
      }),
    [cartridge, simParams, gate],
  );

  const badgeColor =
    gate.tier === 'AUTONOMOUS' ? 'text-accent2' : gate.tier === 'HITL_REQUIRED' ? 'text-warn' : 'text-danger';

  return (
    <aside className="fixed bottom-10 right-3 z-40 no-print" aria-label="L0 Multiplicative Safety Gate HUD">
      <div className="adam-panel p-2.5 w-72 text-xs font-mono">
        <button
          type="button"
          onClick={() => setExpanded(!expanded)}
          className="w-full flex items-center justify-between text-left"
        >
          <span className="font-bold text-primary">L0 SAFETY GATE</span>
          <span className={`font-bold ${badgeColor}`}>
            {gate.final.toFixed(3)} · {gate.tier}
          </span>
        </button>

        {expanded && (
          <div className="mt-2.5 space-y-2 border-t border-border pt-2">
            <div className="text-[11px] text-muted">{gate.formula}</div>
            <label className="flex items-center justify-between">
              <span>L0 Invariant (0/1)</span>
              <input
                type="checkbox"
                checked={simParams.l0Binary === 1}
                onChange={(e) => updateSimParams({ l0Binary: e.target.checked ? 1 : 0 })}
              />
            </label>
            <label className="block">
              <div className="flex justify-between">
                <span>G (Grounding 0.45)</span>
                <span>{simParams.groundingG.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={simParams.groundingG}
                onChange={(e) => updateSimParams({ groundingG: Number(e.target.value) })}
                className="w-full"
              />
            </label>
            <label className="block">
              <div className="flex justify-between">
                <span>R (Reliability 0.35)</span>
                <span>{simParams.reliabilityR.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={simParams.reliabilityR}
                onChange={(e) => updateSimParams({ reliabilityR: Number(e.target.value) })}
                className="w-full"
              />
            </label>
            <label className="block">
              <div className="flex justify-between">
                <span>L (Lineage 0.20)</span>
                <span>{simParams.lineageL.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={simParams.lineageL}
                onChange={(e) => updateSimParams({ lineageL: Number(e.target.value) })}
                className="w-full"
              />
            </label>
            <div className="text-[10px] text-muted break-all">
              PROV-O SHA-256: <span className="text-accent">{String(trace.sha256).slice(0, 24)}…</span>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
