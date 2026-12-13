import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Chart,
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Filler,
  Tooltip,
  Legend,
} from 'chart.js';
import { useOsStore, selectActiveCartridge } from '../core/store';
import { monteCarloFan } from '../core/quant';
import { EpistemicBadge } from '../shell/EpistemicBadge';

Chart.register(LineController, LineElement, PointElement, LinearScale, CategoryScale, Filler, Tooltip, Legend);

function readCssVar(name: string, fallback: string): string {
  if (typeof window === 'undefined') return fallback;
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

export function ScenarioLabModule() {
  const cartridge = useOsStore(selectActiveCartridge);
  const activeSkin = useOsStore((s) => s.activeSkin);
  const activeScenarioId = useOsStore((s) => s.activeScenarioId);
  const setScenario = useOsStore((s) => s.setScenario);
  const simParams = useOsStore((s) => s.simParams);
  const updateSimParams = useOsStore((s) => s.updateSimParams);
  const clearInjectedShock = useOsStore((s) => s.clearInjectedShock);
  const [resizeTick, setResizeTick] = useState(0);

  const forwardRef = useRef<HTMLCanvasElement | null>(null);
  const fanRef = useRef<HTMLCanvasElement | null>(null);
  const forwardChartRef = useRef<Chart | null>(null);
  const fanChartRef = useRef<Chart | null>(null);

  const scenario = useMemo(
    () => cartridge.scenarios.find((s) => s.id === activeScenarioId) ?? cartridge.scenarios[0],
    [cartridge, activeScenarioId],
  );

  const effectiveShocks = simParams.shockOverrides ?? scenario.shocks;
  const effectiveEpistemic = simParams.shockOverrides ? 'STRESS_SIM_TAIL' : scenario.epistemic;

  const fan = useMemo(() => {
    const startVal = simParams.shockOverrides
      ? Math.max(1, scenario.monteCarloParams.startVal * (1 + (effectiveShocks.spxShockPct ?? 0) / 100))
      : scenario.monteCarloParams.startVal;
    const baseVol = simParams.shockOverrides
      ? Math.max(0.05, (effectiveShocks.vix ?? scenario.monteCarloParams.volAnnual * 100) / 100)
      : scenario.monteCarloParams.volAnnual;
    return monteCarloFan({
      startVal,
      driftAnnual: scenario.monteCarloParams.driftAnnual,
      volAnnual: Math.max(0.05, baseVol * simParams.volMultiplier),
      horizonMonths: scenario.monteCarloParams.horizonMonths,
      paths: simParams.mcPaths,
      seed: simParams.mcSeed,
      mode: simParams.mcMode,
    });
  }, [scenario, simParams.shockOverrides, effectiveShocks, simParams.volMultiplier, simParams.mcPaths, simParams.mcSeed, simParams.mcMode]);

  /* Recreate charts on window resize (debounced) */
  useEffect(() => {
    let timer: number | undefined;
    const onResize = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => setResizeTick((t) => t + 1), 150);
    };
    window.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      window.clearTimeout(timer);
    };
  }, []);

  /* Destroy and recreate Chart.js instances on skin, cartridge, scenario, simParams, or resize */
  useEffect(() => {
    const accent = readCssVar('--accent-primary', '#38bdf8');
    const accent2 = readCssVar('--accent-secondary', '#34d399');
    const danger = readCssVar('--accent-danger', '#f87171');
    const muted = readCssVar('--text-muted', '#9aa7bd');
    const border = readCssVar('--border-color', '#242d40');

    if (forwardChartRef.current) {
      forwardChartRef.current.destroy();
      forwardChartRef.current = null;
    }
    if (fanChartRef.current) {
      fanChartRef.current.destroy();
      fanChartRef.current = null;
    }

    if (forwardRef.current) {
      const shiftedValues = scenario.forwardCurve.values.map((v) =>
        Number((v + simParams.yieldShockBps / 100).toFixed(2)),
      );
      forwardChartRef.current = new Chart(forwardRef.current, {
        type: 'line',
        data: {
          labels: scenario.forwardCurve.labels,
          datasets: [
            {
              label: `Forward Rate Curve (${effectiveEpistemic === 'LIVE_OBSERVED' ? 'LIVE' : 'SIM'}) %`,
              data: shiftedValues,
              borderColor: effectiveEpistemic === 'LIVE_OBSERVED' ? accent2 : danger,
              backgroundColor: 'transparent',
              tension: 0.25,
              borderWidth: 2,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          plugins: { legend: { labels: { color: muted, font: { size: 11 } } } },
          scales: {
            x: { ticks: { color: muted }, grid: { color: border } },
            y: { ticks: { color: muted }, grid: { color: border } },
          },
        },
      });
    }

    if (fanRef.current) {
      fanChartRef.current = new Chart(fanRef.current, {
        type: 'line',
        data: {
          labels: fan.labels,
          datasets: [
            { label: 'P95 (Upper)', data: fan.p95, borderColor: accent2, borderDash: [4, 4], tension: 0.2, pointRadius: 0 },
            { label: `P50 Median (${simParams.mcMode})`, data: fan.p50, borderColor: accent, borderWidth: 2, tension: 0.2, pointRadius: 1 },
            { label: 'P05 (Tail)', data: fan.p05, borderColor: danger, borderDash: [4, 4], tension: 0.2, pointRadius: 0 },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          plugins: { legend: { labels: { color: muted, font: { size: 11 } } } },
          scales: {
            x: { ticks: { color: muted }, grid: { color: border } },
            y: { ticks: { color: muted }, grid: { color: border } },
          },
        },
      });
    }

    return () => {
      forwardChartRef.current?.destroy();
      forwardChartRef.current = null;
      fanChartRef.current?.destroy();
      fanChartRef.current = null;
    };
  }, [activeSkin, cartridge.id, scenario, simParams.yieldShockBps, simParams.mcMode, fan, effectiveEpistemic, resizeTick]);

  return (
    <section className="adam-panel p-4 space-y-4" aria-label="Scenario Lab">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
        <div>
          <h2 className="text-base font-bold text-primary">02 // Scenario Lab & Monte Carlo / QMC Fan Engine</h2>
          <p className="text-xs text-muted">{scenario.narrative}</p>
        </div>
        <div className="flex items-center gap-2">
          <EpistemicBadge tag={effectiveEpistemic} />
          {simParams.injectedLabel && (
            <button
              type="button"
              onClick={clearInjectedShock}
              className="text-xs font-mono px-2 py-0.5 rounded border border-danger text-danger hover:bg-elevated"
            >
              Clear Shock: {simParams.injectedLabel}
            </button>
          )}
        </div>
      </div>

      {/* Scenario Selector */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
        {cartridge.scenarios.map((sc) => (
          <button
            key={sc.id}
            type="button"
            onClick={() => setScenario(sc.id)}
            className={`p-2.5 text-left rounded border font-mono text-xs transition ${
              sc.id === scenario.id ? 'border-accent bg-elevated' : 'border-border bg-inset hover:border-muted'
            }`}
          >
            <div className="flex items-center justify-between gap-1">
              <span className="font-bold text-primary truncate">{sc.name}</span>
              <EpistemicBadge tag={sc.epistemic} />
            </div>
            <div className="mt-1 text-[11px] text-muted">
              10Y {sc.shocks.ust10yPct}% · VIX {sc.shocks.vix} · Brent ${sc.shocks.brentUsd}
            </div>
          </button>
        ))}
      </div>

      {/* Controls */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 adam-inset p-3 text-xs font-mono">
        <label className="block">
          <div className="flex justify-between text-muted"><span>Credit Spread Shock</span><strong className="text-primary">+{simParams.spreadShockBps} bps</strong></div>
          <input type="range" min={0} max={Math.max(1000, simParams.spreadShockBps)} step={1} value={simParams.spreadShockBps} onChange={(e) => updateSimParams({ spreadShockBps: Number(e.target.value) })} className="w-full" />
        </label>
        <label className="block">
          <div className="flex justify-between text-muted"><span>Parallel Yield Shift</span><strong className="text-primary">{simParams.yieldShockBps} bps</strong></div>
          <input type="range" min={-200} max={Math.max(500, simParams.yieldShockBps)} step={1} value={simParams.yieldShockBps} onChange={(e) => updateSimParams({ yieldShockBps: Number(e.target.value) })} className="w-full" />
        </label>
        <label className="block">
          <div className="flex justify-between text-muted"><span>Vol Multiplier</span><strong className="text-primary">{simParams.volMultiplier.toFixed(2)}x</strong></div>
          <input type="range" min={0.5} max={2.5} step={0.1} value={simParams.volMultiplier} onChange={(e) => updateSimParams({ volMultiplier: Number(e.target.value) })} className="w-full" />
        </label>
        <div className="flex items-center justify-between gap-2">
          <span className="text-muted">Sampling:</span>
          <div className="flex gap-1">
            {(['QMC', 'MC'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => updateSimParams({ mcMode: m })}
                className={`px-2 py-1 rounded border ${simParams.mcMode === m ? 'border-accent text-accent bg-elevated' : 'border-border text-muted'}`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Shock Readout */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 text-xs font-mono">
        <div className="adam-elevated p-2"><div className="text-muted text-[10px]">Brent</div><strong>${effectiveShocks.brentUsd}</strong></div>
        <div className="adam-elevated p-2"><div className="text-muted text-[10px]">US 10Y</div><strong>{effectiveShocks.ust10yPct}%</strong></div>
        <div className="adam-elevated p-2"><div className="text-muted text-[10px]">VIX</div><strong>{effectiveShocks.vix}</strong></div>
        <div className="adam-elevated p-2"><div className="text-muted text-[10px]">DXY</div><strong>{effectiveShocks.dxy}</strong></div>
        <div className="adam-elevated p-2"><div className="text-muted text-[10px]">SPX Shock</div><strong>{effectiveShocks.spxShockPct}%</strong></div>
        <div className="adam-elevated p-2"><div className="text-muted text-[10px]">HY Spread</div><strong>{effectiveShocks.creditSpreadBps} bps</strong></div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div className="adam-inset p-3 h-64">
          <canvas ref={forwardRef} aria-label="Forward Rate Curve Chart" />
        </div>
        <div className="adam-inset p-3 h-64">
          <canvas ref={fanRef} aria-label="Monte Carlo QMC Fan Chart" />
        </div>
      </div>
    </section>
  );
}
