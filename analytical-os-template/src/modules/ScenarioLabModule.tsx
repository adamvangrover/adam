import React, { useEffect, useMemo, useRef } from "react";
import { Chart, registerables } from "chart.js";
import { monteCarloFan } from "../core/math";
import { useAnalyticalStore } from "../core/store";

Chart.register(...registerables);

export const ScenarioLabModule: React.FC = () => {
  const { cartridge, selectedScenarioId, selectScenario, simParams, updateSimParams, skin } =
    useAnalyticalStore();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const chartRef = useRef<Chart | null>(null);

  const activeScenario =
    cartridge.scenarios.find((s) => s.id === selectedScenarioId) ?? cartridge.scenarios[0];

  const fan = useMemo(() => {
    const baseVol = (cartridge.parametricModels.bsmGreeks.vol || 0.22) * simParams.volMultiplier;
    const drift = (simParams.driftPct - simParams.rateShockBps * 0.02) / 100;
    return monteCarloFan({
      start: activeScenario?.spx ?? 7248.4,
      drift,
      vol: Math.max(0.05, baseVol),
      steps: 12,
      paths: 400,
      seed: simParams.seed,
    });
  }, [activeScenario, cartridge, simParams]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (chartRef.current) {
      chartRef.current.destroy();
      chartRef.current = null;
    }

    const styles = getComputedStyle(document.documentElement);
    const accent = styles.getPropertyValue("--adam-accent").trim() || "#38bdf8";
    const ok = styles.getPropertyValue("--adam-ok").trim() || "#34d399";
    const danger = styles.getPropertyValue("--adam-danger").trim() || "#fb7185";
    const fgMuted = styles.getPropertyValue("--adam-fg-muted").trim() || "#94a3b8";

    chartRef.current = new Chart(canvas, {
      type: "line",
      data: {
        labels: fan.map((p) => p.label),
        datasets: [
          {
            label: "P95 Upside",
            data: fan.map((p) => p.p95),
            borderColor: ok,
            borderDash: [4, 4],
            fill: false,
            tension: 0.25,
          },
          {
            label: "P50 Median",
            data: fan.map((p) => p.p50),
            borderColor: accent,
            borderWidth: 2.5,
            fill: false,
            tension: 0.25,
          },
          {
            label: "P05 Left-Tail",
            data: fan.map((p) => p.p05),
            borderColor: danger,
            borderDash: [4, 4],
            fill: false,
            tension: 0.25,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
          legend: { labels: { color: fgMuted, font: { family: "monospace", size: 11 } } },
        },
        scales: {
          x: { ticks: { color: fgMuted }, grid: { color: "rgba(148,163,184,0.12)" } },
          y: { ticks: { color: fgMuted }, grid: { color: "rgba(148,163,184,0.12)" } },
        },
      },
    });

    return () => {
      chartRef.current?.destroy();
      chartRef.current = null;
    };
  }, [fan, skin]);

  const terminal = fan[fan.length - 1];

  return (
    <div className="space-y-4">
      <section className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
        {cartridge.scenarios.map((scn) => {
          const active = scn.id === activeScenario?.id;
          return (
            <button
              key={scn.id}
              type="button"
              onClick={() => selectScenario(scn.id)}
              className="adam-surface p-3 text-left transition"
              style={active ? { borderColor: "var(--adam-accent)", borderWidth: "2px" } : undefined}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs font-bold">{scn.name}</span>
                <span className="adam-badge" data-epistemic={scn.epistemicTag}>
                  {Math.round(scn.probability * 100)}%
                </span>
              </div>
              <p className="mt-1 text-xs" style={{ color: "var(--adam-fg-muted)" }}>
                {scn.narrative}
              </p>
              <div className="mt-2 flex flex-wrap gap-2 font-mono text-[11px]">
                <span>SOFR {scn.sofr}%</span>
                <span>10Y {scn.ust10y}%</span>
                <span>HY {scn.hyOas}bp</span>
                <span>DSCR {scn.dscrImpact}x</span>
              </div>
            </button>
          );
        })}
      </section>

      <section className="adam-surface p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-mono text-sm font-bold uppercase" style={{ color: "var(--adam-accent)" }}>
              Monte Carlo P95 / P50 / P05 Fan ({activeScenario?.name})
            </h2>
            <p className="font-mono text-xs" style={{ color: "var(--adam-fg-muted)" }}>
              M12 Terminal: P95={terminal.p95} | P50={terminal.p50} | P05={terminal.p05} (Seed {simParams.seed})
            </p>
          </div>
          <span className="adam-badge" data-epistemic="STRESS_SIM_TAIL">
            STRESS_SIM_TAIL
          </span>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 font-mono text-xs md:grid-cols-3">
          <label className="flex flex-col gap-1">
            <span>Rate Shock: {simParams.rateShockBps} bps</span>
            <input
              type="range"
              min={-150}
              max={300}
              step={25}
              value={simParams.rateShockBps}
              onChange={(e) => updateSimParams({ rateShockBps: Number(e.target.value) })}
            />
          </label>
          <label className="flex flex-col gap-1">
            <span>Vol Multiplier: {simParams.volMultiplier.toFixed(2)}x</span>
            <input
              type="range"
              min={0.6}
              max={3.0}
              step={0.1}
              value={simParams.volMultiplier}
              onChange={(e) => updateSimParams({ volMultiplier: Number(e.target.value) })}
            />
          </label>
          <label className="flex flex-col gap-1">
            <span>EBITDA Haircut: -{simParams.ebitdaHaircutPct}%</span>
            <input
              type="range"
              min={0}
              max={40}
              step={2}
              value={simParams.ebitdaHaircutPct}
              onChange={(e) => updateSimParams({ ebitdaHaircutPct: Number(e.target.value) })}
            />
          </label>
        </div>

        <div className="mt-4 h-72 w-full">
          <canvas ref={canvasRef} data-testid="monte-carlo-canvas" />
        </div>
      </section>
    </div>
  );
};
