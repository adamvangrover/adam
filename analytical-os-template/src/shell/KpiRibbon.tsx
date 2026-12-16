import React from "react";
import { useAnalyticalStore } from "../core/store";

const STATUS_COLOR: Record<string, string> = {
  ok: "var(--adam-ok)",
  warn: "var(--adam-warn)",
  danger: "var(--adam-danger)",
  info: "var(--adam-info)",
};

export const KpiRibbon: React.FC = () => {
  const kpis = useAnalyticalStore((s) => s.cartridge.kpis);

  return (
    <section
      aria-label="Key Performance Indicators"
      className="grid grid-cols-2 gap-3 px-4 py-3 md:grid-cols-3 lg:grid-cols-6"
    >
      {kpis.map((k) => (
        <div key={k.id} className="adam-surface flex flex-col justify-between p-3" title={k.tooltip ?? k.source}>
          <div className="flex items-center justify-between gap-1">
            <span className="font-mono text-[11px] uppercase tracking-wide" style={{ color: "var(--adam-fg-muted)" }}>
              {k.label}
            </span>
            <span className="adam-badge" data-epistemic={k.epistemicTag}>
              {k.epistemicTag === "LIVE_OBSERVED" ? "LIVE" : k.epistemicTag === "STRESS_SIM_TAIL" ? "SIM" : k.epistemicTag}
            </span>
          </div>
          <div className="mt-1 font-mono text-xl font-bold" style={{ color: STATUS_COLOR[k.status] ?? "var(--adam-fg)" }}>
            {k.formatted}
          </div>
          <div className="mt-1 flex items-center justify-between font-mono text-[11px]" style={{ color: "var(--adam-fg-muted)" }}>
            <span>{k.delta}</span>
            <span className="truncate max-w-[110px]">{k.source}</span>
          </div>
        </div>
      ))}
    </section>
  );
};
