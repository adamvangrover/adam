import React, { useEffect, useState } from "react";
import { validateCartridge } from "../cartridges/schema";
import { creditWaterfall } from "../core/math";
import { useAnalyticalStore } from "../core/store";

export const NeuralIdeModule: React.FC = () => {
  const { cartridge, simParams, setCustomCartridge } = useAnalyticalStore();
  const [jsonInput, setJsonInput] = useState(() => JSON.stringify(cartridge, null, 2));
  const [status, setStatus] = useState<{ ok: boolean; msg: string } | null>(null);

  useEffect(() => {
    setJsonInput(JSON.stringify(cartridge, null, 2));
    setStatus(null);
  }, [cartridge]);

  const wf = creditWaterfall({
    ...cartridge.parametricModels.creditWaterfall,
    rateShockBps: simParams.rateShockBps,
    spreadShockBps: simParams.spreadShockBps,
    ebitdaHaircutPct: simParams.ebitdaHaircutPct,
  });

  const handleHydrate = () => {
    try {
      const parsed = JSON.parse(jsonInput);
      const check = validateCartridge(parsed);
      if (!check.ok) {
        setStatus({ ok: false, msg: check.errors.join("; ") });
        return;
      }
      setCustomCartridge(parsed);
      setStatus({ ok: true, msg: `Hydrated cartridge "${parsed.meta.id}" successfully.` });
    } catch (err) {
      setStatus({ ok: false, msg: `JSON parse error: ${(err as Error).message}` });
    }
  };

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <section className="adam-surface p-4">
        <h2 className="font-mono text-sm font-bold uppercase" style={{ color: "var(--adam-accent)" }}>
          System Topology &amp; PDIL Waterfall
        </h2>
        <div className="mt-3 space-y-2">
          {cartridge.topology.nodes.map((n) => (
            <div
              key={n.id}
              className="flex items-center justify-between rounded border px-3 py-2 font-mono text-xs"
              style={{ borderColor: "var(--adam-border)", background: "var(--adam-bg-subtle)" }}
            >
              <div>
                <span className="font-bold">[{n.layer}] {n.label}</span>
                <div style={{ color: "var(--adam-fg-muted)" }}>{n.role}</div>
              </div>
              <span className="adam-badge" data-epistemic={n.epistemicTag}>
                {n.epistemicTag}
              </span>
            </div>
          ))}
        </div>

        <div className="mt-4 rounded border p-3 font-mono text-xs" style={{ borderColor: "var(--adam-border)" }}>
          <div className="flex items-center justify-between">
            <strong>PDIL Credit Waterfall (Deterministic)</strong>
            <span className="adam-badge" data-epistemic="STRESS_SIM_TAIL">
              DSCR {wf.dscr === "INF" ? "∞" : `${wf.dscr}x`} ({wf.breach ? "BREACH" : "PASS"})
            </span>
          </div>
          <div className="mt-2 grid grid-cols-2 gap-2" style={{ color: "var(--adam-fg-muted)" }}>
            <div>CFADS: ${wf.cfads}M</div>
            <div>Debt Service: ${wf.totalDebtService}M</div>
            <div>Senior APR: {wf.seniorAprPct}%</div>
            <div>Leverage: {wf.leverage}x</div>
          </div>
        </div>
      </section>

      <section className="adam-surface flex flex-col p-4">
        <div className="flex items-center justify-between gap-2">
          <h2 className="font-mono text-sm font-bold uppercase" style={{ color: "var(--adam-accent)" }}>
            Cartridge JSON Inspector &amp; Hydrator
          </h2>
          <button type="button" className="adam-btn adam-btn-primary" onClick={handleHydrate}>
            Validate &amp; Hydrate
          </button>
        </div>
        {status && (
          <div
            className="mt-2 rounded border px-3 py-1.5 font-mono text-xs"
            style={{
              borderColor: status.ok ? "var(--adam-ok)" : "var(--adam-danger)",
              color: status.ok ? "var(--adam-ok)" : "var(--adam-danger)",
            }}
          >
            {status.msg}
          </div>
        )}
        <textarea
          aria-label="Cartridge JSON"
          value={jsonInput}
          onChange={(e) => setJsonInput(e.target.value)}
          className="mt-3 h-72 w-full rounded border p-2 font-mono text-xs"
          style={{
            background: "var(--adam-bg)",
            color: "var(--adam-fg)",
            borderColor: "var(--adam-border)",
          }}
        />
      </section>
    </div>
  );
};
