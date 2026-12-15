import React, { useState } from "react";
import { buildMarkdownDossier, buildProvTrace, downloadTextFile } from "../core/export";
import { creditWaterfall } from "../core/math";
import { useAnalyticalStore } from "../core/store";

type StudioTab = "memo" | "dossier" | "prov" | "export";

export const ArtifactStudioModule: React.FC = () => {
  const { cartridge, simParams } = useAnalyticalStore();
  const [tab, setTab] = useState<StudioTab>("memo");

  const wf = creditWaterfall({
    ...cartridge.parametricModels.creditWaterfall,
    rateShockBps: simParams.rateShockBps,
    spreadShockBps: simParams.spreadShockBps,
    ebitdaHaircutPct: simParams.ebitdaHaircutPct,
  });
  const prov = buildProvTrace(cartridge, "artifact-studio-export", { simParams, wf });
  const md = buildMarkdownDossier(cartridge);
  const dossier = cartridge.dossiers[0];

  const tabs: { id: StudioTab; label: string }[] = [
    { id: "memo", label: "01 Credit Memo" },
    { id: "dossier", label: "02 Macro Dossier" },
    { id: "prov", label: "03 PROV-O Trace" },
    { id: "export", label: "04 JSON Export" },
  ];

  return (
    <section className="adam-surface p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b pb-3" style={{ borderColor: "var(--adam-border)" }}>
        <div className="flex flex-wrap gap-1.5">
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              className={`adam-btn ${tab === t.id ? "adam-btn-primary" : ""}`}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="adam-btn"
          onClick={() => downloadTextFile(`${cartridge.meta.id}-prov.json`, JSON.stringify(prov, null, 2))}
        >
          Download PROV-O
        </button>
      </div>

      {tab === "memo" && (
        <div className="mt-4 space-y-2 font-mono text-xs">
          <h3 className="text-sm font-bold" style={{ color: "var(--adam-accent)" }}>
            Deterministic Credit Waterfall Memo
          </h3>
          <div>Stressed EBITDA: ${wf.stressedEbitda}M | CFADS: ${wf.cfads}M | DSCR: {wf.dscr === "INF" ? "∞" : `${wf.dscr}x`}</div>
          <table className="mt-2 w-full border-collapse text-left">
            <thead>
              <tr style={{ borderBottom: "1px solid var(--adam-border)" }}>
                <th className="py-1">Tier</th>
                <th className="py-1">Due ($M)</th>
                <th className="py-1">Paid ($M)</th>
                <th className="py-1">Shortfall ($M)</th>
              </tr>
            </thead>
            <tbody>
              {wf.waterfall.map((s) => (
                <tr key={s.tier} style={{ borderBottom: "1px solid var(--adam-border)" }}>
                  <td className="py-1">{s.tier}</td>
                  <td className="py-1">{s.due}</td>
                  <td className="py-1">{s.paid}</td>
                  <td className="py-1" style={{ color: s.shortfall > 0 ? "var(--adam-danger)" : "var(--adam-ok)" }}>
                    {s.shortfall}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === "dossier" && dossier && (
        <div className="mt-4 space-y-3 text-sm">
          <h3 className="font-serif text-lg font-bold">{dossier.title}</h3>
          <div className="font-mono text-xs" style={{ color: "var(--adam-accent)" }}>
            {dossier.macroRegime}
          </div>
          <p>{dossier.bluf}</p>
          <pre className="overflow-x-auto rounded border p-3 font-mono text-xs" style={{ borderColor: "var(--adam-border)", background: "var(--adam-bg)" }}>
            {md}
          </pre>
        </div>
      )}

      {tab === "prov" && (
        <pre className="mt-4 max-h-80 overflow-auto rounded border p-3 font-mono text-xs" style={{ borderColor: "var(--adam-border)", background: "var(--adam-bg)" }}>
          {JSON.stringify(prov, null, 2)}
        </pre>
      )}

      {tab === "export" && (
        <div className="mt-4 space-y-3 font-mono text-xs">
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              className="adam-btn adam-btn-primary"
              onClick={() => downloadTextFile(`${cartridge.meta.id}.json`, JSON.stringify(cartridge, null, 2))}
            >
              Export Cartridge JSON
            </button>
            <button
              type="button"
              className="adam-btn"
              onClick={() => downloadTextFile(`${cartridge.meta.id}-dossier.md`, md, "text/markdown")}
            >
              Export Dossier Markdown
            </button>
          </div>
          <pre className="max-h-64 overflow-auto rounded border p-3" style={{ borderColor: "var(--adam-border)", background: "var(--adam-bg)" }}>
            {JSON.stringify(cartridge.meta, null, 2)}
          </pre>
        </div>
      )}
    </section>
  );
};
