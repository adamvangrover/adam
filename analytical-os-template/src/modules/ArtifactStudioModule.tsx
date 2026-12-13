import { useMemo, useState } from 'react';
import { useOsStore, selectActiveCartridge } from '../core/store';
import { barbellCarry, bsm, dscrWaterfall, l0Gate } from '../core/quant';
import { buildProvTrace } from '../core/provenance';
import { exportDelimited, exportMarkdown, exportStandaloneHtml, triggerPrint } from '../core/export';
import { EpistemicBadge } from '../shell/EpistemicBadge';

type TabId = 'memo' | 'tables' | 'provo' | 'python';

export function ArtifactStudioModule() {
  const cartridge = useOsStore(selectActiveCartridge);
  const simParams = useOsStore((s) => s.simParams);
  const [tab, setTab] = useState<TabId>('memo');

  const dscr = useMemo(
    () => dscrWaterfall(cartridge.parametricModels.dscrWaterfall, simParams.spreadShockBps),
    [cartridge, simParams.spreadShockBps],
  );
  const barbells = useMemo(
    () =>
      cartridge.parametricModels.barbellCarry.allocations.map((a) =>
        barbellCarry(cartridge.parametricModels.barbellCarry, a.label, a.frontWeight, a.longWeight, simParams.yieldShockBps),
      ),
    [cartridge, simParams.yieldShockBps],
  );
  const greeks = useMemo(() => bsm(cartridge.parametricModels.bsmOption), [cartridge]);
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
    [cartridge, simParams],
  );

  const provTrace = useMemo(
    () =>
      buildProvTrace({
        activity: 'artifact-studio-synthesis',
        entity: `${cartridge.id}-deliverable`,
        runtimeDate: cartridge.meta.runtimeDate,
        jsonLogicVersion: cartridge.meta.jsonLogicVersion ?? 'pdil_v30.next',
        epistemic: simParams.injectedLabel ? 'STRESS_SIM_TAIL' : 'LIVE_OBSERVED',
        used: {
          spreadShockBps: simParams.spreadShockBps,
          yieldShockBps: simParams.yieldShockBps,
          dscrTotal: Number(dscr.totalDscr.toFixed(4)),
          bsmDelta: Number(greeks.delta.toFixed(4)),
        },
        generated: {
          headline: cartridge.deliverables.executiveHeadline,
          dscrBreach: dscr.breach,
          barbells: barbells.map((b) => ({ label: b.label, carryBps: b.netCarryBps })),
        },
        l0Gate: { final: gate.final, tier: gate.tier },
      }),
    [cartridge, simParams, dscr, greeks, barbells, gate],
  );

  const tableHeaders = ['Metric', 'Value', 'Epistemic'];
  const tableRows: (string | number)[][] = [
    ...cartridge.kpis.map((k) => [k.label, k.value, k.epistemic]),
    ['Total DSCR', `${dscr.totalDscr.toFixed(2)}x`, simParams.spreadShockBps > 0 ? 'STRESS_SIM_TAIL' : 'LIVE_OBSERVED'],
    ['L0 Safety Gate Final', `${gate.final.toFixed(4)} (${gate.tier})`, 'LIVE_OBSERVED'],
  ];

  const markdownDoc = `# ${cartridge.deliverables.executiveHeadline}\n\n${cartridge.deliverables.bluf}\n\n## L0 Gate\n- Final: ${gate.final} (${gate.tier})\n- PROV-O SHA-256: \`${provTrace.sha256}\`\n`;

  return (
    <section className="adam-panel p-4 space-y-4" aria-label="Artifact Studio">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
        <div>
          <h2 className="text-base font-bold text-primary">05 // Artifact Studio — Deliverables, PROV-O Lineage & Verification</h2>
          <p className="text-xs text-muted">Deterministic export pipeline (CSV / TSV / Markdown / Standalone HTML / Print).</p>
        </div>
        <div className="flex flex-wrap gap-1.5 no-print">
          <button type="button" onClick={() => exportDelimited('adam-metrics.csv', tableHeaders, tableRows, ',')} className="px-2 py-1 text-xs font-mono rounded border border-border bg-elevated hover:border-accent">CSV</button>
          <button type="button" onClick={() => exportDelimited('adam-metrics.tsv', tableHeaders, tableRows, '\t')} className="px-2 py-1 text-xs font-mono rounded border border-border bg-elevated hover:border-accent">TSV</button>
          <button type="button" onClick={() => exportMarkdown('adam-brief.md', markdownDoc)} className="px-2 py-1 text-xs font-mono rounded border border-border bg-elevated hover:border-accent">MD</button>
          <button
            type="button"
            onClick={() =>
              exportStandaloneHtml(
                'adam-snapshot.html',
                cartridge.deliverables.executiveHeadline,
                `<h1>${cartridge.deliverables.executiveHeadline}</h1><p>${cartridge.deliverables.bluf}</p><pre>${JSON.stringify(provTrace, null, 2)}</pre>`,
              )
            }
            className="px-2 py-1 text-xs font-mono rounded border border-border bg-elevated hover:border-accent"
          >
            HTML
          </button>
          <button type="button" onClick={triggerPrint} className="px-2 py-1 text-xs font-mono rounded border border-accent text-accent bg-elevated">Print</button>
        </div>
      </div>

      {/* 4 Tabs */}
      <div className="flex flex-wrap gap-1.5 border-b border-border pb-2">
        {(
          [
            ['memo', '1. Executive Memo'],
            ['tables', '2. Quant Tables'],
            ['provo', '3. W3C PROV-O Lineage'],
            ['python', '4. Python Verification'],
          ] as [TabId, string][]
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setTab(id)}
            className={`px-3 py-1 text-xs font-mono rounded border ${
              tab === id ? 'border-accent text-accent bg-elevated font-bold' : 'border-border text-muted bg-inset'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {tab === 'memo' && (
        <div className="adam-inset p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-base font-bold text-primary">{cartridge.deliverables.executiveHeadline}</h3>
            <EpistemicBadge tag="LIVE_OBSERVED" />
          </div>
          <p className="text-sm text-primary leading-relaxed">{cartridge.deliverables.bluf}</p>
          <div className="text-xs font-mono text-muted break-words">
            L0 Gate: <strong className="text-accent2">{gate.final.toFixed(4)} ({gate.tier})</strong> · SHA-256: <span className="text-accent break-all">{String(provTrace.sha256)}</span>
          </div>
        </div>
      )}

      {tab === 'tables' && (
        <div className="adam-inset p-3 overflow-x-auto">
          <table className="w-full text-xs font-mono">
            <thead>
              <tr className="border-b border-border text-muted text-left">
                <th className="py-2 pr-3">Metric</th>
                <th className="py-2 pr-3">Value</th>
                <th className="py-2">Epistemic</th>
              </tr>
            </thead>
            <tbody>
              {tableRows.map(([m, v, e]) => (
                <tr key={String(m)} className="border-b border-border/40">
                  <td className="py-1.5 pr-3 text-primary">{m}</td>
                  <td className="py-1.5 pr-3 text-accent">{v}</td>
                  <td className="py-1.5"><EpistemicBadge tag={e as 'LIVE_OBSERVED' | 'STRESS_SIM_TAIL' | 'FEED_REQ' | 'API_HYDRATE'} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === 'provo' && (
        <pre className="adam-inset p-3 text-xs font-mono text-primary overflow-x-auto leading-relaxed">
          {JSON.stringify(provTrace, null, 2)}
        </pre>
      )}

      {tab === 'python' && (
        <pre className="adam-inset p-3 text-xs font-mono text-accent overflow-x-auto leading-relaxed">
          {cartridge.deliverables.pythonVerifySnippet}
        </pre>
      )}
    </section>
  );
}
