import { useMemo, useState } from 'react';
import { useOsStore, selectActiveCartridge } from '../core/store';
import { barbellCarry, bsm, dscrWaterfall } from '../core/quant';
import { EpistemicBadge } from '../shell/EpistemicBadge';

export function NeuralIdeModule() {
  const cartridge = useOsStore(selectActiveCartridge);
  const simParams = useOsStore((s) => s.simParams);
  const fx = useOsStore((s) => s.fxPreferences);
  const [selectedFile, setSelectedFile] = useState(0);

  const files = cartridge.topology.virtualFiles;
  const activeFile = files[selectedFile] ?? files[0];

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

  return (
    <section className="adam-panel p-4 space-y-4" aria-label="Neural IDE and Deterministic Quant Kernel">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
        <div>
          <h2 className="text-base font-bold text-primary">01 // Neural IDE & Deterministic Quant Kernel</h2>
          <p className="text-xs text-muted">Topology mesh, virtual adam:// files, DSCR/APR waterfall, 65/35 & 75/25 barbell carry, BSM Greeks</p>
        </div>
        <EpistemicBadge tag="LIVE_OBSERVED" />
      </div>

      {/* Topology + Virtual File Explorer */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div className="adam-inset p-3 space-y-2">
          <div className="text-xs font-mono uppercase text-muted">System Topology ({cartridge.topology.nodes.length} nodes)</div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {cartridge.topology.nodes.map((n) => (
              <div key={n.id} className="adam-elevated p-2 text-xs font-mono">
                <div className="flex items-center justify-between gap-1">
                  <strong className="text-primary truncate">{n.label}</strong>
                  <EpistemicBadge tag={n.epistemic} />
                </div>
                <div className="mt-1 text-[11px] text-muted flex justify-between">
                  <span>{n.layer}</span>
                  <span className="text-accent">{n.status} ({n.latencyMs}ms)</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="adam-inset p-3 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-1 mb-2">
            <div className="flex flex-wrap gap-1">
              {files.map((f, idx) => (
                <button
                  key={f.path}
                  type="button"
                  onClick={() => setSelectedFile(idx)}
                  className={`px-2 py-0.5 text-[11px] font-mono rounded border ${
                    idx === selectedFile ? 'border-accent text-accent bg-elevated' : 'border-border text-muted'
                  }`}
                >
                  {f.path.split('/').pop()}
                </button>
              ))}
            </div>
            {activeFile && <EpistemicBadge tag={activeFile.epistemic} />}
          </div>
          <pre className="text-xs font-mono text-primary overflow-x-auto whitespace-pre-wrap leading-relaxed flex-1">
            {activeFile?.content ?? 'No virtual files'}
          </pre>
        </div>
      </div>

      {/* Deterministic Math Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        {/* DSCR / APR Waterfall */}
        <div className="adam-inset p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono font-bold text-primary">DSCR / APR Waterfall</span>
            <EpistemicBadge tag={simParams.spreadShockBps > 0 ? 'STRESS_SIM_TAIL' : cartridge.parametricModels.dscrWaterfall.epistemic} />
          </div>
          <div className="text-xs font-mono flex justify-between">
            <span className="text-muted">Total DSCR ({simParams.spreadShockBps >= 0 ? `+${simParams.spreadShockBps}` : simParams.spreadShockBps}bps):</span>
            <strong className={dscr.breach ? 'text-danger' : 'text-accent2'}>
              {dscr.totalDscr.toFixed(2)}x {dscr.breach ? 'BREACH' : 'PASS'}
            </strong>
          </div>
          <table className="w-full text-[11px] font-mono">
            <tbody>
              {dscr.steps.map((st) => (
                <tr key={st.label} className="border-t border-border/50">
                  <td className="py-1 text-muted">{st.label}</td>
                  <td className="py-1 text-right text-primary">
                    {fx.currency} {(st.amountMm * fx.rate).toFixed(1)}M
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* 65/35 & 75/25 Barbell Carry */}
        <div className="adam-inset p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono font-bold text-primary">Barbell Carry (65/35 vs 75/25)</span>
            <EpistemicBadge tag={simParams.yieldShockBps !== 0 ? 'STRESS_SIM_TAIL' : cartridge.parametricModels.barbellCarry.epistemic} />
          </div>
          <div className="space-y-2">
            {barbells.map((b) => (
              <div key={b.label} className="adam-elevated p-2 text-[11px] font-mono">
                <div className="font-bold text-accent">{b.label}</div>
                <div className="grid grid-cols-2 gap-1 mt-1 text-muted">
                  <span>Net Carry: <strong className="text-primary">{b.netCarryBps} bps</strong></span>
                  <span>Annual: <strong className="text-primary">{fx.currency} {(b.annualCarryMm * fx.rate).toFixed(2)}M</strong></span>
                  <span>Duration: <strong className="text-primary">{b.blendedDurationYrs}y</strong></span>
                  <span>DV01: <strong className="text-primary">${b.dv01K}K/bp</strong></span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Black-Scholes-Merton Greeks */}
        <div className="adam-inset p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono font-bold text-primary">BSM Greeks (Δ / Γ / ν / Θ)</span>
            <EpistemicBadge tag={cartridge.parametricModels.bsmOption.epistemic} />
          </div>
          <div className="text-[11px] font-mono text-muted">
            {cartridge.parametricModels.bsmOption.optionType.toUpperCase()} K={cartridge.parametricModels.bsmOption.strike} · S={cartridge.parametricModels.bsmOption.spot} · σ={cartridge.parametricModels.bsmOption.volatilityPct}%
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs font-mono">
            <div className="adam-elevated p-2"><div className="text-muted text-[10px]">Theo Price</div><strong className="text-accent">{greeks.price.toFixed(2)}</strong></div>
            <div className="adam-elevated p-2"><div className="text-muted text-[10px]">Delta (Δ)</div><strong className="text-primary">{greeks.delta.toFixed(4)}</strong></div>
            <div className="adam-elevated p-2"><div className="text-muted text-[10px]">Gamma (Γ)</div><strong className="text-primary">{greeks.gamma.toFixed(6)}</strong></div>
            <div className="adam-elevated p-2"><div className="text-muted text-[10px]">Vega (ν / 1%)</div><strong className="text-primary">{greeks.vega.toFixed(3)}</strong></div>
            <div className="adam-elevated p-2 col-span-2"><div className="text-muted text-[10px]">Theta (Θ / day)</div><strong className="text-warn">{greeks.theta.toFixed(4)}</strong></div>
          </div>
        </div>
      </div>
    </section>
  );
}
