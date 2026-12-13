import { useOsStore, selectActiveCartridge } from '../core/store';
import { EpistemicBadge } from './EpistemicBadge';

export function KpiRibbon() {
  const cartridge = useOsStore(selectActiveCartridge);
  const fx = useOsStore((s) => s.fxPreferences);

  return (
    <section aria-label="Key Performance Indicators" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-2.5 px-3 pt-3">
      {cartridge.kpis.slice(0, 6).map((kpi) => {
        const borderTone =
          kpi.status === 'danger'
            ? 'border-danger/70'
            : kpi.status === 'warn'
              ? 'border-warn/60'
              : 'border-border';
        return (
          <article key={kpi.id} className={`adam-panel p-3 border ${borderTone}`}>
            <div className="flex items-center justify-between gap-1 mb-1">
              <span className="text-[11px] font-mono uppercase tracking-wide text-muted truncate">{kpi.label}</span>
              <EpistemicBadge tag={kpi.epistemic} />
            </div>
            <div className="text-lg font-mono font-bold text-primary leading-tight">{kpi.value}</div>
            <div className="mt-1 flex items-center justify-between text-[11px] font-mono text-muted">
              <span className="truncate">{kpi.delta}</span>
              {fx.currency !== 'USD' && kpi.epistemic === 'LIVE_OBSERVED' && (
                <span className="text-accent">{fx.currency}</span>
              )}
            </div>
          </article>
        );
      })}
    </section>
  );
}
