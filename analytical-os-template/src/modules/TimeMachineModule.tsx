import { useOsStore, selectActiveCartridge } from '../core/store';
import { playCue } from '../core/audio';
import { EpistemicBadge } from '../shell/EpistemicBadge';

export function TimeMachineModule() {
  const cartridge = useOsStore(selectActiveCartridge);
  const injectShock = useOsStore((s) => s.injectShock);
  const audioEnabled = useOsStore((s) => s.audioEnabled);

  return (
    <section className="adam-panel p-4 space-y-4" aria-label="Time Machine">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
        <div>
          <h2 className="text-base font-bold text-primary">04 // Time Machine — Historical & Synthetic Shock Injector</h2>
          <p className="text-xs text-muted">Click "Inject Shock" on any regime to push its parameters directly into the Scenario Lab store.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        {cartridge.timeMachine.events.map((ev) => (
          <article key={ev.id} className="adam-inset p-3 flex flex-col justify-between space-y-2">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs text-accent font-bold">{ev.date}</span>
                <EpistemicBadge tag={ev.epistemic} />
              </div>
              <h3 className="text-sm font-bold text-primary">{ev.title}</h3>
              <p className="text-xs text-muted leading-relaxed">{ev.summary}</p>
              <div className="grid grid-cols-3 gap-1 pt-1 font-mono text-[11px] text-primary">
                <span>10Y: {ev.shocks.ust10yPct}%</span>
                <span>VIX: {ev.shocks.vix}</span>
                <span>Brent: ${ev.shocks.brentUsd}</span>
              </div>
            </div>
            <button
              type="button"
              onClick={() => {
                playCue('alert', audioEnabled);
                injectShock(`${ev.date} ${ev.title}`, ev.shocks);
              }}
              className="w-full py-1.5 text-xs font-mono font-bold rounded border border-accent text-accent bg-elevated hover:bg-surface"
            >
              Inject Shock → ScenarioLab
            </button>
          </article>
        ))}
      </div>
    </section>
  );
}
