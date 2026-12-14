import { useOsStore, selectActiveCartridge, SKINS, WORKSPACES, type SkinId, type FxCurrency } from '../core/store';
import { playCue } from '../core/audio';
import { EpistemicBadge } from './EpistemicBadge';

export function TopChrome() {
  const activeSkin = useOsStore((s) => s.activeSkin);
  const activeCartridgeId = useOsStore((s) => s.activeCartridgeId);
  const cartridges = useOsStore((s) => s.cartridges);
  const activeWorkspace = useOsStore((s) => s.activeWorkspace);
  const fx = useOsStore((s) => s.fxPreferences);
  const audioEnabled = useOsStore((s) => s.audioEnabled);
  const setSkin = useOsStore((s) => s.setSkin);
  const setCartridge = useOsStore((s) => s.setCartridge);
  const setWorkspace = useOsStore((s) => s.setWorkspace);
  const setFxCurrency = useOsStore((s) => s.setFxCurrency);
  const setPaletteOpen = useOsStore((s) => s.setPaletteOpen);
  const cartridge = useOsStore(selectActiveCartridge);

  const tickerItems = [...cartridge.ticker, ...cartridge.ticker];

  return (
    <header className="sticky top-0 z-30 border-b border-border bg-surface/95 backdrop-blur no-print">
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
        <div className="flex items-center gap-3 min-w-0">
          <a
            href="../"
            className="text-xs font-mono px-2 py-1 rounded border border-border bg-elevated text-muted hover:text-primary"
            title="Back to ADAM Gateway Launchpad"
          >
            ← HUB
          </a>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="font-mono text-sm font-bold tracking-wider text-accent truncate">
                {cartridge.meta.title}
              </span>
              <span className="hidden sm:inline font-mono text-[11px] text-muted">
                {cartridge.meta.runtimeDate}
              </span>
            </div>
          </div>
        </div>

        <nav className="flex flex-wrap items-center gap-1" aria-label="Workspaces">
          {WORKSPACES.map((ws) => (
            <button
              key={ws.id}
              type="button"
              onClick={() => {
                playCue('click', audioEnabled);
                setWorkspace(ws.id);
              }}
              className={`px-2 py-1 text-xs font-mono rounded border transition ${
                activeWorkspace === ws.id
                  ? 'border-accent bg-elevated text-accent font-bold'
                  : 'border-border bg-inset text-muted hover:text-primary'
              }`}
            >
              <span className="hidden xl:inline">{ws.label}</span>
              <span className="xl:hidden">{ws.id} {ws.short}</span>
            </button>
          ))}
        </nav>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select cartridge"
            value={activeCartridgeId}
            onChange={(e) => {
              playCue('confirm', audioEnabled);
              setCartridge(e.target.value);
            }}
            className="adam-skin-select"
          >
            {Object.values(cartridges).map((c) => (
              <option key={c.id} value={c.id}>
                {c.id}
              </option>
            ))}
          </select>

          <select
            aria-label="Select FX display currency"
            value={fx.currency}
            onChange={(e) => setFxCurrency(e.target.value as FxCurrency)}
            className="adam-skin-select"
          >
            <option value="USD">USD</option>
            <option value="EUR">EUR</option>
            <option value="GBP">GBP</option>
            <option value="JPY">JPY</option>
          </select>

          <select
            aria-label="Select visual skin"
            data-skin-select="react"
            value={activeSkin}
            onChange={(e) => {
              playCue('click', audioEnabled);
              setSkin(e.target.value as SkinId);
            }}
            className="adam-skin-select"
          >
            {SKINS.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => setPaletteOpen(true)}
            className="px-2.5 py-1 text-xs font-mono rounded border border-border bg-elevated text-primary hover:border-accent"
            aria-label="Open command palette"
          >
            ⌘K
          </button>
        </div>
      </div>

      {/* Pause-on-hover epistemic ticker */}
      <div className="border-t border-border bg-inset px-3 py-1 adam-ticker-viewport" aria-label="Market ticker">
        <div className="adam-ticker-track">
          {tickerItems.map((item, idx) => (
            <span key={`${item.symbol}-${idx}`} className="inline-flex items-center gap-1.5 font-mono text-xs">
              <EpistemicBadge tag={item.epistemic} />
              <strong className="text-primary">{item.symbol}</strong>
              <span className="text-accent">{item.value}</span>
              <span className="text-muted">({item.delta})</span>
            </span>
          ))}
        </div>
      </div>
    </header>
  );
}
