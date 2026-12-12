import { useOsStore, selectActiveCartridge } from '../core/store';

export function StatusBar() {
  const activeSkin = useOsStore((s) => s.activeSkin);
  const activeWorkspace = useOsStore((s) => s.activeWorkspace);
  const audioEnabled = useOsStore((s) => s.audioEnabled);
  const toggleAudio = useOsStore((s) => s.toggleAudio);
  const injectedLabel = useOsStore((s) => s.simParams.injectedLabel);
  const cartridge = useOsStore(selectActiveCartridge);

  return (
    <footer className="sticky bottom-0 z-20 border-t border-border bg-surface px-3 py-1.5 text-[11px] font-mono text-muted flex flex-wrap items-center justify-between gap-2 no-print">
      <div className="flex flex-wrap items-center gap-3">
        <span className="text-accent">{cartridge.meta.protocol}</span>
        <span>WS:{activeWorkspace}</span>
        <span>SKIN:{activeSkin}</span>
        <span>RULE:{cartridge.meta.jsonLogicVersion ?? 'pdil_v30.next'}</span>
        {injectedLabel && <span className="text-danger">INJECTED SHOCK: {injectedLabel}</span>}
      </div>
      <div className="flex items-center gap-3">
        <span>LIVE / SIM SEGREGATED</span>
        <button type="button" onClick={toggleAudio} className="hover:text-primary underline">
          AUDIO: {audioEnabled ? 'ON' : 'OFF'}
        </button>
      </div>
    </footer>
  );
}
