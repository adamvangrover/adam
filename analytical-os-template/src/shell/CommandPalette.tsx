import { useEffect, useMemo, useState } from 'react';
import { useOsStore, selectActiveCartridge, SKINS, WORKSPACES } from '../core/store';
import { playCue } from '../core/audio';
import { triggerPrint } from '../core/export';

interface CommandItem {
  id: string;
  group: string;
  label: string;
  keywords: string;
  run: () => void;
}

export function CommandPalette() {
  const open = useOsStore((s) => s.paletteOpen);
  const setOpen = useOsStore((s) => s.setPaletteOpen);
  const setSkin = useOsStore((s) => s.setSkin);
  const setWorkspace = useOsStore((s) => s.setWorkspace);
  const setCartridge = useOsStore((s) => s.setCartridge);
  const setScenario = useOsStore((s) => s.setScenario);
  const cartridges = useOsStore((s) => s.cartridges);
  const cartridge = useOsStore(selectActiveCartridge);
  const audioEnabled = useOsStore((s) => s.audioEnabled);
  const [query, setQuery] = useState('');

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setOpen(!open);
      } else if (e.key === 'Escape' && open) {
        setOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, setOpen]);

  const commands = useMemo<CommandItem[]>(() => {
    const list: CommandItem[] = [];
    for (const ws of WORKSPACES) {
      list.push({
        id: `ws-${ws.id}`,
        group: 'Workspace',
        label: `Switch to ${ws.label}`,
        keywords: `${ws.id} ${ws.label} workspace`,
        run: () => setWorkspace(ws.id),
      });
    }
    for (const sk of SKINS) {
      list.push({
        id: `skin-${sk.id}`,
        group: 'Skin',
        label: `Apply skin: ${sk.label}`,
        keywords: `${sk.id} ${sk.label} theme skin`,
        run: () => setSkin(sk.id),
      });
    }
    for (const c of Object.values(cartridges)) {
      list.push({
        id: `cart-${c.id}`,
        group: 'Cartridge',
        label: `Load cartridge: ${c.id} (${c.meta.title})`,
        keywords: `${c.id} ${c.meta.title} cartridge`,
        run: () => setCartridge(c.id),
      });
    }
    for (const sc of cartridge.scenarios) {
      list.push({
        id: `scen-${sc.id}`,
        group: 'Scenario',
        label: `Activate scenario: ${sc.name}`,
        keywords: `${sc.id} ${sc.name} ${sc.epistemic} scenario`,
        run: () => {
          setScenario(sc.id);
          setWorkspace('02');
        },
      });
    }
    list.push({
      id: 'act-print',
      group: 'Export',
      label: 'Print current view',
      keywords: 'print pdf export',
      run: () => triggerPrint(),
    });
    return list;
  }, [cartridges, cartridge, setCartridge, setScenario, setSkin, setWorkspace]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter(
      (c) => c.label.toLowerCase().includes(q) || c.keywords.toLowerCase().includes(q) || c.group.toLowerCase().includes(q),
    );
  }, [commands, query]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/65 pt-20 px-4 no-print"
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
      onClick={() => setOpen(false)}
    >
      <div className="adam-panel w-full max-w-xl overflow-hidden" onClick={(e) => e.stopPropagation()}>
        <div className="border-b border-border p-3 flex items-center gap-2">
          <span className="font-mono text-xs text-accent">⌘K</span>
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search workspaces, 5 skins, cartridges, scenarios..."
            className="w-full bg-transparent text-sm text-primary outline-none font-mono"
          />
          <button type="button" onClick={() => setOpen(false)} className="text-xs font-mono text-muted hover:text-primary">
            ESC
          </button>
        </div>
        <ul className="max-h-80 overflow-y-auto divide-y divide-border/50">
          {filtered.map((item) => (
            <li key={item.id}>
              <button
                type="button"
                onClick={() => {
                  playCue('confirm', audioEnabled);
                  item.run();
                  setOpen(false);
                  setQuery('');
                }}
                className="w-full px-4 py-2.5 text-left flex items-center justify-between hover:bg-elevated text-sm"
              >
                <span className="text-primary">{item.label}</span>
                <span className="font-mono text-[11px] text-muted">{item.group}</span>
              </button>
            </li>
          ))}
          {filtered.length === 0 && (
            <li className="px-4 py-6 text-center text-xs font-mono text-muted">No matching commands</li>
          )}
        </ul>
      </div>
    </div>
  );
}
