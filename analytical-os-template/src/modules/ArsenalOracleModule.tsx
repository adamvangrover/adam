import { useState } from 'react';
import { useOsStore, selectActiveCartridge } from '../core/store';
import { validateCartridge, type CartridgeConfig } from '../cartridges/schema';
import { EpistemicBadge } from '../shell/EpistemicBadge';

export function ArsenalOracleModule() {
  const cartridge = useOsStore(selectActiveCartridge);
  const registerCartridge = useOsStore((s) => s.registerCartridge);
  const [jsonInput, setJsonInput] = useState(() => JSON.stringify(cartridge, null, 2));
  const [validationMsg, setValidationMsg] = useState<{ ok: boolean; lines: string[] } | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  function handleValidate(hydrate: boolean) {
    try {
      const parsed = JSON.parse(jsonInput);
      const res = validateCartridge(parsed);
      if (res.ok) {
        if (hydrate) registerCartridge(parsed as CartridgeConfig);
        setValidationMsg({ ok: true, lines: [hydrate ? `Validated & hydrated cartridge "${parsed.id}".` : 'Schema valid (CartridgeConfig.v1).'] });
      } else {
        setValidationMsg({ ok: false, lines: res.errors });
      }
    } catch (err) {
      setValidationMsg({ ok: false, lines: [`JSON parse error: ${(err as Error).message}`] });
    }
  }

  return (
    <section className="adam-panel p-4 space-y-4" aria-label="Arsenal Oracle">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
        <div>
          <h2 className="text-base font-bold text-primary">03 // Arsenal Oracle — AOPL Prompts & Live Schema Validator</h2>
          <p className="text-xs text-muted">Inspect institutional prompts and validate or hot-hydrate CartridgeConfig JSON payloads.</p>
        </div>
        <EpistemicBadge tag="LIVE_OBSERVED" />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div className="space-y-2">
          <div className="text-xs font-mono uppercase text-muted">AOPL Prompt Arsenal ({cartridge.arsenal.prompts.length})</div>
          {cartridge.arsenal.prompts.map((p) => (
            <article key={p.id} className="adam-inset p-3 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <strong className="text-xs font-mono text-accent">{p.id} · {p.title}</strong>
                <EpistemicBadge tag={p.epistemic} />
              </div>
              <p className="text-xs text-primary leading-relaxed">{p.template}</p>
              <button
                type="button"
                onClick={() => {
                  navigator.clipboard?.writeText(p.template).catch(() => {});
                  setCopiedId(p.id);
                  window.setTimeout(() => setCopiedId(null), 1500);
                }}
                className="text-[11px] font-mono text-muted hover:text-accent underline"
              >
                {copiedId === p.id ? 'Copied to clipboard' : 'Copy prompt'}
              </button>
            </article>
          ))}
        </div>

        <div className="adam-inset p-3 flex flex-col space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono uppercase text-muted">CartridgeConfig.v1 Live Validator & Hydrator</span>
            <div className="flex gap-1.5">
              <button type="button" onClick={() => handleValidate(false)} className="px-2 py-1 text-xs font-mono rounded border border-border bg-elevated hover:border-accent">
                Validate
              </button>
              <button type="button" onClick={() => handleValidate(true)} className="px-2 py-1 text-xs font-mono rounded border border-accent text-accent bg-elevated">
                Validate & Hydrate
              </button>
            </div>
          </div>
          <textarea
            aria-label="Cartridge JSON input"
            value={jsonInput}
            onChange={(e) => setJsonInput(e.target.value)}
            rows={12}
            className="w-full bg-app border border-border rounded p-2 font-mono text-xs text-primary outline-none focus:border-accent"
          />
          {validationMsg && (
            <div className={`p-2 rounded border text-xs font-mono ${validationMsg.ok ? 'border-accent2 text-accent2' : 'border-danger text-danger'}`}>
              {validationMsg.lines.map((l) => <div key={l}>{l}</div>)}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
