import React, { useEffect, useState } from "react";
import { VALID_SKINS, type SkinId } from "../cartridges/schema";
import { useAnalyticalStore, type WorkspaceId } from "../core/store";

interface CommandItem {
  id: string;
  label: string;
  category: string;
  run: () => void;
}

export const CommandPalette: React.FC = () => {
  const {
    commandPaletteOpen,
    setCommandPaletteOpen,
    setWorkspace,
    setSkin,
    cartridge,
    selectScenario,
  } = useAnalyticalStore();
  const [query, setQuery] = useState("");

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandPaletteOpen(!commandPaletteOpen);
      } else if (e.key === "Escape" && commandPaletteOpen) {
        setCommandPaletteOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [commandPaletteOpen, setCommandPaletteOpen]);

  if (!commandPaletteOpen) return null;

  const commands: CommandItem[] = [
    ...(["ide", "scenario", "arsenal", "timemachine", "artifacts"] as WorkspaceId[]).map((ws) => ({
      id: `ws-${ws}`,
      label: `Open Workspace: ${ws.toUpperCase()}`,
      category: "WORKSPACE",
      run: () => setWorkspace(ws),
    })),
    ...VALID_SKINS.map((s) => ({
      id: `skin-${s.id}`,
      label: `Switch Skin: ${s.label}`,
      category: "SKIN",
      run: () => setSkin(s.id as SkinId),
    })),
    ...cartridge.scenarios.map((scn) => ({
      id: `scn-${scn.id}`,
      label: `Activate Scenario: ${scn.name} (${scn.shockBps >= 0 ? "+" : ""}${scn.shockBps} bps)`,
      category: "SCENARIO",
      run: () => {
        selectScenario(scn.id);
        setWorkspace("scenario");
      },
    })),
  ];

  const q = query.trim().toLowerCase();
  const filtered = q ? commands.filter((c) => c.label.toLowerCase().includes(q) || c.category.toLowerCase().includes(q)) : commands;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Command Palette"
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 p-4 pt-20"
      onClick={() => setCommandPaletteOpen(false)}
    >
      <div
        className="adam-surface w-full max-w-lg p-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-2 pb-2">
          <input
            autoFocus
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Type workspace, skin, or scenario..."
            className="w-full rounded border px-3 py-2 font-mono text-sm"
            style={{
              background: "var(--adam-bg)",
              color: "var(--adam-fg)",
              borderColor: "var(--adam-border-strong)",
            }}
          />
          <button type="button" className="adam-btn" onClick={() => setCommandPaletteOpen(false)}>
            ESC
          </button>
        </div>
        <ul className="max-h-72 space-y-1 overflow-y-auto pt-2 font-mono text-xs">
          {filtered.map((cmd) => (
            <li key={cmd.id}>
              <button
                type="button"
                className="flex w-full items-center justify-between rounded px-2.5 py-2 text-left hover:opacity-90"
                style={{ background: "var(--adam-bg-subtle)", color: "var(--adam-fg)" }}
                onClick={() => {
                  cmd.run();
                  setCommandPaletteOpen(false);
                  setQuery("");
                }}
              >
                <span>{cmd.label}</span>
                <span style={{ color: "var(--adam-accent)" }}>{cmd.category}</span>
              </button>
            </li>
          ))}
          {filtered.length === 0 && (
            <li className="px-2 py-4 text-center" style={{ color: "var(--adam-fg-muted)" }}>
              No matching commands
            </li>
          )}
        </ul>
      </div>
    </div>
  );
};
