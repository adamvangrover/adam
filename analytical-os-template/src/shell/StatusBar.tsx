import React from "react";
import { simpleDigest } from "../core/math";
import { useAnalyticalStore } from "../core/store";

export const StatusBar: React.FC = () => {
  const { cartridge, skin, workspace } = useAnalyticalStore();
  const digest = simpleDigest({ id: cartridge.meta.id, tape: cartridge.meta.tapeDate, skin });

  return (
    <footer
      className="adam-elevated fixed bottom-0 left-0 right-0 z-20 flex flex-wrap items-center justify-between gap-2 border-t px-4 py-1.5 font-mono text-[11px]"
      style={{ color: "var(--adam-fg-muted)" }}
    >
      <div className="flex items-center gap-3">
        <span>CARTRIDGE: {cartridge.meta.id}</span>
        <span>TAPE: {cartridge.meta.tapeDate}</span>
        <span>PDIL: {cartridge.meta.jsonLogicVersion}</span>
      </div>
      <div className="flex items-center gap-3">
        <span>WS: {workspace.toUpperCase()}</span>
        <span>SKIN: {skin}</span>
        <span>PROV: #{digest}</span>
      </div>
    </footer>
  );
};
