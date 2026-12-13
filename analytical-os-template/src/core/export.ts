import type { CartridgeConfig } from "../cartridges/schema";
import { simpleDigest } from "./math";

export function downloadTextFile(filename: string, content: string, mime = "application/json"): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function buildProvTrace(cartridge: CartridgeConfig, activity: string, outputs: unknown) {
  const digest = simpleDigest({ id: cartridge.meta.id, activity, outputs });
  return {
    "@context": {
      prov: "http://www.w3.org/ns/prov#",
      adam: "https://adamvangrover.github.io/adam/ns#",
      "prov:value": { "@id": "http://www.w3.org/ns/prov#value", "@type": "@json" },
    },
    "@id": `adam:trace/${digest}`,
    "@type": "prov:Activity",
    "prov:label": activity,
    "adam:cartridgeId": cartridge.meta.id,
    "adam:jsonLogicVersion": cartridge.meta.jsonLogicVersion,
    "adam:digest": digest,
    "prov:generatedAtTime": new Date().toISOString(),
    "prov:value": outputs,
  };
}

export function buildMarkdownDossier(cartridge: CartridgeConfig): string {
  const d = cartridge.dossiers[0];
  if (!d) return `# ${cartridge.meta.name}\n\nNo dossier entries available.`;
  const pulse = d.marketPulse.map((m) => `- **${m.metric}**: ${m.reading} (${m.signal}) [${m.epistemicTag}]`).join("\n");
  const conv = d.longShortConviction
    .map((c) => `- **${c.side}** ${c.theme} — \`${c.instrument}\` (${Math.round(c.conviction * 100)}%) [${c.epistemicTag}]`)
    .join("\n");
  return [
    `# ${d.title}`,
    `**Date:** ${d.date} | **Regime:** ${d.macroRegime} | **PDIL:** ${cartridge.meta.jsonLogicVersion}`,
    "",
    "## BLUF",
    d.bluf,
    "",
    "## Market Pulse",
    pulse,
    "",
    "## Long / Short Conviction",
    conv,
  ].join("\n");
}
