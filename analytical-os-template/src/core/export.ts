/* Export utilities: CSV, TSV, Markdown, standalone HTML snapshot, and print. */

function downloadBlob(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function escapeCell(v: unknown, sep: string): string {
  const s = String(v ?? '');
  if (s.includes(sep) || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function exportDelimited(filename: string, headers: string[], rows: (string | number)[][], sep: ',' | '\t'): void {
  const lines = [headers.map((h) => escapeCell(h, sep)).join(sep)];
  for (const r of rows) {
    lines.push(r.map((c) => escapeCell(c, sep)).join(sep));
  }
  downloadBlob(filename, lines.join('\n') + '\n', sep === ',' ? 'text/csv;charset=utf-8' : 'text/tab-separated-values;charset=utf-8');
}

export function exportMarkdown(filename: string, md: string): void {
  downloadBlob(filename, md, 'text/markdown;charset=utf-8');
}

export function exportStandaloneHtml(filename: string, title: string, bodyHtml: string): void {
  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>${title.replace(/</g, '&lt;')}</title>
<style>
  body{font-family:Inter,system-ui,sans-serif;background:#f8f7f4;color:#141413;max-width:960px;margin:2rem auto;padding:0 1.25rem;line-height:1.55}
  h1,h2{font-family:Georgia,serif}
  table{border-collapse:collapse;width:100%;margin:1rem 0}
  th,td{border:1px solid #cbc6ba;padding:0.45rem 0.6rem;text-align:left;font-size:0.9rem}
  pre{background:#eae7df;padding:0.85rem;overflow-x:auto;font-size:0.8rem}
</style>
</head>
<body>${bodyHtml}</body>
</html>`;
  downloadBlob(filename, html, 'text/html;charset=utf-8');
}

export function triggerPrint(): void {
  if (typeof window !== 'undefined') window.print();
}
