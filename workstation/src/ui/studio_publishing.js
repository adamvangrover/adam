/**
 * Studio C UI — Publishing & Artifact Desk (.xlsx, .pptx, .docx, .pdf, .md, W3C PROV-O JSON-LD).
 */

import {
  generateDocxBytes,
  generateMarkdownBriefing,
  generatePdfBytes,
  generatePptxBytes,
  generateXlsxBytes,
} from '../core/publishing_engine.js';

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function downloadBlob(bytesOrText, filename, mimeType) {
  const blob = new Blob([bytesOrText], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  return blob.size;
}

export function renderStudioPublishing(container, bus) {
  const pubShard = bus.state.shards.publishing || { templates: [], market_mayhem_archive: [] };
  const briefing = generateMarkdownBriefing(bus.state);
  const templates = pubShard.templates || [];
  const archive = pubShard.market_mayhem_archive || [];

  container.innerHTML = `
    <div class="grid-sidebar">
      <div class="stack">
        <div class="card">
          <div class="card-title"><span>Briefing Schema & Metadata</span><span class="badge badge-info">100% OFFLINE</span></div>
          <div class="stack" style="gap:10px;">
            <label class="field">Template Schema
              <select id="pub-template">
                ${templates
                  .map((t) => `<option value="${esc(t.id)}" ${t.id === bus.state.publishing.selectedTemplate ? 'selected' : ''}>${esc(t.name)}</option>`)
                  .join('')}
              </select>
            </label>
            <label class="field">Document Title
              <input type="text" id="pub-title" value="${esc(bus.state.publishing.title)}" />
            </label>
            <label class="field">Author / Desk
              <input type="text" id="pub-author" value="${esc(bus.state.publishing.author)}" />
            </label>
            <label class="field">Executive Thesis / IC Commentary
              <textarea id="pub-thesis" class="mono-box" style="min-height:95px;">${esc(bus.state.publishing.customThesis)}</textarea>
            </label>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>Client-Side Artifact Generators</span><span class="badge badge-ok">ZERO CDN</span></div>
          <div class="stack" style="gap:8px;">
            <button class="btn btn-primary" id="btn-dl-xlsx">Export Formula Model (.xlsx)</button>
            <button class="btn btn-primary" id="btn-dl-pptx">Export 4-Slide IC Deck (.pptx)</button>
            <button class="btn btn-primary" id="btn-dl-docx">Export Institutional Memo (.docx)</button>
            <button class="btn btn-success" id="btn-dl-pdf">Export Binary PDF 1.4 (.pdf)</button>
            <div class="row">
              <button class="btn" id="btn-dl-md" style="flex:1;">Markdown (.md)</button>
              <button class="btn" id="btn-dl-prov" style="flex:1;">PROV-O (.jsonld)</button>
              <button class="btn" id="btn-print-css" style="flex:1;">Print CSS</button>
            </div>
          </div>
          <div id="pub-export-status" style="margin-top:8px;font-size:11px;color:var(--muted);font-family:var(--mono);">
            ${bus.state.publishing.exportedArtifacts.length
              ? `Last export: ${esc(bus.state.publishing.exportedArtifacts[0].filename)} (${bus.state.publishing.exportedArtifacts[0].bytes.toLocaleString()} B)`
              : 'Ready — exports compile live from AFOS_STATE (Studio A + Studio B).'}
          </div>
        </div>
      </div>

      <div class="stack">
        <div class="card">
          <div class="card-title">
            <span>Live Briefing Preview (Synced to AFOS_STATE)</span>
            <span class="mono">sha256: ${esc(briefing.provenance['afos:sha256'].slice(0, 18))}…</span>
          </div>
          <pre class="code-block" style="max-height:360px;">${esc(briefing.markdown)}</pre>
        </div>

        <div class="card">
          <div class="card-title"><span>Pre-Staged Market Mayhem & Outlook Archive (${archive.length} Issues)</span><span class="badge">SHARD</span></div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Title</th><th>Date</th><th>Excerpt</th></tr></thead>
              <tbody>
                ${archive
                  .slice(0, 8)
                  .map(
                    (a) => `<tr>
                      <td><strong>${esc(a.title)}</strong></td>
                      <td class="mono">${esc(a.date)}</td>
                      <td style="color:var(--muted);font-size:11.5px;">${esc(a.snippet.slice(0, 130))}…</td>
                    </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  `;

  container.querySelector('#pub-template')?.addEventListener('change', (e) => {
    bus.state.publishing.selectedTemplate = e.target.value;
    bus.emit('publishing', bus.state.publishing);
  });
  container.querySelector('#pub-title')?.addEventListener('change', (e) => {
    bus.state.publishing.title = e.target.value;
    bus.emit('publishing', bus.state.publishing);
  });
  container.querySelector('#pub-author')?.addEventListener('change', (e) => {
    bus.state.publishing.author = e.target.value;
    bus.emit('publishing', bus.state.publishing);
  });
  container.querySelector('#pub-thesis')?.addEventListener('change', (e) => {
    bus.state.publishing.customThesis = e.target.value;
    bus.emit('publishing', bus.state.publishing);
  });

  const recordExport = (filename, bytes, format) => {
    bus.state.publishing.exportedArtifacts.unshift({ filename, bytes, format, ts: new Date().toISOString() });
    bus.recordProvenance(briefing.provenance);
    bus.logAudit('INFO', 'ARTIFACT_EXPORTED_OFFLINE', { filename, format, bytes });
    const statusEl = container.querySelector('#pub-export-status');
    if (statusEl) statusEl.textContent = `Exported ${filename} (${bytes.toLocaleString()} bytes) offline.`;
  };

  const slug = (bus.state.credit.lastResult?.ticker || 'afos').toLowerCase();

  container.querySelector('#btn-dl-xlsx')?.addEventListener('click', () => {
    const bytes = generateXlsxBytes(bus.state);
    const sz = downloadBlob(bytes, `${slug}_afos_model.xlsx`, 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet');
    recordExport(`${slug}_afos_model.xlsx`, sz, 'xlsx');
  });
  container.querySelector('#btn-dl-pptx')?.addEventListener('click', () => {
    const bytes = generatePptxBytes(bus.state);
    const sz = downloadBlob(bytes, `${slug}_afos_ic_deck.pptx`, 'application/vnd.openxmlformats-officedocument.presentationml.presentation');
    recordExport(`${slug}_afos_ic_deck.pptx`, sz, 'pptx');
  });
  container.querySelector('#btn-dl-docx')?.addEventListener('click', () => {
    const bytes = generateDocxBytes(bus.state);
    const sz = downloadBlob(bytes, `${slug}_afos_memo.docx`, 'application/vnd.openxmlformats-officedocument.wordprocessingml.document');
    recordExport(`${slug}_afos_memo.docx`, sz, 'docx');
  });
  container.querySelector('#btn-dl-pdf')?.addEventListener('click', () => {
    const bytes = generatePdfBytes(bus.state);
    const sz = downloadBlob(bytes, `${slug}_afos_briefing.pdf`, 'application/pdf');
    recordExport(`${slug}_afos_briefing.pdf`, sz, 'pdf');
  });
  container.querySelector('#btn-dl-md')?.addEventListener('click', () => {
    const sz = downloadBlob(briefing.markdown, `${slug}_afos_briefing.md`, 'text/markdown');
    recordExport(`${slug}_afos_briefing.md`, sz, 'md');
  });
  container.querySelector('#btn-dl-prov')?.addEventListener('click', () => {
    const sz = downloadBlob(JSON.stringify(briefing.provenance, null, 2), `${slug}_afos_briefing.prov.jsonld`, 'application/ld+json');
    recordExport(`${slug}_afos_briefing.prov.jsonld`, sz, 'jsonld');
  });
  container.querySelector('#btn-print-css')?.addEventListener('click', () => {
    if (typeof window !== 'undefined' && typeof window.print === 'function') window.print();
  });
}
