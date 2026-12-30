/**
 * AFOS Universal Standalone Workstation Shell
 * Boots deterministically from inlined core shards (zero network required),
 * installs Air-Gap runtime network guard, supports drag-and-drop / File System Access /
 * standard file picker shard & delta-patch mounting, and renders target studio(s).
 */

import { createAfosStateBus } from '../core/state_bus.js';
import { guardOutboundRequest, probeDeviceCapabilities, runSmokeBenchmark } from '../core/router_engine.js';
import { decodeShardFile, mountShardPayload } from '../core/shard_loader.js';
import { renderStudioCredit } from './studio_credit.js';
import { renderStudioPortfolio } from './studio_portfolio.js';
import { renderStudioPublishing } from './studio_publishing.js';
import { renderStudioSlm } from './studio_slm.js';
import { renderStudioBenchmark } from './studio_benchmark.js';

const ALL_TABS = [
  { id: 'credit', label: 'Studio A: Credit & Valuation' },
  { id: 'portfolio', label: 'Studio B: Portfolio & Risk' },
  { id: 'publishing', label: 'Studio C: Publishing Desk' },
  { id: 'slm', label: 'Studio D: SLM Foundry' },
  { id: 'benchmark', label: 'Benchmarks & Routing' },
];

function applyDeepLinkParams(bus, allowedTabs) {
  if (typeof window === 'undefined' || !window.location?.search) return;
  try {
    const q = new URLSearchParams(window.location.search);
    const studio = q.get('studio');
    if (studio && allowedTabs.some((t) => t.id === studio)) {
      bus.state.activeStudio = studio;
    }
    const ticker = q.get('ticker');
    if (ticker && bus.state.shards.corporates?.companies) {
      const upper = ticker.trim().toUpperCase();
      if (bus.state.shards.corporates.companies[upper]) {
        bus.state.credit.selectedTicker = upper;
      }
    }
    const sofr = Number(q.get('sofr'));
    if (q.has('sofr') && Number.isFinite(sofr)) {
      bus.state.credit.sofrShiftBps = Math.max(-150, Math.min(400, Math.round(sofr)));
    }
    const haircut = Number(q.get('haircut'));
    if (q.has('haircut') && Number.isFinite(haircut)) {
      bus.state.credit.ebitdaHaircutPct = Math.max(0, Math.min(50, Math.round(haircut)));
    }
    const lmt = Number(q.get('lmt'));
    if (q.has('lmt') && Number.isFinite(lmt)) {
      bus.state.credit.lmtPrimingPct = Math.max(0, Math.min(40, Math.round(lmt)));
    }
    const strategy = q.get('strategy');
    if (strategy && ['BARBELL_75_25', 'RISK_PARITY', 'MEAN_VARIANCE'].includes(strategy)) {
      bus.state.portfolio.strategy = strategy;
    }
    if (q.get('airgap') === '1' || q.get('airgap') === 'true') {
      bus.setAirGap(true);
    }
    if (q.get('mnpi') === '1' || q.get('mnpi') === 'true') {
      bus.setMnpiMode(true);
    }
  } catch {
    // Ignore malformed query strings
  }
}

export function bootWorkstation({ target = 'full', title = 'AFOS Universal Workstation', airGapLocked = false, initialShards = {}, sampleDelta = null } = {}) {
  const allowedTabs =
    target === 'full' || target === 'airgap'
      ? ALL_TABS
      : ALL_TABS.filter((t) => t.id === target || t.id === 'benchmark');

  const defaultStudio = target === 'full' || target === 'airgap' ? 'credit' : target;
  const bus = createAfosStateBus(initialShards, { defaultStudio, airGapLocked, airGapActive: airGapLocked });
  applyDeepLinkParams(bus, allowedTabs);

  // Expose canonical bus globally for inspection, Tauri IPC, and automated verification
  if (typeof window !== 'undefined') {
    window.AFOS_WORKSTATION = bus;
  }

  // Runtime fetch firewall when Air-Gap is active
  if (typeof window !== 'undefined' && typeof window.fetch === 'function' && !window.__AFOS_FETCH_GUARDED) {
    const nativeFetch = window.fetch.bind(window);
    window.__AFOS_FETCH_GUARDED = true;
    window.fetch = (input, init) => {
      const url = typeof input === 'string' ? input : input?.url || '';
      const check = guardOutboundRequest(url, 'TIER_2_BYOK_3P_API', bus);
      if (!check.allowed) {
        return Promise.reject(new Error(`AFOS Air-Gap Firewall blocked outbound fetch to ${url}`));
      }
      return nativeFetch(input, init);
    };
  }

  const root = document.getElementById('afos-root');
  if (!root) return bus;

  root.innerHTML = `
    <div class="afos-shell">
      <header class="afos-header">
        <div class="brand-block">
          <div class="brand-logo">AF</div>
          <div>
            <div class="brand-title">${title}</div>
            <div class="brand-sub">ADAM v30.next · Offline-First Multi-Target Suite · PDIL pdil_v30.next.2026-11-25</div>
          </div>
        </div>
        <div class="gov-controls">
          <button id="toggle-airgap" class="toggle-pill ${bus.state.governance.airGapActive ? 'active-danger' : ''}" title="Hard-blocks Tier 2 & Tier 4 outbound requests">
            <span>${bus.state.governance.airGapLocked ? '🔒 AIR-GAP LOCKED (CSP)' : bus.state.governance.airGapActive ? '🛡 AIR-GAP: ON' : '🌐 AIR-GAP: OFF'}</span>
          </button>
          <button id="toggle-mnpi" class="toggle-pill ${bus.state.governance.mnpiMode ? 'active-warn' : ''}" title="Restricts execution to Tier 0/1/3 Sovereign VPC">
            <span>${bus.state.governance.mnpiMode ? '🔐 MNPI: ON' : '🔓 MNPI: OFF'}</span>
          </button>
          <label class="drop-zone" id="shard-drop-zone" title="Drop or pick .json.gz shard or .delta.json patch offline">
            <span>+ Mount Shard / Delta</span>
            <input type="file" id="shard-file-input" accept=".json,.gz" style="display:none;" />
          </label>
        </div>
      </header>

      <nav class="afos-nav" id="afos-nav">
        ${allowedTabs
          .map((t) => `<button class="nav-tab ${t.id === bus.state.activeStudio ? 'active' : ''}" data-studio="${t.id}">${t.label}</button>`)
          .join('')}
      </nav>

      <main class="afos-main" id="afos-studio-view"></main>

      <footer class="afos-footer">
        <span id="footer-status">AFOS_STATE READY · Tier 0 Deterministic Ground-Truth Floor Active</span>
        <span>Safety Over Reward · Zero External CDN · Cross-OS Progressive Enhancement</span>
      </footer>
    </div>
  `;

  const viewEl = root.querySelector('#afos-studio-view');
  const navEl = root.querySelector('#afos-nav');
  const airGapBtn = root.querySelector('#toggle-airgap');
  const mnpiBtn = root.querySelector('#toggle-mnpi');
  const dropZone = root.querySelector('#shard-drop-zone');
  const fileInput = root.querySelector('#shard-file-input');
  const footerStatus = root.querySelector('#footer-status');

  const navigate = (studioId) => {
    if (!allowedTabs.some((t) => t.id === studioId)) return;
    bus.state.activeStudio = studioId;
    navEl.querySelectorAll('.nav-tab').forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-studio') === studioId);
    });
    renderActive();
  };

  let renderToken = 0;
  async function renderActive() {
    const token = ++renderToken;
    airGapBtn.className = `toggle-pill ${bus.state.governance.airGapActive ? 'active-danger' : ''}`;
    airGapBtn.textContent = bus.state.governance.airGapLocked
      ? '🔒 AIR-GAP LOCKED (CSP)'
      : bus.state.governance.airGapActive
        ? '🛡 AIR-GAP: ON'
        : '🌐 AIR-GAP: OFF';
    mnpiBtn.className = `toggle-pill ${bus.state.governance.mnpiMode ? 'active-warn' : ''}`;
    mnpiBtn.textContent = bus.state.governance.mnpiMode ? '🔐 MNPI: ON' : '🔓 MNPI: OFF';

    const st = bus.state.activeStudio;
    if (st === 'credit') {
      renderStudioCredit(viewEl, bus, { onNavigate: navigate, sampleDelta });
    } else if (st === 'portfolio') {
      await renderStudioPortfolio(viewEl, bus, { onNavigate: navigate });
    } else if (st === 'publishing') {
      renderStudioPublishing(viewEl, bus);
    } else if (st === 'slm') {
      renderStudioSlm(viewEl, bus);
    } else if (st === 'benchmark') {
      renderStudioBenchmark(viewEl, bus);
    }
    if (token !== renderToken) return;
    const issuers = Object.keys(bus.state.shards.corporates?.companies || {}).length;
    footerStatus.textContent = `AFOS_STATE · ${issuers} Issuers Loaded · Policy: ${bus.state.governance.routingPolicy} · Audit Events: ${bus.state.auditLog.length}`;
  }

  navEl.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-studio]');
    if (btn) navigate(btn.getAttribute('data-studio'));
  });

  airGapBtn.addEventListener('click', () => bus.setAirGap(!bus.state.governance.airGapActive));
  mnpiBtn.addEventListener('click', () => bus.setMnpiMode(!bus.state.governance.mnpiMode));

  const handleFiles = async (fileList) => {
    for (const file of fileList) {
      try {
        const parsed = await decodeShardFile(file);
        const res = await mountShardPayload(bus, parsed, file.name);
        footerStatus.textContent = `Mounted ${res.kind} "${res.id}" offline (${res.cache.backend}).`;
      } catch (err) {
        bus.logAudit('WARN', 'SHARD_MOUNT_FAILED', { file: file.name, error: err.message });
        footerStatus.textContent = `Shard mount error: ${err.message}`;
      }
    }
  };

  fileInput.addEventListener('change', (e) => handleFiles(e.target.files || []));
  dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    handleFiles(e.dataTransfer?.files || []);
  });

  bus.subscribe((_, evt) => {
    if (evt !== 'audit' && evt !== 'provenance') {
      renderActive();
    }
  });

  // Boot immediately with Tier 0 floor, then probe hardware + run silent smoke benchmark asynchronously
  renderActive();
  probeDeviceCapabilities(bus).then(() => runSmokeBenchmark(bus)).catch(() => {});

  return bus;
}
