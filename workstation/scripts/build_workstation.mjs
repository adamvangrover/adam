#!/usr/bin/env node
/**
 * AFOS Universal Standalone Workstation — Deterministic Multi-Target Compiler
 * Bundles modular ESM source (workstation/src/) + pre-staged repo shards into:
 *   1. _site/workstation/afos_workstation_full.html
 *   2. _site/workstation/afos_workstation_airgap.html   (Strict Zero-Trust CSP: connect-src 'none')
 *   3. _site/workstation/afos_credit_terminal.html      (Slim Studio A)
 *   4. _site/workstation/afos_portfolio_studio.html     (Slim Studio B)
 *   5. _site/workstation/afos_publishing_desk.html      (Slim Studio C)
 *   6. _site/workstation/afos_slm_foundry.html          (Slim Studio D)
 *   7. _site/workstation/{index.html, manifest.json, sw.js, shards/*} (PWA + Offline Bundle)
 *
 * Zero external dependencies (Node.js >= 20 built-ins only).
 */

import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');
const SRC_ROOT = path.resolve(REPO_ROOT, 'workstation/src');
const SHARDS_DIR = path.resolve(REPO_ROOT, 'workstation/shards');

function parseArgs(argv) {
  let outDir = path.resolve(REPO_ROOT, '_site/workstation');
  let deterministic = false;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--out' && argv[i + 1]) {
      outDir = path.resolve(argv[i + 1]);
      i++;
    } else if (argv[i] === '--deterministic') {
      deterministic = true;
    }
  }
  return { outDir, deterministic };
}

const CLI_ARGS = parseArgs(process.argv.slice(2));
const OUT_DIR = CLI_ARGS.outDir;

function sha256(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function loadGzipShard(filename) {
  const full = path.join(SHARDS_DIR, filename);
  return JSON.parse(zlib.gunzipSync(fs.readFileSync(full)).toString('utf8'));
}

/**
 * Lightweight deterministic ESM -> scoped CJS module transpiler for workstation/src/*.js.
 * Preserves full lexical isolation per module (zero eval, zero external deps).
 */
function transformEsmToCjs(code, relId) {
  const dir = path.posix.dirname(relId);
  const resolveRel = (spec) => {
    const joined = path.posix.normalize(path.posix.join(dir, spec));
    return joined.startsWith('.') ? joined : `./${joined}`;
  };

  let out = code;

  // Multi-line or single-line named imports: import { a, b as c } from './x.js';
  out = out.replace(/import\s*\{([\s\S]*?)\}\s*from\s*['"]([^'"]+)['"]\s*;?/g, (_, names, spec) => {
    const cleaned = names
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .map((s) => s.replace(/\s+as\s+/g, ': '))
      .join(', ');
    return `const { ${cleaned} } = __require(${JSON.stringify(resolveRel(spec))});`;
  });

  // Export async function / function / const / let / class
  const exportedNames = [];
  out = out.replace(/export\s+async\s+function\s+([A-Za-z0-9_$]+)/g, (_, name) => {
    exportedNames.push(name);
    return `async function ${name}`;
  });
  out = out.replace(/export\s+function\s+([A-Za-z0-9_$]+)/g, (_, name) => {
    exportedNames.push(name);
    return `function ${name}`;
  });
  out = out.replace(/export\s+(const|let|var)\s+([A-Za-z0-9_$]+)/g, (_, kw, name) => {
    exportedNames.push(name);
    return `${kw} ${name}`;
  });

  if (exportedNames.length) {
    out += `\n${exportedNames.map((n) => `exports.${n} = ${n};`).join('\n')}\n`;
  }
  return out;
}

function bundleModules(entryModules) {
  const visited = new Set();
  const ordered = [];

  function walk(relId) {
    const norm = relId.startsWith('./') ? relId : `./${relId}`;
    if (visited.has(norm)) return;
    visited.add(norm);
    const full = path.join(SRC_ROOT, norm.replace(/^\.\//, ''));
    const src = fs.readFileSync(full, 'utf8');
    const dir = path.posix.dirname(norm);
    const importRe = /import\s*\{[\s\S]*?\}\s*from\s*['"]([^'"]+)['"]/g;
    let m;
    while ((m = importRe.exec(src)) !== null) {
      const dep = path.posix.normalize(path.posix.join(dir, m[1]));
      walk(dep.startsWith('.') ? dep : `./${dep}`);
    }
    ordered.push({ id: norm, body: transformEsmToCjs(src, norm) });
  }

  for (const e of entryModules) walk(e);

  const defs = ordered
    .map((m) => `  ${JSON.stringify(m.id)}: function(exports, __require) {\n${m.body}\n  }`)
    .join(',\n');

  return `(function() {
  const __modules = {\n${defs}\n  };
  const __cache = {};
  function __require(id) {
    if (__cache[id]) return __cache[id].exports;
    const fn = __modules[id];
    if (!fn) throw new Error('AFOS bundle missing module: ' + id);
    const mod = { exports: {} };
    __cache[id] = mod;
    fn(mod.exports, __require);
    return mod.exports;
  }
  window.__AFOS_BOOT = __require('./ui/app.js').bootWorkstation;
})();`;
}

function escapeJsonForScript(obj) {
  return JSON.stringify(obj).replace(/</g, '\\u003c').replace(/>/g, '\\u003e').replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');
}

function buildHtmlTarget({ filename, title, target, airGapLocked = false, shards, sampleDelta, bundleJs, cssText, pwa = false }) {
  const cspMeta = airGapLocked
    ? `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; worker-src blob:; connect-src 'none'; base-uri 'none'; form-action 'none';">`
    : `<meta http-equiv="Content-Security-Policy" content="default-src 'self' data: blob:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; connect-src 'self' http://127.0.0.1:* http://localhost:* https:;">`;

  const pwaLinks = pwa && !airGapLocked
    ? `<link rel="manifest" href="./manifest.json"><meta name="theme-color" content="#070b12">`
    : `<meta name="theme-color" content="#070b12">`;

  const swReg = pwa && !airGapLocked
    ? `if ('serviceWorker' in navigator && location.protocol.startsWith('http')) { navigator.serviceWorker.register('./sw.js').catch(function(){}); }`
    : '';

  const bootPayload = {
    target,
    title,
    airGapLocked,
    initialShards: shards,
    sampleDelta,
  };

  const html = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${title}</title>
  ${cspMeta}
  ${pwaLinks}
  <style>${cssText}</style>
</head>
<body>
  <div id="afos-root"></div>
  <script>${bundleJs}</script>
  <script>
    (function(){
      var cfg = ${escapeJsonForScript(bootPayload)};
      window.__AFOS_BOOT(cfg);
      ${swReg}
    })();
  </script>
</body>
</html>
`;

  const outPath = path.join(OUT_DIR, filename);
  fs.writeFileSync(outPath, html, 'utf8');
  const buf = Buffer.from(html, 'utf8');
  return { filename, bytes: buf.length, sha256: sha256(buf), airGapLocked, target };
}

function buildCompactCorporates(fullCorp) {
  const coreTickers = ['BLTC', 'SYNTH_TMT_01', 'NVDA', 'MSFT', 'AAPL', 'TSLA', 'JPM', 'GS', 'XOM', 'KO'];
  const subset = {};
  for (const t of coreTickers) {
    if (fullCorp.companies[t]) subset[t] = fullCorp.companies[t];
  }
  return { ...fullCorp, companies: subset, record_count: Object.keys(subset).length };
}

function buildPwaAssets(targets, manifestJson) {
  const svgIcon = encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128"><rect width="128" height="128" rx="24" fill="#0b111d"/><rect x="12" y="12" width="104" height="104" rx="18" fill="#0284c7"/><text x="64" y="80" text-anchor="middle" font-family="monospace" font-size="52" font-weight="bold" fill="#fff">AF</text></svg>'
  );

  const pwaManifest = {
    name: 'AFOS Universal Standalone Workstation',
    short_name: 'AFOS Workstation',
    description: 'ADAM Financial Operating System — Offline-First Credit, Portfolio, Publishing & SLM Workstation',
    start_url: './afos_workstation_full.html',
    display: 'standalone',
    background_color: '#070b12',
    theme_color: '#070b12',
    icons: [{ src: `data:image/svg+xml,${svgIcon}`, sizes: '128x128', type: 'image/svg+xml' }],
  };
  fs.writeFileSync(path.join(OUT_DIR, 'manifest.json'), JSON.stringify(pwaManifest, null, 2) + '\n');

  const cacheList = [
    './index.html',
    './manifest.json',
    ...targets.map((t) => `./${t.filename}`),
    './shards/manifest.json',
    ...manifestJson.shards.map((s) => `./shards/${s.filename}`),
  ];

  const sw = `// AFOS Workstation Offline-First Service Worker
const CACHE_NAME = 'afos-workstation-v30-3-1';
const PRECACHE = ${JSON.stringify(cacheList, null, 2)};

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(CACHE_NAME).then((c) => c.addAll(PRECACHE)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  event.respondWith(
    caches.match(event.request).then((cached) => cached || fetch(event.request).then((resp) => {
      if (resp.ok && event.request.url.startsWith(self.location.origin)) {
        const clone = resp.clone();
        caches.open(CACHE_NAME).then((c) => c.put(event.request, clone));
      }
      return resp;
    }).catch(() => cached))
  );
});
`;
  fs.writeFileSync(path.join(OUT_DIR, 'sw.js'), sw, 'utf8');

  const indexHtml = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AFOS Universal Standalone Workstation Suite</title>
  <link rel="manifest" href="./manifest.json" />
  <style>
    body{margin:0;background:#070b12;color:#e6edf7;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;padding:28px;max-width:1040px;margin:0 auto;}
    h1{margin:0 0 6px;font-size:24px;} p.sub{color:#8ea1bd;margin:0 0 22px;font-family:monospace;font-size:12px;}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;}
    a.card{display:block;text-decoration:none;color:inherit;background:#0f1623;border:1px solid #24324a;border-radius:10px;padding:16px;}
    a.card:hover{border-color:#38bdf8;background:#162033;}
    .tag{display:inline-block;font-family:monospace;font-size:11px;padding:2px 8px;border-radius:999px;background:#162033;border:1px solid #38bdf8;color:#7dd3fc;margin-bottom:8px;}
    .tag.air{border-color:#ef4444;color:#fca5a5;}
    .sz{font-family:monospace;font-size:11px;color:#8ea1bd;margin-top:8px;}
  </style>
</head>
<body>
  <main id="main-content">
  <div style="margin-bottom:14px;font-family:monospace;font-size:12px;">
    <a href="../" style="color:#38bdf8;text-decoration:none;">← ADAM OS Gateway Launchpad</a>
    &nbsp;·&nbsp;
    <a href="../coverage/index.html" style="color:#8ea1bd;text-decoration:none;">122-Issuer Coverage</a>
    &nbsp;·&nbsp;
    <a href="../datacenter/" style="color:#8ea1bd;text-decoration:none;">Data Center Monitor</a>
    &nbsp;·&nbsp;
    <a href="../sectors/" style="color:#8ea1bd;text-decoration:none;">11 GICS Sectors</a>
    &nbsp;·&nbsp;
    <a href="../showcase/" style="color:#8ea1bd;text-decoration:none;">Showcase</a>
    &nbsp;·&nbsp;
    <a href="../directory/" style="color:#8ea1bd;text-decoration:none;">Directory</a>
  </div>
  <h1>AFOS Universal Standalone Workstation Suite (v30.3)</h1>
  <p class="sub">ADAM v30.3 · Preloaded with 122 Live SEC-Verified Issuers (11 GICS Sectors, IG–CCC), 41 Data Center/AI Issuers (MW &amp; ASC 842 Leases) &amp; Live FRED Curves · Zero External CDN</p>
  <div class="grid">
    ${targets
      .map(
        (t) => `<a class="card" href="./${t.filename}">
          <span class="tag ${t.airGapLocked ? 'air' : ''}">${t.airGapLocked ? 'ZERO-TRUST AIR-GAP CSP' : t.target.toUpperCase()}</span>
          <div style="font-weight:700;font-size:15px;">${t.filename}</div>
          <div class="sz">${(t.bytes / 1024).toFixed(1)} KB · sha256:${t.sha256.slice(0, 14)}…</div>
        </a>`
      )
      .join('')}
  </div>
  <h2 style="margin-top:28px;font-size:16px;">Pre-Staged Knowledge Shards (Drop onto any app offline)</h2>
  <ul style="font-family:monospace;font-size:12px;color:#8ea1bd;">
    ${manifestJson.shards.map((s) => `<li><a style="color:#38bdf8" href="./shards/${s.filename}">${s.filename}</a> — ${(s.gzip_bytes / 1024).toFixed(1)} KB gz (${s.record_count} records, as_of ${s.as_of_ts})</li>`).join('')}
    <li><a style="color:#38bdf8" href="./shards/live_122_issuers_v30_3.json">live_122_issuers_v30_3.json</a> — Live 122-Issuer 11-GICS IG–CCC Models, Rating Bridges &amp; Target Prices Shard</li>
    <li><a style="color:#38bdf8" href="./shards/live_stress_matrix_v30_3.json">live_stress_matrix_v30_3.json</a> — Live 5-Scenario Macro &amp; Supply-Chain Stress Matrix Shard</li>
    <li><a style="color:#38bdf8" href="./shards/live_sector_analytics_v30_3.json">live_sector_analytics_v30_3.json</a> — Live 11-GICS Sector Analytics &amp; Cyclical/Secular Matrix Shard</li>
    <li><a style="color:#38bdf8" href="./shards/live_datacenter_monitor_v30_3.json">live_datacenter_monitor_v30_3.json</a> — Live 41-Issuer Data Center Monitor (SEC ASC 842 Leases &amp; 10-K MW Capacity)</li>
    <li><a style="color:#38bdf8" href="./shards/sample_delta_patch.delta.json">sample_delta_patch.delta.json</a> — Bitemporal Q4 Delta Patch Pack</li>
    <li><a style="color:#38bdf8" href="./shards/manifest.sha256">manifest.sha256</a> — SHA-256 Verification Manifest</li>
  </ul>
  <p style="margin-top:20px;font-family:monospace;font-size:12px;color:#8ea1bd;">
    <a style="color:#38bdf8" href="../index.html">← Back to Launchpad</a> ·
    <a style="color:#38bdf8" href="../coverage/index.html">122-Issuer Coverage Hub</a> ·
    <a style="color:#38bdf8" href="../fortress-hunt/">Fortress &amp; Hunt</a> ·
    <a style="color:#38bdf8" href="../guide/">Field Guide &amp; FAQ</a>
  </p>
  </main>
</body>
</html>
`;
  fs.writeFileSync(path.join(OUT_DIR, 'index.html'), indexHtml, 'utf8');
}

function main() {
  if (!fs.existsSync(path.join(SHARDS_DIR, 'manifest.json'))) {
    execFileSync(process.execPath, [path.join(__dirname, 'build_shards.mjs')], { stdio: 'inherit' });
  }

  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.mkdirSync(path.join(OUT_DIR, 'shards'), { recursive: true });

  // Copy pre-staged shards into _site/workstation/shards/
  for (const file of fs.readdirSync(SHARDS_DIR)) {
    fs.copyFileSync(path.join(SHARDS_DIR, file), path.join(OUT_DIR, 'shards', file));
  }
  // Stage live 122-issuer v30.3 shards (+ backwards-compatible v30.2 filenames)
  const liveShards = [
    [path.join(REPO_ROOT, 'data/models/universe_summary.json'), 'live_122_issuers_v30_3.json'],
    [path.join(REPO_ROOT, 'data/models/stress_matrix.json'), 'live_stress_matrix_v30_3.json'],
    [path.join(REPO_ROOT, 'data/models/sector_analytics.json'), 'live_sector_analytics_v30_3.json'],
    [path.join(REPO_ROOT, 'data/models/datacenter_monitor.json'), 'live_datacenter_monitor_v30_3.json'],
    [path.join(REPO_ROOT, 'data/models/universe_summary.json'), 'live_60_issuers_v30_2.json'],
    [path.join(REPO_ROOT, 'data/models/stress_matrix.json'), 'live_stress_matrix_v30_2.json'],
  ];
  for (const [src, dstName] of liveShards) {
    if (fs.existsSync(src)) {
      fs.copyFileSync(src, path.join(OUT_DIR, 'shards', dstName));
    }
  }

  const manifestJson = JSON.parse(fs.readFileSync(path.join(SHARDS_DIR, 'manifest.json'), 'utf8'));
  const corpShard = loadGzipShard('shard_corporates_credit.json.gz');
  const macroShard = loadGzipShard('shard_macro_portfolio.json.gz');
  const pubShard = loadGzipShard('shard_publishing_templates.json.gz');
  const slmShard = loadGzipShard('shard_slm_evals.json.gz');
  const sampleDelta = JSON.parse(fs.readFileSync(path.join(SHARDS_DIR, 'sample_delta_patch.delta.json'), 'utf8'));

  const compactCorp = buildCompactCorporates(corpShard);
  const cssText = fs.readFileSync(path.join(SRC_ROOT, 'ui/styles.css'), 'utf8');
  const bundleJs = bundleModules(['./ui/app.js']);
  // Compile-time JS syntax verification (throws immediately on any syntax bug)
  new vm.Script(bundleJs, { filename: 'afos_workstation_bundle.js' });

  const targets = [
    buildHtmlTarget({
      filename: 'afos_workstation_full.html',
      title: 'AFOS Universal Workstation (Full Suite)',
      target: 'full',
      airGapLocked: false,
      shards: { corporates: corpShard, macro: macroShard, publishing: pubShard, slm: slmShard },
      sampleDelta,
      bundleJs,
      cssText,
      pwa: true,
    }),
    buildHtmlTarget({
      filename: 'afos_workstation_airgap.html',
      title: 'AFOS Universal Workstation (Zero-Trust Air-Gap)',
      target: 'airgap',
      airGapLocked: true,
      shards: { corporates: corpShard, macro: macroShard, publishing: pubShard, slm: slmShard },
      sampleDelta,
      bundleJs,
      cssText,
      pwa: false,
    }),
    buildHtmlTarget({
      filename: 'afos_credit_terminal.html',
      title: 'AFOS Credit & Valuation Terminal (Studio A)',
      target: 'credit',
      airGapLocked: false,
      shards: { corporates: corpShard, macro: null, publishing: null, slm: { smoke_eval_fixtures: slmShard.smoke_eval_fixtures } },
      sampleDelta,
      bundleJs,
      cssText,
      pwa: true,
    }),
    buildHtmlTarget({
      filename: 'afos_portfolio_studio.html',
      title: 'AFOS Portfolio & Risk Studio (Studio B)',
      target: 'portfolio',
      airGapLocked: false,
      shards: { corporates: null, macro: macroShard, publishing: null, slm: { smoke_eval_fixtures: slmShard.smoke_eval_fixtures } },
      sampleDelta: null,
      bundleJs,
      cssText,
      pwa: true,
    }),
    buildHtmlTarget({
      filename: 'afos_publishing_desk.html',
      title: 'AFOS Publishing & Artifact Desk (Studio C)',
      target: 'publishing',
      airGapLocked: false,
      shards: { corporates: compactCorp, macro: macroShard, publishing: pubShard, slm: { smoke_eval_fixtures: slmShard.smoke_eval_fixtures } },
      sampleDelta: null,
      bundleJs,
      cssText,
      pwa: true,
    }),
    buildHtmlTarget({
      filename: 'afos_slm_foundry.html',
      title: 'AFOS Local Open-Weight & SLM Foundry (Studio D)',
      target: 'slm',
      airGapLocked: false,
      shards: { corporates: compactCorp, macro: null, publishing: null, slm: slmShard },
      sampleDelta: null,
      bundleJs,
      cssText,
      pwa: true,
    }),
  ];

  buildPwaAssets(targets, manifestJson);

  const builtAt = CLI_ARGS.deterministic
    ? new Date(Number(process.env.SOURCE_DATE_EPOCH || '1765411200') * 1000).toISOString()
    : new Date().toISOString();
  const buildReport = {
    built_at: builtAt,
    output_dir: 'workstation',
    targets,
  };
  fs.writeFileSync(path.join(OUT_DIR, 'build_report.json'), JSON.stringify(buildReport, null, 2) + '\n');

  console.log(`\nCompiled AFOS Multi-Target Workstation Suite -> ${OUT_DIR}:`);
  for (const t of targets) {
    console.log(`  - ${t.filename.padEnd(32)} ${(t.bytes / 1024).toFixed(1).padStart(6)} KB | sha256=${t.sha256.slice(0, 12)}...${t.airGapLocked ? " [CSP connect-src 'none']" : ''}`);
  }
  console.log('  - PWA bundle: index.html, manifest.json, sw.js, shards/*');
}

main();
