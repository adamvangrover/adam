/**
 * AFOS Canonical State Bus (AFOS_STATE), Provenance SHA-256 Engine,
 * Bitemporal Staleness Evaluator, Delta-Patch Merger, and Air-Gap Governance.
 */

/**
 * Pure-JS synchronous SHA-256 (FIPS 180-4) so SHA-256 provenance digests work
 * identically in Node.js, HTTPS, localhost, AND air-gapped file:// browsers
 * where window.crypto.subtle may be unavailable.
 */
const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export function sha256Hex(input) {
  const bytes = typeof input === 'string' ? new TextEncoder().encode(input) : new Uint8Array(input);
  const bitLen = bytes.length * 8;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const buf = new Uint8Array(paddedLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const view = new DataView(buf.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(paddedLen - 4, bitLen >>> 0, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const w = new Uint32Array(64);
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) w[i] = view.getUint32(offset + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
      const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + temp1) >>> 0;
      d = c; c = b; b = a; a = (temp1 + temp2) >>> 0;
    }
    h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
  }
  return [h0, h1, h2, h3, h4, h5, h6, h7].map((x) => x.toString(16).padStart(8, '0')).join('');
}

export function canonicalJson(obj) {
  if (obj === null || typeof obj !== 'object') return JSON.stringify(obj);
  if (Array.isArray(obj)) return '[' + obj.map(canonicalJson).join(',') + ']';
  const keys = Object.keys(obj).sort();
  return '{' + keys.map((k) => JSON.stringify(k) + ':' + canonicalJson(obj[k])).join(',') + '}';
}

/**
 * Compute bitemporal staleness badge against reference timestamp.
 * FRESH: <= 7 days | STALE_T1: 8-45 days | STALE_T2: > 45 days
 */
export function computeStaleness(asOfTs, referenceTs = new Date().toISOString()) {
  const tAsOf = Date.parse(asOfTs);
  const tRef = Date.parse(referenceTs);
  if (!Number.isFinite(tAsOf) || !Number.isFinite(tRef)) {
    return { badge: 'STALE_T2', age_days: 999, label: 'UNKNOWN_TIMESTAMP' };
  }
  const ageDays = Math.max(0, Math.round((tRef - tAsOf) / 86400000));
  if (ageDays <= 7) return { badge: 'FRESH', age_days: ageDays, label: `FRESH (${ageDays}d)` };
  if (ageDays <= 45) return { badge: 'STALE_T1', age_days: ageDays, label: `STALE_T1 (${ageDays}d)` };
  return { badge: 'STALE_T2', age_days: ageDays, label: `STALE_T2 (${ageDays}d)` };
}

/**
 * Build W3C PROV-O JSON-LD attestation for any AFOS analytical output.
 */
export function buildProvO({
  artifactType,
  asOfTs,
  dataSource,
  routingTier = 'TIER_0_OFFLINE_DETERMINISTIC',
  modelId = 'DETERMINISTIC',
  jsonLogicVersion = 'pdil_v30.next.2026-11-25',
  payload,
  airGapActive = false,
  mnpiMode = false,
}) {
  const generatedAt = new Date().toISOString();
  const digest = sha256Hex(canonicalJson(payload));
  return {
    '@context': {
      prov: 'http://www.w3.org/ns/prov#',
      afos: 'https://adam.afos.local/ns/v30#',
      xsd: 'http://www.w3.org/2001/XMLSchema#',
    },
    '@type': 'prov:Entity',
    '@id': `urn:afos:artifact:${artifactType}:${digest.slice(0, 16)}`,
    'prov:generatedAtTime': generatedAt,
    'afos:as_of_ts': asOfTs,
    'afos:data_source': dataSource,
    'afos:routing_tier': routingTier,
    'afos:model_id': modelId,
    'afos:jsonLogic_version': jsonLogicVersion,
    'afos:air_gap_active': airGapActive,
    'afos:mnpi_mode': mnpiMode,
    'afos:sha256': digest,
    'prov:wasGeneratedBy': {
      '@type': 'prov:Activity',
      'prov:used': dataSource,
      'prov:wasAssociatedWith': `urn:afos:engine:${routingTier}:${modelId}`,
    },
  };
}

/**
 * Apply an incremental .delta.json patch pack to a shard while preserving bitemporal history.
 */
export function applyDeltaPatch(baseShard, deltaPack) {
  if (!baseShard || !deltaPack || deltaPack.target_shard !== baseShard.shard_id) {
    throw new Error(`Delta patch target mismatch: expected ${baseShard?.shard_id}, got ${deltaPack?.target_shard}`);
  }
  const next = structuredClone(baseShard);
  next.bitemporal_history = Array.isArray(next.bitemporal_history) ? next.bitemporal_history : [];
  next.applied_deltas = Array.isArray(next.applied_deltas) ? next.applied_deltas : [];

  for (const op of deltaPack.operations || []) {
    if (op.op === 'merge_company' && op.ticker && next.companies?.[op.ticker]) {
      const prior = structuredClone(next.companies[op.ticker]);
      next.bitemporal_history.push({
        entity: op.ticker,
        valid_from: prior.as_of_ts,
        superseded_at: deltaPack.as_of_ts,
        patch_id: deltaPack.patch_id,
        snapshot: prior,
      });
      const target = next.companies[op.ticker];
      for (const [k, v] of Object.entries(op.patch || {})) {
        if (k === 'financials_m' && typeof v === 'object') {
          target.financials_m = { ...target.financials_m, ...v };
        } else {
          target[k] = v;
        }
      }
      target.delta_note = op.note || '';
      target.source = `${prior.source} + ${deltaPack.patch_id}`;
    }
  }
  next.as_of_ts = deltaPack.as_of_ts || next.as_of_ts;
  next.applied_deltas.push({
    patch_id: deltaPack.patch_id,
    as_of_ts: deltaPack.as_of_ts,
    applied_at: new Date().toISOString(),
    op_count: (deltaPack.operations || []).length,
  });
  return next;
}

/**
 * Create the canonical AFOS_STATE reactive state bus.
 */
export function createAfosStateBus(initialShards = {}, options = {}) {
  const listeners = new Set();
  const state = {
    version: 'v30.next-workstation-1.0',
    activeStudio: options.defaultStudio || 'credit',
    governance: {
      airGapActive: Boolean(options.airGapLocked || options.airGapActive),
      airGapLocked: Boolean(options.airGapLocked),
      mnpiMode: false,
      routingPolicy: options.airGapLocked ? 'FORCE_OFFLINE' : 'AUTO',
      referenceTs: options.referenceTs || new Date().toISOString(),
    },
    shards: {
      corporates: initialShards.corporates || null,
      macro: initialShards.macro || null,
      publishing: initialShards.publishing || null,
      slm: initialShards.slm || null,
    },
    shardMeta: initialShards.meta || [],
    credit: {
      selectedTicker: 'BLTC',
      sofrShiftBps: 0,
      ebitdaHaircutPct: 0,
      lmtPrimingPct: 0,
      lastResult: null,
    },
    portfolio: {
      strategy: 'BARBELL_75_25',
      limitTemplate: 'institutional_barbell',
      totalCapitalUsd: 10000000,
      mcPaths: 1500,
      mcSeed: 20261125,
      holdings: [],
      budget: {
        monthlyIncome: 45000,
        monthlyExpenses: 22000,
        liquidReserve: 350000,
        targetSavingsPct: 35,
      },
      lastOptimization: null,
    },
    publishing: {
      selectedTemplate: 'credit_ic_memo',
      title: 'AFOS Institutional Credit & Portfolio Briefing',
      author: 'AFOS Workstation Desk',
      customThesis: '',
      exportedArtifacts: [],
    },
    slm: {
      selectedFixtureId: 'SMOKE-CRD-001',
      selectedRecipeId: 'mlx_lora_apple_silicon',
      traces: [],
      evalResults: null,
      loraConfig: {
        modelParamsB: 7,
        quantBits: 4,
        rank: 16,
        alpha: 32,
        seqLen: 4096,
        batchSize: 4,
        lr: 0.0001,
        method: 'SFT_QLORA',
      },
    },
    benchmarks: {
      hardware: null,
      tierRuns: [],
      lastRunAt: null,
    },
    endpoints: {
      localhostBridgeUrl: 'http://127.0.0.1:8787',
      byokProvider: 'openai',
      byokModel: 'gpt-6.2-astra',
      byokBaseUrl: 'https://api.openai.com/v1',
      byokKeySessionOnly: '',
      vpcEndpointUrl: '',
      vpcModel: 'gpt-oss-120b-vpc',
      hostedAfosUrl: '',
    },
    auditLog: [],
    provenanceLedger: [],
  };

  function emit(eventType, detail = {}) {
    for (const fn of listeners) {
      try {
        fn(state, eventType, detail);
      } catch (err) {
        // Keep bus resilient
        if (typeof console !== 'undefined') console.error('[AFOS_STATE listener error]', err);
      }
    }
  }

  function logAudit(level, action, detail = {}) {
    const entry = {
      id: `aud_${Date.now()}_${state.auditLog.length + 1}`,
      ts: new Date().toISOString(),
      level,
      action,
      detail,
    };
    state.auditLog.unshift(entry);
    if (state.auditLog.length > 250) state.auditLog.length = 250;
    emit('audit', entry);
    return entry;
  }

  function recordProvenance(prov) {
    state.provenanceLedger.unshift(prov);
    if (state.provenanceLedger.length > 100) state.provenanceLedger.length = 100;
    emit('provenance', prov);
    return prov;
  }

  function setAirGap(enabled) {
    if (state.governance.airGapLocked && !enabled) {
      logAudit('WARN', 'AIRGAP_UNLOCK_DENIED', { reason: 'Dedicated Zero-Trust Air-Gap build enforces connect-src none.' });
      return false;
    }
    state.governance.airGapActive = Boolean(enabled);
    if (enabled && (state.governance.routingPolicy === 'BEST_QUALITY' || state.governance.routingPolicy === 'LOWEST_COST')) {
      state.governance.routingPolicy = 'FORCE_OFFLINE';
    }
    logAudit('INFO', enabled ? 'AIRGAP_ENABLED' : 'AIRGAP_DISABLED', {
      routingPolicy: state.governance.routingPolicy,
    });
    emit('governance', state.governance);
    return true;
  }

  function setMnpiMode(enabled) {
    state.governance.mnpiMode = Boolean(enabled);
    logAudit('INFO', enabled ? 'MNPI_MODE_ENABLED' : 'MNPI_MODE_DISABLED', {
      allowedTiers: enabled ? ['TIER_0', 'TIER_1A', 'TIER_1B', 'TIER_3_SOVEREIGN_VPC'] : 'ALL',
    });
    emit('governance', state.governance);
  }

  /**
   * 1-Click Cross-Studio Pipeline: Push underwritten credit obligor into Studio B Portfolio.
   */
  function pushCreditToPortfolio(creditResult) {
    if (!creditResult) return;
    const existing = state.portfolio.holdings.find((h) => h.id === creditResult.ticker);
    const impliedReturn = Math.max(-0.25, Math.min(0.45, creditResult.valuation.blended_upside_pct / 100));
    const entry = {
      id: creditResult.ticker,
      name: `${creditResult.name} (${creditResult.ticker})`,
      sleeve: creditResult.credit.is_high_yield ? 'Credit / Activist' : 'Secular Equity',
      expected_return: Number.isFinite(impliedReturn) ? +(0.045 + impliedReturn * 0.45).toFixed(4) : 0.08,
      vol: creditResult.inputs.equity_vol || 0.30,
      rating: creditResult.credit.implied_sp_rating,
      sector: creditResult.sector,
      pd_1y: creditResult.credit.blended_pd_1y,
      weight: existing ? existing.weight : 0.08,
      target_price: creditResult.valuation.blended_target_price,
    };
    if (existing) {
      Object.assign(existing, entry);
    } else {
      state.portfolio.holdings.push(entry);
      // Re-normalize weights to 1.0
      const sum = state.portfolio.holdings.reduce((s, h) => s + h.weight, 0) || 1;
      state.portfolio.holdings.forEach((h) => {
        h.weight = +(h.weight / sum).toFixed(4);
      });
    }
    logAudit('INFO', 'PIPELINE_CREDIT_TO_PORTFOLIO', {
      ticker: creditResult.ticker,
      rating: entry.rating,
      pd_1y: entry.pd_1y,
      target_price: entry.target_price,
    });
    emit('portfolio', state.portfolio);
  }

  /**
   * 1-Click Cross-Studio Pipeline: Export verified reasoning trace into Studio D SLM Foundry.
   */
  function pushTraceToSlmFoundry(traceRecord) {
    state.slm.traces.unshift({
      id: `trace_${Date.now()}`,
      created_at: new Date().toISOString(),
      ...traceRecord,
    });
    if (state.slm.traces.length > 50) state.slm.traces.length = 50;
    logAudit('INFO', 'PIPELINE_TRACE_TO_SLM', {
      source_studio: traceRecord.studio,
      ticker: traceRecord.ticker || 'PORTFOLIO',
      sha256: traceRecord.provenance?.['afos:sha256']?.slice(0, 12),
    });
    emit('slm', state.slm);
  }

  return {
    state,
    subscribe(fn) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    emit,
    logAudit,
    recordProvenance,
    setAirGap,
    setMnpiMode,
    pushCreditToPortfolio,
    pushTraceToSlmFoundry,
    applyDeltaToCorporates(deltaPack) {
      const updated = applyDeltaPatch(state.shards.corporates, deltaPack);
      state.shards.corporates = updated;
      logAudit('INFO', 'DELTA_PATCH_APPLIED', {
        patch_id: deltaPack.patch_id,
        as_of_ts: deltaPack.as_of_ts,
        operations: (deltaPack.operations || []).length,
      });
      emit('shards', state.shards);
      return updated;
    },
  };
}
