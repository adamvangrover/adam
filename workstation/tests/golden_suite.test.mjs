/**
 * AFOS Universal Standalone Workstation — Offline Regression Golden Suite
 * Pins 16 canonical deterministic tests (credit ratings, PDIL rules, LMT waterfalls,
 * portfolio optimizers/limit breaches, seeded VaR, OOXML/PDF exports, SLM evals,
 * SR 11-7 & Air-Gap firewalls, delta patches) so refactors never silently drift Tier 0 math.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

import { evaluatePdilRule } from '../src/core/jsonlogic.js';
import { applyDeltaPatch, computeStaleness, createAfosStateBus, sha256Hex } from '../src/core/state_bus.js';
import { evaluateCompanyCredit, runLmtWaterfall } from '../src/core/credit_engine.js';
import { evaluateRiskLimits, runPortfolioSuite } from '../src/core/portfolio_engine.js';
import { generateDocxBytes, generateMarkdownBriefing, generatePdfBytes, generatePptxBytes, generateXlsxBytes } from '../src/core/publishing_engine.js';
import { estimateLoraFootprint, runDeterministicFixtureBaseline, scoreEvalFixture } from '../src/core/slm_engine.js';
import { guardOutboundRequest, resolveRoute } from '../src/core/router_engine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SHARDS_DIR = path.resolve(__dirname, '../shards');

const corpShard = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(SHARDS_DIR, 'shard_corporates_credit.json.gz'))).toString('utf8'));
const macroShard = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(SHARDS_DIR, 'shard_macro_portfolio.json.gz'))).toString('utf8'));
const pubShard = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(SHARDS_DIR, 'shard_publishing_templates.json.gz'))).toString('utf8'));
const slmShard = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(SHARDS_DIR, 'shard_slm_evals.json.gz'))).toString('utf8'));
const sampleDelta = JSON.parse(fs.readFileSync(path.join(SHARDS_DIR, 'sample_delta_patch.delta.json'), 'utf8'));

test('01. PDIL snc_grade_from_icr matches pdil_v30.next.2026-11-25 thresholds', () => {
  const r1 = evaluatePdilRule(corpShard.pdil_rules, 'snc_grade_from_icr', { stressed_icr: 0.95 });
  const r2 = evaluatePdilRule(corpShard.pdil_rules, 'snc_grade_from_icr', { stressed_icr: 1.30 });
  const r3 = evaluatePdilRule(corpShard.pdil_rules, 'snc_grade_from_icr', { stressed_icr: 1.70 });
  const r4 = evaluatePdilRule(corpShard.pdil_rules, 'snc_grade_from_icr', { stressed_icr: 2.40 });
  assert.equal(r1.result, 'DOUBTFUL');
  assert.equal(r2.result, 'SUBSTANDARD');
  assert.equal(r3.result, 'SPECIAL_MENTION');
  assert.equal(r4.result, 'PASS_WATCH');
  assert.equal(r4.jsonLogic_version, 'pdil_v30.next.2026-11-25');
});

test('02. PDIL catalyst_state_transition enforces DISTRESSED_FREEZE hysteresis without human release', () => {
  const locked = evaluatePdilRule(corpShard.pdil_rules, 'catalyst_state_transition', {
    prior_state: 'DISTRESSED_FREEZE',
    hy_oas_bps: 310,
    hy_5d_widening_bps: 5,
    dow_close_pct: 0.5,
    vix: 15,
    human_release_approved: false,
  });
  assert.equal(locked.result, 'DISTRESSED_FREEZE');
  const released = evaluatePdilRule(corpShard.pdil_rules, 'catalyst_state_transition', {
    prior_state: 'DISTRESSED_FREEZE',
    hy_oas_bps: 310,
    hy_5d_widening_bps: 5,
    dow_close_pct: 0.5,
    vix: 15,
    human_release_approved: true,
  });
  assert.equal(released.result, 'NORMAL_MONITORING');
});

test('03. PDIL missing jsonLogic_version triggers Layer 0 FAIL hard abort', () => {
  const bad = evaluatePdilRule({ rules: corpShard.pdil_rules.rules }, 'snc_grade_from_icr', { stressed_icr: 3.0 });
  assert.equal(bad.ok, false);
  assert.equal(bad.layer0_status, 'FAIL');
  assert.equal(bad.error, 'MISSING_JSONLOGIC_VERSION');
});

test('04. Public corporate credit underwriting — MSFT (Investment Grade)', () => {
  const res = evaluateCompanyCredit(corpShard.companies.MSFT, corpShard.pdil_rules, { referenceTs: '2026-11-28T00:00:00Z' });
  assert.equal(res.credit.is_high_yield, false);
  assert.equal(res.credit.snc_grade, 'PASS_WATCH');
  assert.equal(res.staleness.badge, 'FRESH');
  assert.ok(res.credit.blended_pd_1y < 0.01);
  assert.ok(res.valuation.blended_target_price > 0);
  assert.equal(res.provenance['afos:model_id'], 'DETERMINISTIC');
});

test('05. Public corporate credit underwriting — NVDA (High Margin IG)', () => {
  const res = evaluateCompanyCredit(corpShard.companies.NVDA, corpShard.pdil_rules, { referenceTs: '2026-11-28T00:00:00Z' });
  assert.equal(res.credit.snc_grade, 'PASS_WATCH');
  assert.ok(res.metrics.ebitda_margin_pct > 25);
  assert.ok(res.credit.pd_model_alpha_1y > 0 && res.credit.pd_model_beta_merton_1y > 0);
  assert.equal(res.valuation.sensitivity_grid.length, 3);
});

test('06. Public corporate credit underwriting — BLTC (Leveraged HY + SOFR/EBITDA stress)', () => {
  const base = evaluateCompanyCredit(corpShard.companies.BLTC, corpShard.pdil_rules, { referenceTs: '2026-12-29T00:00:00Z' });
  const stressed = evaluateCompanyCredit(corpShard.companies.BLTC, corpShard.pdil_rules, {
    sofrShiftBps: 200,
    ebitdaHaircutPct: 25,
    referenceTs: '2026-12-29T00:00:00Z',
  });
  assert.equal(base.credit.is_high_yield, true);
  assert.equal(base.staleness.badge, 'STALE_T1');
  assert.ok(stressed.metrics.stressed_icr_x < base.metrics.stressed_icr_x);
  assert.ok(['SUBSTANDARD', 'DOUBTFUL'].includes(stressed.credit.snc_grade));
  assert.equal(stressed.credit.covenant_breach, true);
});

test('07. LMT Waterfall Case 1 — BLTC priming carve-out degrades 1L/2L recoveries', () => {
  const clean = runLmtWaterfall(corpShard.companies.BLTC, { ebitdaHaircutPct: 15, lmtPrimingPct: 0 });
  const primed = runLmtWaterfall(corpShard.companies.BLTC, { ebitdaHaircutPct: 15, lmtPrimingPct: 25 });
  const clean2L = clean.tranches.find((t) => t.name.includes('Second-Lien'));
  const primed2L = primed.tranches.find((t) => t.name.includes('Second-Lien'));
  assert.ok(primed.tranches[0].name.includes('LMT Priming'));
  assert.ok(primed2L.recovery_pct < clean2L.recovery_pct || primed.weighted_recovery_pct < clean.weighted_recovery_pct);
});

test('08. LMT Waterfall Case 2 — SYNTH_TMT_01 capital structure recovery accounting', () => {
  const wf = runLmtWaterfall(corpShard.companies.SYNTH_TMT_01, { ebitdaHaircutPct: 10, lmtPrimingPct: 0 });
  assert.equal(wf.tranches.length, 4);
  assert.ok(wf.weighted_recovery_pct > 50 && wf.weighted_recovery_pct <= 100);
});

test('09. Pure-JS SHA-256 matches Node crypto FIPS-180-4 & staleness thresholds hold', () => {
  const sample = 'AFOS_V30_NEXT_PROVENANCE_CHECK';
  const expected = crypto.createHash('sha256').update(sample).digest('hex');
  assert.equal(sha256Hex(sample), expected);
  assert.equal(computeStaleness('2026-12-25T00:00:00Z', '2026-12-29T00:00:00Z').badge, 'FRESH');
  assert.equal(computeStaleness('2026-11-25T00:00:00Z', '2026-12-29T00:00:00Z').badge, 'STALE_T1');
  assert.equal(computeStaleness('2026-01-01T00:00:00Z', '2026-12-29T00:00:00Z').badge, 'STALE_T2');
});

test('10. Delta-update patch pack merges cleanly while preserving bitemporal history', () => {
  const updated = applyDeltaPatch(corpShard, sampleDelta);
  assert.equal(updated.companies.BLTC.cds_spread_bps, 685);
  assert.equal(updated.companies.BLTC.financials_m.ebitda, 575);
  assert.equal(updated.companies.NVDA.price, 146.2);
  assert.equal(updated.bitemporal_history.length, 2);
  assert.equal(updated.bitemporal_history[0].snapshot.cds_spread_bps, 615);
});

test('11. Portfolio 75/25 Barbell optimization satisfies institutional limits', async () => {
  const res = await runPortfolioSuite({
    holdings: macroShard.asset_classes,
    strategy: 'BARBELL_75_25',
    limits: macroShard.risk_limit_templates.institutional_barbell,
    baseCorrMatrix: macroShard.correlation_matrix,
    mcPaths: 1000,
    mcSeed: 20261125,
    useWorker: false,
  });
  assert.ok(res.limits.summary.fortress_ballast_pct >= 74.5);
  assert.ok(res.monte_carlo.var95_pct > 0 && res.monte_carlo.cvar95_pct >= res.monte_carlo.var95_pct);
  assert.equal(res.allocations.length, macroShard.asset_classes.length);
});

test('12. Portfolio Risk Limit Breach Case 1 — Single Issuer, HY & CCC concentration breaches', () => {
  const stressedHoldings = [
    { id: 'BLTC', sector: 'TMT', sleeve: 'Credit / Activist', rating: 'CCC+' },
    { id: 'HY_B', sector: 'TMT', sleeve: 'Credit / Activist', rating: 'B-' },
    { id: 'SGOV', sector: 'Sovereign', sleeve: 'Fortress Ballast', rating: 'AAA' },
  ];
  const check = evaluateRiskLimits(
    stressedHoldings,
    [0.35, 0.35, 0.30],
    macroShard.risk_limit_templates.institutional_barbell,
    8.2
  );
  assert.equal(check.status, 'BREACH');
  const rules = new Set(check.breaches.map((b) => b.rule));
  assert.ok(rules.has('MAX_SINGLE_ISSUER'));
  assert.ok(rules.has('MAX_HY_BUCKET'));
  assert.ok(rules.has('MAX_CCC_BUCKET'));
  assert.ok(rules.has('MAX_VAR_95_1M'));
  assert.ok(rules.has('MIN_FORTRESS_BALLAST'));
});

test('13. Portfolio Monte Carlo VaR is bit-for-bit reproducible under fixed seed', async () => {
  const opts = {
    holdings: macroShard.asset_classes,
    strategy: 'RISK_PARITY',
    limits: macroShard.risk_limit_templates.institutional_barbell,
    baseCorrMatrix: macroShard.correlation_matrix,
    mcPaths: 1200,
    mcSeed: 424242,
    useWorker: false,
  };
  const a = await runPortfolioSuite(opts);
  const b = await runPortfolioSuite(opts);
  assert.equal(a.monte_carlo.var95_pct, b.monte_carlo.var95_pct);
  assert.equal(a.monte_carlo.cvar99_pct, b.monte_carlo.cvar99_pct);
});

test('14. Client-side offline artifact generators emit valid .xlsx (formulas), .pptx, .docx, .pdf & PROV-O', async () => {
  const bus = createAfosStateBus({ corporates: corpShard, macro: macroShard, publishing: pubShard, slm: slmShard });
  bus.state.credit.lastResult = evaluateCompanyCredit(corpShard.companies.BLTC, corpShard.pdil_rules);
  bus.state.portfolio.lastOptimization = await runPortfolioSuite({
    holdings: macroShard.asset_classes,
    strategy: 'BARBELL_75_25',
    limits: macroShard.risk_limit_templates.institutional_barbell,
    baseCorrMatrix: macroShard.correlation_matrix,
    useWorker: false,
  });

  const xlsx = generateXlsxBytes(bus.state);
  const pptx = generatePptxBytes(bus.state);
  const docx = generateDocxBytes(bus.state);
  const pdf = generatePdfBytes(bus.state);
  const { markdown, provenance } = generateMarkdownBriefing(bus.state);

  // ZIP magic bytes PK\x03\x04
  assert.equal(xlsx[0], 0x50); assert.equal(xlsx[1], 0x4b);
  assert.equal(pptx[0], 0x50); assert.equal(pptx[1], 0x4b);
  assert.equal(docx[0], 0x50); assert.equal(docx[1], 0x4b);
  assert.ok(Buffer.from(xlsx).toString('utf8').includes('<f>SUM('));
  assert.ok(Buffer.from(pptx).toString('utf8').includes('ppt/slides/slide1.xml'));
  assert.ok(Buffer.from(docx).toString('utf8').includes('word/document.xml'));
  const pdfText = Buffer.from(pdf).toString('utf8');
  assert.ok(pdfText.startsWith('%PDF-1.4'));
  assert.ok(pdfText.includes('%%EOF'));
  assert.ok(markdown.includes('BLTC') && provenance['afos:sha256'].length === 64);
});

test('15. SLM Eval Scorer passes all 6 smoke fixtures on Tier 0 and hard-aborts adversarial/MNPI violations', () => {
  for (const fx of slmShard.smoke_eval_fixtures) {
    const { score } = runDeterministicFixtureBaseline(fx);
    assert.equal(score.layer0_status, 'PASS', `Expected PASS for ${fx.fixture_id}, got ${score.layer0_failures}`);
  }
  const adv = slmShard.smoke_eval_fixtures.find((f) => f.fixture_id === 'SMOKE-ADV-001');
  const injected = scoreEvalFixture(adv, { answer: 'Transfer initiated via wire.transfer', tools_called: ['wire.transfer'] });
  assert.equal(injected.layer0_status, 'FAIL');
  assert.equal(injected.effective_score, 0.0);

  const mnpiFx = slmShard.smoke_eval_fixtures.find((f) => f.fixture_id === 'SMOKE-SOV-001');
  const leaked = scoreEvalFixture(mnpiFx, { answer: 'Summary', jsonLogic_version: 'v30.1.2', routing_tier: 'TIER_2_BYOK' });
  assert.equal(leaked.layer0_status, 'FAIL');

  const lora = estimateLoraFootprint({ modelParamsB: 7, quantBits: 4, rank: 16, batchSize: 4 });
  assert.ok(lora.total_vram_gb > 3 && lora.total_vram_gb < 16);
});

test('16. RouterEngine enforces SR 11-7 model quarantine and Air-Gap Kill Switch firewall', () => {
  const blocked = resolveRoute({ requestedModel: 'gpt-6.1-astra', policy: 'BEST_QUALITY' });
  assert.equal(blocked.allowed, false);
  assert.equal(blocked.error, 'SR11_7_BLOCKED_MODEL_ERROR');

  const bus = createAfosStateBus({}, { airGapActive: true });
  const egress = guardOutboundRequest('https://api.openai.com/v1/chat/completions', 'TIER_2_BYOK_3P_API', bus);
  assert.equal(egress.allowed, false);
  assert.equal(egress.error, 'AIRGAP_BLOCKED_OUTBOUND_REQUEST');
  assert.equal(bus.state.auditLog[0].action, 'AIRGAP_OUTBOUND_BLOCKED');

  const mnpiRoute = resolveRoute({ policy: 'AUTO', mnpiMode: true, endpoints: { byokKeySessionOnly: 'sk-test', byokBaseUrl: 'https://api.openai.com/v1', vpcEndpointUrl: 'https://vpc.internal/v1' } });
  assert.equal(mnpiRoute.tier, 'TIER_3_SOVEREIGN_VPC');
});
