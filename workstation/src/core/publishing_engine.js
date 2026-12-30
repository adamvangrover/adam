/**
 * Studio C — Pure Client-Side Offline Publishing & Artifact Desk.
 * Zero external CDN dependencies: generates valid binary .xlsx (with Excel formulas),
 * .pptx (4-slide executive deck), .docx (institutional credit/portfolio memo),
 * .pdf (PDF 1.4 vector/text report), Markdown, and W3C PROV-O JSON-LD directly from AFOS_STATE.
 */

import { buildProvO } from './state_bus.js';

// ---- Pure-JS CRC32 & ZIP Store Writer (valid OOXML container for .xlsx, .pptx, .docx) ----

const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[i] = c >>> 0;
}

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function buildZipBytes(files) {
  const enc = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const f of files) {
    const nameBytes = enc.encode(f.name);
    const dataBytes = typeof f.data === 'string' ? enc.encode(f.data) : new Uint8Array(f.data);
    const crc = crc32(dataBytes);

    const local = new Uint8Array(30 + nameBytes.length + dataBytes.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true); // Local file header signature
    lv.setUint16(4, 20, true);         // Version needed
    lv.setUint16(6, 0, true);          // Flags
    lv.setUint16(8, 0, true);          // Compression: store
    lv.setUint16(10, 0, true);         // Mod time
    lv.setUint16(12, 0x5421, true);    // Mod date
    lv.setUint32(14, crc, true);
    lv.setUint32(18, dataBytes.length, true);
    lv.setUint32(22, dataBytes.length, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    local.set(nameBytes, 30);
    local.set(dataBytes, 30 + nameBytes.length);
    localParts.push(local);

    const central = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(central.buffer);
    cv.setUint32(0, 0x02014b50, true); // Central directory signature
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0x5421, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, dataBytes.length, true);
    cv.setUint32(24, dataBytes.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    central.set(nameBytes, 46);
    centralParts.push(central);

    offset += local.length;
  }

  const centralSize = centralParts.reduce((s, p) => s + p.length, 0);
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, files.length, true);
  ev.setUint16(10, files.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  const totalLen = offset + centralSize + eocd.length;
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (const p of localParts) { out.set(p, pos); pos += p.length; }
  for (const p of centralParts) { out.set(p, pos); pos += p.length; }
  out.set(eocd, pos);
  return out;
}

function xmlEsc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function colLetter(idx) {
  let s = '';
  let n = idx + 1;
  while (n > 0) {
    const r = (n - 1) % 26;
    s = String.fromCharCode(65 + r) + s;
    n = Math.floor((n - 1) / 26);
  }
  return s;
}

function buildSheetXml(rows) {
  const rowXml = rows
    .map((cells, rIdx) => {
      const rNum = rIdx + 1;
      const cXml = cells
        .map((val, cIdx) => {
          const ref = `${colLetter(cIdx)}${rNum}`;
          if (val && typeof val === 'object' && val.formula) {
            return `<c r="${ref}"><f>${xmlEsc(val.formula)}</f><v>${Number(val.value ?? 0)}</v></c>`;
          }
          if (typeof val === 'number' && Number.isFinite(val)) {
            return `<c r="${ref}"><v>${val}</v></c>`;
          }
          return `<c r="${ref}" t="inlineStr"><is><t>${xmlEsc(val)}</t></is></c>`;
        })
        .join('');
      return `<row r="${rNum}">${cXml}</row>`;
    })
    .join('');
  return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>${rowXml}</sheetData></worksheet>`;
}

/**
 * Generate formula-driven .xlsx workbook from live AFOS_STATE (Credit DCF + Portfolio Allocation sheets).
 */
export function generateXlsxBytes(state) {
  const cr = state.credit?.lastResult;
  const pf = state.portfolio?.lastOptimization;

  const creditRows = [
    ['AFOS TIER 0 DETERMINISTIC CREDIT & DCF MODEL', cr ? `${cr.name} (${cr.ticker})` : 'No Obligor Loaded'],
    ['as_of_ts', cr?.as_of_ts || 'N/A', 'Staleness', cr?.staleness?.label || 'N/A', 'jsonLogic_version', cr?.credit?.jsonLogic_version || 'pdil_v30.next.2026-11-25'],
    ['Routing Tier', 'TIER_0_OFFLINE_DETERMINISTIC', 'Model ID', 'DETERMINISTIC', 'SHA-256', cr?.provenance?.['afos:sha256']?.slice(0, 16) || 'N/A'],
    [],
    ['Metric', 'Value', 'Unit / Note'],
    ['Implied S&P Rating', cr?.credit?.implied_sp_rating || 'N/A', `Moody's: ${cr?.credit?.implied_moodys_rating || 'N/A'}`],
    ['SNC Grade (PDIL)', cr?.credit?.snc_grade || 'N/A', 'pdil_v30.next.2026-11-25'],
    ['Blended 1Y PD', cr?.credit?.blended_pd_1y ?? 0, 'Dual Alpha Scorecard + Beta Merton'],
    ['Net Leverage', cr?.metrics?.net_leverage_x ?? 0, 'x EBITDA'],
    ['Stressed ICR', cr?.metrics?.stressed_icr_x ?? 0, 'x Interest'],
    ['Current Price', cr?.valuation?.current_price ?? 0, 'USD'],
    ['DCF Target Price', cr?.valuation?.dcf_target_price ?? 0, 'USD (60% weight)'],
    ['Comps Target Price', cr?.valuation?.comps_target_price ?? 0, 'USD (40% weight)'],
    ['Blended Target Price', { formula: 'B12*0.6+B13*0.4', value: cr?.valuation?.blended_target_price ?? 0 }, 'Formula-driven'],
    ['Implied Upside %', { formula: '(B14-B11)/B11*100', value: cr?.valuation?.blended_upside_pct ?? 0 }, 'Formula-driven'],
    [],
    ['5-Year DCF Schedule', 'Projected FCF ($M)', 'PV of FCF ($M)'],
  ];

  const fcfList = cr?.valuation?.projected_fcf || [];
  fcfList.forEach((f) => creditRows.push([`Year ${f.year}`, f.fcf, f.pv]));
  if (fcfList.length) {
    const start = 18;
    const end = 17 + fcfList.length;
    creditRows.push([
      'Total 5Y FCF / PV',
      { formula: `SUM(B${start}:B${end})`, value: fcfList.reduce((s, x) => s + x.fcf, 0) },
      { formula: `SUM(C${start}:C${end})`, value: fcfList.reduce((s, x) => s + x.pv, 0) },
    ]);
  }

  const portRows = [
    ['AFOS PORTFOLIO ALLOCATION & RISK LIMITS', pf?.strategy || 'N/A'],
    ['Total Capital ($)', pf?.total_capital_usd || 0, '1M 95% VaR (%)', pf?.monte_carlo?.var95_pct || 0, 'Limit Status', pf?.limits?.status || 'N/A'],
    [],
    ['Asset ID', 'Sleeve', 'Rating', 'Weight (%)', 'Notional ($)', 'Exp Return (%)', 'Vol (%)'],
  ];
  const allocs = pf?.allocations || [];
  allocs.forEach((a) => portRows.push([a.id, a.sleeve, a.rating, a.weight_pct, a.notional_usd, a.expected_return_pct, a.vol_pct]));
  if (allocs.length) {
    const start = 5;
    const end = 4 + allocs.length;
    portRows.push([
      'TOTAL',
      '',
      '',
      { formula: `SUM(D${start}:D${end})`, value: allocs.reduce((s, x) => s + x.weight_pct, 0) },
      { formula: `SUM(E${start}:E${end})`, value: allocs.reduce((s, x) => s + x.notional_usd, 0) },
      { formula: `AVERAGE(F${start}:F${end})`, value: pf?.metrics?.expected_return_pct || 0 },
      { formula: `AVERAGE(G${start}:G${end})`, value: pf?.metrics?.volatility_pct || 0 },
    ]);
  }

  const files = [
    {
      name: '[Content_Types].xml',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>`,
    },
    {
      name: '_rels/.rels',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>`,
    },
    {
      name: 'xl/workbook.xml',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Credit_DCF" sheetId="1" r:id="rId1"/>
    <sheet name="Portfolio_Risk" sheetId="2" r:id="rId2"/>
  </sheets>
</workbook>`,
    },
    {
      name: 'xl/_rels/workbook.xml.rels',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
</Relationships>`,
    },
    { name: 'xl/worksheets/sheet1.xml', data: buildSheetXml(creditRows) },
    { name: 'xl/worksheets/sheet2.xml', data: buildSheetXml(portRows) },
  ];

  return buildZipBytes(files);
}

/**
 * Generate a valid OOXML .docx institutional credit & portfolio memo directly from AFOS_STATE.
 */
export function generateDocxBytes(state) {
  const cr = state.credit?.lastResult;
  const pf = state.portfolio?.lastOptimization;
  const title = state.publishing?.title || 'AFOS Institutional Briefing';
  const thesis = state.publishing?.customThesis || 'Deterministic Tier 0 underwriting and Fortress & Hunt portfolio positioning generated offline.';

  const paragraphs = [
    { text: title, bold: true, size: 32 },
    { text: `Author: ${state.publishing?.author || 'AFOS Desk'} | Generated: ${new Date().toISOString()} | Air-Gap: ${state.governance?.airGapActive ? 'ACTIVE' : 'OFF'}`, bold: false, size: 18 },
    { text: '1. Executive Summary', bold: true, size: 24 },
    { text: thesis, bold: false, size: 20 },
    { text: '2. Credit Underwriting & Valuation (Studio A)', bold: true, size: 24 },
    {
      text: cr
        ? `${cr.name} (${cr.ticker}) | Implied S&P: ${cr.credit.implied_sp_rating} | SNC Grade: ${cr.credit.snc_grade} | Blended 1Y PD: ${(cr.credit.blended_pd_1y * 100).toFixed(2)}% | Target Price: $${cr.valuation.blended_target_price} (${cr.valuation.blended_upside_pct >= 0 ? '+' : ''}${cr.valuation.blended_upside_pct}%) | Fulcrum: ${cr.waterfall.fulcrum_tranche} | Staleness: ${cr.staleness.label} (as_of: ${cr.as_of_ts})`
        : 'No obligor currently evaluated in Studio A.',
      bold: false,
      size: 20,
    },
    { text: '3. Portfolio Allocation & Risk Limits (Studio B)', bold: true, size: 24 },
    {
      text: pf
        ? `Strategy: ${pf.strategy} | Capital: $${pf.total_capital_usd.toLocaleString()} | Exp Return: ${pf.metrics.expected_return_pct}% | Vol: ${pf.metrics.volatility_pct}% | Sharpe: ${pf.metrics.sharpe_ratio} | 1M 95% VaR: ${pf.monte_carlo.var95_pct}% | CVaR: ${pf.monte_carlo.cvar95_pct}% | Limit Status: ${pf.limits.status} (${pf.limits.breach_count} breaches)`
        : 'No portfolio optimization currently executed in Studio B.',
      bold: false,
      size: 20,
    },
    { text: '4. W3C PROV-O Governance & Audit Attestation', bold: true, size: 24 },
    {
      text: `jsonLogic_version: ${cr?.credit?.jsonLogic_version || 'pdil_v30.next.2026-11-25'} | Credit SHA-256: ${cr?.provenance?.['afos:sha256'] || 'N/A'} | Portfolio SHA-256: ${pf?.provenance?.['afos:sha256'] || 'N/A'}`,
      bold: false,
      size: 16,
    },
  ];

  const bodyXml = paragraphs
    .map(
      (p) =>
        `<w:p><w:r><w:rPr>${p.bold ? '<w:b/>' : ''}<w:sz w:val="${p.size}"/></w:rPr><w:t xml:space="preserve">${xmlEsc(p.text)}</w:t></w:r></w:p>`
    )
    .join('');

  const files = [
    {
      name: '[Content_Types].xml',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>`,
    },
    {
      name: '_rels/.rels',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>`,
    },
    {
      name: 'word/document.xml',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>${bodyXml}<w:sectPr/></w:body></w:document>`,
    },
  ];

  return buildZipBytes(files);
}

function buildPptxSlideXml(heading, lines) {
  const paras = lines
    .map(
      (l) =>
        `<a:p><a:r><a:rPr lang="en-US" sz="1600"/><a:t>${xmlEsc(l)}</a:t></a:r></a:p>`
    )
    .join('');
  return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr/>
    <p:sp>
      <p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
      <p:spPr><a:xfrm><a:off x="457200" y="365760"/><a:ext cx="8229600" cy="914400"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
      <p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="2800" b="1"/><a:t>${xmlEsc(heading)}</a:t></a:r></a:p></p:txBody>
    </p:sp>
    <p:sp>
      <p:nvSpPr><p:cNvPr id="3" name="Body"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
      <p:spPr><a:xfrm><a:off x="457200" y="1371600"/><a:ext cx="8229600" cy="4800000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
      <p:txBody><a:bodyPr/><a:lstStyle/>${paras}</p:txBody>
    </p:sp>
  </p:spTree></p:cSld>
</p:sld>`;
}

/**
 * Generate a valid OOXML .pptx 4-slide Executive IC Deck directly from AFOS_STATE.
 */
export function generatePptxBytes(state) {
  const cr = state.credit?.lastResult;
  const pf = state.portfolio?.lastOptimization;
  const slides = [
    {
      title: state.publishing?.title || 'AFOS Executive IC Deck',
      lines: [
        `Author: ${state.publishing?.author || 'AFOS Desk'}`,
        `Routing Tier: TIER_0_OFFLINE_DETERMINISTIC | Air-Gap: ${state.governance?.airGapActive ? 'ON' : 'OFF'}`,
        `PDIL Version: ${cr?.credit?.jsonLogic_version || 'pdil_v30.next.2026-11-25'}`,
        state.publishing?.customThesis || 'Generated offline from canonical AFOS_STATE bus.',
      ],
    },
    {
      title: cr ? `Credit & Valuation: ${cr.name} (${cr.ticker})` : 'Credit & Valuation Summary',
      lines: cr
        ? [
            `Implied S&P: ${cr.credit.implied_sp_rating} (Moody's ${cr.credit.implied_moodys_rating}) | SNC Grade: ${cr.credit.snc_grade}`,
            `Dual Obligor PD (1Y): Alpha ${(cr.credit.pd_model_alpha_1y * 100).toFixed(2)}% | Merton ${(cr.credit.pd_model_beta_merton_1y * 100).toFixed(2)}% | Blended ${(cr.credit.blended_pd_1y * 100).toFixed(2)}%`,
            `Net Leverage: ${cr.metrics.net_leverage_x}x | Stressed ICR: ${cr.metrics.stressed_icr_x}x | Breach: ${cr.credit.covenant_breach ? 'YES' : 'NO'}`,
            `Target Price: $${cr.valuation.blended_target_price} vs $${cr.valuation.current_price} (${cr.valuation.blended_upside_pct}%)`,
            `LMT Fulcrum: ${cr.waterfall.fulcrum_tranche} | Weighted Recovery: ${cr.waterfall.weighted_recovery_pct}%`,
            `Data As-Of: ${cr.as_of_ts} [${cr.staleness.label}]`,
          ]
        : ['Run Studio A to populate live credit underwriting metrics.'],
    },
    {
      title: pf ? `Portfolio Risk & Barbell: ${pf.strategy}` : 'Portfolio Risk & Allocation',
      lines: pf
        ? [
            `Total Capital: $${pf.total_capital_usd.toLocaleString()} | Sharpe: ${pf.metrics.sharpe_ratio}`,
            `Expected Return: ${pf.metrics.expected_return_pct}% | Annualized Vol: ${pf.metrics.volatility_pct}%`,
            `Monte Carlo (${pf.monte_carlo.paths} paths): 1M 95% VaR ${pf.monte_carlo.var95_pct}% ($${pf.metrics.var95_1m_usd.toLocaleString()}) | CVaR ${pf.monte_carlo.cvar95_pct}%`,
            `Risk Limit Status: ${pf.limits.status} (${pf.limits.breach_count} breaches) | Fortress Ballast: ${pf.limits.summary.fortress_ballast_pct}%`,
            ...pf.allocations.slice(0, 4).map((a) => `  • ${a.id} (${a.sleeve}): ${a.weight_pct}% ($${a.notional_usd.toLocaleString()})`),
          ]
        : ['Run Studio B to populate live portfolio optimization and VaR.'],
    },
    {
      title: 'Governance, Staleness & W3C PROV-O Attestation',
      lines: [
        `Credit Digest (SHA-256): ${cr?.provenance?.['afos:sha256'] || 'N/A'}`,
        `Portfolio Digest (SHA-256): ${pf?.provenance?.['afos:sha256'] || 'N/A'}`,
        `SLM Traces Exported: ${state.slm?.traces?.length || 0}`,
        `Audit Log Events Recorded: ${state.auditLog?.length || 0}`,
        'Doctrine: Safety Over Reward — Deterministic PDIL rules gate all material financial outputs.',
      ],
    },
  ];

  const slideOverrides = slides
    .map((_, i) => `<Override PartName="/ppt/slides/slide${i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>`)
    .join('\n  ');
  const sldIdList = slides.map((_, i) => `<p:sldId id="${256 + i}" r:id="rId${i + 1}"/>`).join('');
  const presRels = slides
    .map((_, i) => `<Relationship Id="rId${i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide${i + 1}.xml"/>`)
    .join('\n  ');

  const files = [
    {
      name: '[Content_Types].xml',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  ${slideOverrides}
</Types>`,
    },
    {
      name: '_rels/.rels',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>`,
    },
    {
      name: 'ppt/presentation.xml',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldIdLst>${sldIdList}</p:sldIdLst>
  <p:sldSz cx="9144000" cy="6858000" type="screen4x3"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>`,
    },
    {
      name: 'ppt/_rels/presentation.xml.rels',
      data: `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  ${presRels}
</Relationships>`,
    },
    ...slides.map((s, i) => ({
      name: `ppt/slides/slide${i + 1}.xml`,
      data: buildPptxSlideXml(s.title, s.lines),
    })),
  ];

  return buildZipBytes(files);
}

/**
 * Pure-JS valid PDF 1.4 generator (Helvetica standard Type1 font, zero external deps).
 */
export function generatePdfBytes(state) {
  const cr = state.credit?.lastResult;
  const pf = state.portfolio?.lastOptimization;
  const lines = [
    state.publishing?.title || 'AFOS Institutional Credit & Portfolio Briefing',
    `Generated: ${new Date().toISOString()} | Routing: TIER_0_OFFLINE_DETERMINISTIC`,
    '--------------------------------------------------------------------------',
    '1. CREDIT UNDERWRITING & VALUATION (STUDIO A)',
    cr
      ? `Obligor: ${cr.name} (${cr.ticker}) | S&P: ${cr.credit.implied_sp_rating} | SNC: ${cr.credit.snc_grade}`
      : 'No obligor evaluated.',
    cr
      ? `Net Lev: ${cr.metrics.net_leverage_x}x | ICR: ${cr.metrics.stressed_icr_x}x | 1Y PD: ${(cr.credit.blended_pd_1y * 100).toFixed(2)}% | Target: $${cr.valuation.blended_target_price} (${cr.valuation.blended_upside_pct}%)`
      : '',
    cr ? `Fulcrum: ${cr.waterfall.fulcrum_tranche} | Staleness: ${cr.staleness.label} | as_of: ${cr.as_of_ts}` : '',
    '--------------------------------------------------------------------------',
    '2. PORTFOLIO ALLOCATION & MONTE CARLO VAR (STUDIO B)',
    pf
      ? `Strategy: ${pf.strategy} | Capital: $${pf.total_capital_usd.toLocaleString()} | Sharpe: ${pf.metrics.sharpe_ratio}`
      : 'No portfolio run.',
    pf
      ? `Exp Ret: ${pf.metrics.expected_return_pct}% | Vol: ${pf.metrics.volatility_pct}% | 1M 95% VaR: ${pf.monte_carlo.var95_pct}% | Limit Status: ${pf.limits.status}`
      : '',
    '--------------------------------------------------------------------------',
    '3. W3C PROV-O ATTESTATION',
    `jsonLogic_version: ${cr?.credit?.jsonLogic_version || 'pdil_v30.next.2026-11-25'}`,
    `Credit SHA-256: ${cr?.provenance?.['afos:sha256'] || 'N/A'}`,
    `Portfolio SHA-256: ${pf?.provenance?.['afos:sha256'] || 'N/A'}`,
  ].filter(Boolean);

  const pdfEsc = (s) => String(s).replace(/[^\x20-\x7e]/g, ' ').replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)');
  let y = 750;
  const streamLines = ['BT', '/F1 11 Tf'];
  lines.forEach((l, idx) => {
    const size = idx === 0 ? 15 : 10;
    streamLines.push(`/F1 ${size} Tf`);
    streamLines.push(`1 0 0 1 48 ${y} Tm (${pdfEsc(l.slice(0, 95))}) Tj`);
    y -= idx === 0 ? 24 : 18;
  });
  streamLines.push('ET');
  const streamStr = streamLines.join('\n');

  const objs = [
    '1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n',
    '2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n',
    '3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n',
    '4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n',
    `5 0 obj\n<< /Length ${streamStr.length} >>\nstream\n${streamStr}\nendstream\nendobj\n`,
  ];

  let body = '%PDF-1.4\n';
  const offsets = [0];
  for (const o of objs) {
    offsets.push(body.length);
    body += o;
  }
  const xrefPos = body.length;
  body += `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n`;
  for (let i = 1; i <= objs.length; i++) {
    body += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`;
  }
  body += `trailer\n<< /Size ${objs.length + 1} /Root 1 0 R >>\nstartxref\n${xrefPos}\n%%EOF\n`;
  return new TextEncoder().encode(body);
}

/**
 * Generate structured Markdown + W3C PROV-O JSON-LD briefing from live AFOS_STATE.
 */
export function generateMarkdownBriefing(state) {
  const cr = state.credit?.lastResult;
  const pf = state.portfolio?.lastOptimization;
  const templateId = state.publishing?.selectedTemplate || 'credit_ic_memo';

  const md = [
    `# ${state.publishing?.title || 'AFOS Institutional Briefing'}`,
    '',
    `> **Template:** \`${templateId}\` | **Author:** ${state.publishing?.author || 'AFOS Desk'} | **Air-Gap:** \`${state.governance?.airGapActive ? 'ACTIVE' : 'OFF'}\` | **Routing:** \`TIER_0_OFFLINE_DETERMINISTIC\``,
    '',
    '## Executive Thesis',
    state.publishing?.customThesis || 'Deterministic offline synthesis grounded in verified repo shards and PDIL rules.',
    '',
    '## Studio A — Credit Underwriting & Valuation',
    cr
      ? [
          `- **Obligor:** ${cr.name} (\`${cr.ticker}\`) — *${cr.sector}*`,
          `- **Data Stamp:** \`as_of_ts=${cr.as_of_ts}\` | **Staleness:** \`${cr.staleness.label}\``,
          `- **Rating & PDIL:** Implied S&P **${cr.credit.implied_sp_rating}** / Moody's **${cr.credit.implied_moodys_rating}** | SNC Grade: **${cr.credit.snc_grade}** (\`${cr.credit.jsonLogic_version}\`)`,
          `- **Dual Obligor PD (1Y):** Alpha ${(cr.credit.pd_model_alpha_1y * 100).toFixed(2)}% | Merton ${(cr.credit.pd_model_beta_merton_1y * 100).toFixed(2)}% | Blended **${(cr.credit.blended_pd_1y * 100).toFixed(2)}%**`,
          `- **Target Price:** **$${cr.valuation.blended_target_price}** vs $${cr.valuation.current_price} (${cr.valuation.blended_upside_pct >= 0 ? '+' : ''}${cr.valuation.blended_upside_pct}%) | DCF $${cr.valuation.dcf_target_price} / Comps $${cr.valuation.comps_target_price}`,
          `- **LMT Waterfall Fulcrum:** ${cr.waterfall.fulcrum_tranche} (Weighted Recovery: ${cr.waterfall.weighted_recovery_pct}%)`,
        ].join('\n')
      : '_No credit analysis loaded._',
    '',
    '## Studio B — Portfolio Allocation & Risk Limits',
    pf
      ? [
          `- **Strategy:** \`${pf.strategy}\` | **Capital:** $${pf.total_capital_usd.toLocaleString()}`,
          `- **Return / Vol / Sharpe:** ${pf.metrics.expected_return_pct}% / ${pf.metrics.volatility_pct}% / **${pf.metrics.sharpe_ratio}**`,
          `- **Monte Carlo (${pf.monte_carlo.paths} paths):** 1M 95% VaR **${pf.monte_carlo.var95_pct}%** ($${pf.metrics.var95_1m_usd.toLocaleString()}) | CVaR **${pf.monte_carlo.cvar95_pct}%**`,
          `- **Risk Limits:** **${pf.limits.status}** (${pf.limits.breach_count} breaches) | Fortress Ballast: ${pf.limits.summary.fortress_ballast_pct}%`,
        ].join('\n')
      : '_No portfolio run loaded._',
    '',
    '## W3C PROV-O Attestation',
    `- Credit SHA-256: \`${cr?.provenance?.['afos:sha256'] || 'N/A'}\``,
    `- Portfolio SHA-256: \`${pf?.provenance?.['afos:sha256'] || 'N/A'}\``,
  ].join('\n');

  const provenance = buildProvO({
    artifactType: `briefing_${templateId}`,
    asOfTs: cr?.as_of_ts || pf?.as_of_ts || new Date().toISOString(),
    dataSource: 'AFOS_STATE (credit + portfolio)',
    routingTier: 'TIER_0_OFFLINE_DETERMINISTIC',
    modelId: 'DETERMINISTIC',
    payload: { templateId, md },
    airGapActive: Boolean(state.governance?.airGapActive),
    mnpiMode: Boolean(state.governance?.mnpiMode),
  });

  return { markdown: md, provenance };
}
