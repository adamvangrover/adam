# Johnson & Johnson (JNJ) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Health Care | **SIC:** `2834` (Pharmaceutical Preparations) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$258.83` | **ADAM Target `[CALCULATED]`:** `$190.29` (`-26.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$285.76` (`22` analysts)
- **Target Range (Bear / Base / Bull):** `$148.43` / `$190.29` / `$235.96`
- **4-Model Credit Arbitration:** ADAM `AAA` vs. S&P `AAA` / Moody's `Aaa` (`IN_LINE_WITH_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AAA` (BRP=`1`, FRP=`1`, CICRA=`1`)
- **Model B (Altman Z''):** `9.56` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `45.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AAA` → Merton `+0` → Altman `+0` → Cyclical `+1` → Secular `+0` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`AAA`** (Confidence: `HIGH`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.54%` (DGS10=`5.04%`, Beta=`0.6`) | Near Growth `5.75%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$185.02` | Peer Comps (`12.55x`) `$209.59` | Fwd P/E `$162.35` | Reverse-DCF Implied FCF CAGR `12.1%`
- **Target Bridge:** Quant Intrinsic `$185.65` → Qual Overlay `+2.0%` → News `+0.5%` = **`$190.29`**
- **Consensus Attribution:** More conservative than Street (-33.4% vs. $285.76) due to live DGS10=5.04% WACC (7.54%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.68x`, Rating `AAA`, Target `$190.29` (`-26.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.71x`, Rating `AAA`, Target `$165.55` (`-36.0%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.86x`, Rating `AA+`, Target `$137.01` (`-47.1%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.78x`, Rating `AAA`, Target `$148.43` (`-42.7%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `0.76x`, Rating `AAA`, Target `$163.65` (`-36.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-28` (filed `2026-02-11`, accession `0000200406-26-000016`)
- Revenue `$94,193.0M` | EBITDA `$40,084.0M` (`42.56%`) | FCF `$19,698.0M` | Debt `$44,651.0M` | Cash `$17,228.0M` | Net Leverage `0.68x`

## 6. Provenance
- Model SHA-256: `7141c1f86c07f50399293e00ef26f73baf1375340addc6bc38bd72e83d5a28ef` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000200406.json
