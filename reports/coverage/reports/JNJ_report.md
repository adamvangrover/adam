# Johnson & Johnson (JNJ) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Healthcare | **SIC:** `2834` (Pharmaceutical Preparations) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$259.80` | **ADAM Target `[CALCULATED]`:** `$189.34` (`-27.1%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$285.76` (`22` analysts)
- **Target Range (Bear / Base / Bull):** `$147.69` / `$189.34` / `$234.78`
- **4-Model Credit Arbitration:** ADAM `AAA` vs. S&P `AAA` / Moody's `Aaa` (`IN_LINE_WITH_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AAA` (BRP=`1`, FRP=`1`, CICRA=`1`)
- **Model B (Altman Z''):** `9.58` (`SAFE`, Implied `AAA`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `45.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AAA` → Merton `+0` → Altman `+0` → Qualitative `+1` → 8-K/News `+0` = **`AAA`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.54%` (DGS10=`5.04%`, Beta=`0.6`) | Near Growth `5.75%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$185.02` | Peer Comps (`12.55x`) `$209.59` | Fwd P/E `$162.29` | Reverse-DCF Implied FCF CAGR `12.2%`
- **Target Bridge:** Quant Intrinsic `$185.63` → Qual Overlay `+2.0%` → News `+0.0%` = **`$189.34`**
- **Consensus Attribution:** More conservative than Street (-33.7% vs. $285.76) due to live DGS10=5.04% WACC (7.54%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.68x`, Rating `AAA`, Target `$189.34` (`-27.1%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.71x`, Rating `AAA`, Target `$164.73` (`-36.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.86x`, Rating `AA+`, Target `$136.32` (`-47.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.78x`, Rating `AAA`, Target `$147.69` (`-43.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-28` (filed `2026-02-11`, accession `0000200406-26-000016`)
- Revenue `$94,193.0M` | EBITDA `$40,084.0M` (`42.56%`) | FCF `$19,698.0M` | Debt `$44,651.0M` | Cash `$17,228.0M` | Net Leverage `0.68x`

## 6. Provenance
- Model SHA-256: `6afa8073ea198e613fa183d76631bb761a62643771f9f987d29334ccbef9889b` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000200406.json
