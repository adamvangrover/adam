# UnitedHealth Group Incorporated (UNH) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Healthcare | **SIC:** `6324` (Hospital & Medical Service Plans) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$353.85` | **ADAM Target `[CALCULATED]`:** `$371.24` (`+4.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$464.69` (`26` analysts)
- **Target Range (Bear / Base / Bull):** `$289.57` / `$371.24` / `$460.34`
- **4-Model Credit Arbitration:** ADAM `A-` vs. S&P `A+` / Moody's `A2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB+` (BRP=`3`, FRP=`3`, CICRA=`2`)
- **Model B (Altman Z''):** `2.44` (`GREY`, Implied `BB`)
- **Model C (Merton / KMV):** Distance-to-Default `6.69σ`, 1Y EDF `8.0 bps`, Implied `AA-`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `52.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB+` → Merton `+1` → Altman `+0` → Qualitative `+0` → 8-K/News `+0` = **`A-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `6.9%` (DGS10=`5.04%`, Beta=`0.54`) | Near Growth `5.47%` | Terminal g `3.0%`
- **Method Outputs:** 10Y DCF `$484.42` | Peer Comps (`12.22x`) `$280.69` | Fwd P/E `$332.13` | Reverse-DCF Implied FCF CAGR `0.2%`
- **Target Bridge:** Quant Intrinsic `$365.75` → Qual Overlay `+0.0%` → News `+1.5%` = **`$371.24`**
- **Consensus Attribution:** More conservative than Street (-20.1% vs. $464.69) due to live DGS10=5.04% WACC (6.9%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `2.11x`, Rating `A-`, Target `$371.24` (`+4.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `2.19x`, Rating `A-`, Target `$322.98` (`-8.7%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `2.63x`, Rating `BBB+`, Target `$267.29` (`-24.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `2.39x`, Rating `A-`, Target `$289.57` (`-18.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-03-02`, accession `0000731766-26-000062`)
- Revenue `$447,567.0M` | EBITDA `$23,325.0M` (`5.21%`) | FCF `$16,075.0M` | Debt `$77,681.0M` | Cash `$28,549.0M` | Net Leverage `2.11x`

## 6. Provenance
- Model SHA-256: `b4bbe53af4b964bbe6b245a3bc73412d79ffa8b49203007144cf7b1fc7c74785` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000731766.json
