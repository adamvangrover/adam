# ELI LILLY AND COMPANY (LLY) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Healthcare | **SIC:** `2834` (Pharmaceutical Preparations) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$1350.39` | **ADAM Target `[CALCULATED]`:** `$1280.23` (`-5.2%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$1,531.43` (`30` analysts)
- **Target Range (Bear / Base / Bull):** `$998.58` / `$1280.23` / `$1587.49`
- **4-Model Credit Arbitration:** ADAM `AAA` vs. S&P `A+` / Moody's `A1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA+` (BRP=`1`, FRP=`2`, CICRA=`1`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `10.0σ`, 1Y EDF `2.0 bps`, Implied `AAA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `45.7 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `AA+` → Merton `+0` → Altman `+0` → Qualitative `+1` → 8-K/News `+0` = **`AAA`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.07%` (DGS10=`5.04%`, Beta=`0.7`) | Near Growth `24.0%` | Terminal g `3.5%`
- **Method Outputs:** 10Y DCF `$1,126.39` | Peer Comps (`19.7x`) `$1,212.26` | Fwd P/E `$1,152.90` | Reverse-DCF Implied FCF CAGR `27.8%`
- **Target Bridge:** Quant Intrinsic `$1163.85` → Qual Overlay `+10.0%` → News `+0.0%` = **`$1280.23`**
- **Consensus Attribution:** More conservative than Street (-16.4% vs. $1531.43) due to live DGS10=5.04% WACC (8.07%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.81x`, Rating `AAA`, Target `$1280.23` (`-5.2%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.84x`, Rating `AAA`, Target `$1113.80` (`-17.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `1.01x`, Rating `AA+`, Target `$921.77` (`-31.7%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.92x`, Rating `AAA`, Target `$998.58` (`-26.1%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-12`, accession `0000059478-26-000013`)
- Revenue `$65,179.0M` | EBITDA `$46,489.0M` (`71.33%`) | FCF `$16,813.0M` | Debt `$42,503.0M` | Cash `$5,006.6M` | Net Leverage `0.81x`

## 6. Provenance
- Model SHA-256: `5e8a8a907f73895726c98cd123bcc6f6aa5af3e3a8c9eb13581cdaa7d1437f85` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000059478.json
