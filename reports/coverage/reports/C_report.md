# Citigroup Inc (C) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Financials | **SIC:** `6021` (National Commercial Banks) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$110.83` | **ADAM Target `[CALCULATED]`:** `$117.02` (`+5.6%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$147.60` (`24` analysts)
- **Target Range (Bear / Base / Bull):** `$91.28` / `$117.02` / `$145.10`
- **4-Model Credit Arbitration:** ADAM `BBB+` vs. S&P `BBB+` / Moody's `A3` (`IN_LINE_WITH_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB+` (BRP=`2`, FRP=`4`, CICRA=`3`)
- **Model B (Altman Z''):** `None` (`N/A_FINANCIAL`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `3.89σ`, 1Y EDF `55.0 bps`, Implied `BBB`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `56.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `N/A_FINANCIAL`
- **Rating Bridge:** `BBB+` → Merton `+0` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`BBB+`** (Confidence: `HIGH`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE` | WACC `6.5%` (DGS10=`5.04%`, Beta=`1.23`) | Near Growth `6.1%` | Terminal g `2.2%`
- **Method Outputs:** 10Y DCF `$109.54` | Peer Comps (`10.55x`) `$82.11` | Fwd P/E `$159.40` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$117.02` → Qual Overlay `+0.0%` → News `+0.0%` = **`$117.02`**
- **Consensus Attribution:** More conservative than Street (-20.7% vs. $147.60) due to live DGS10=5.04% WACC (6.5%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `BBB+`, Target `$117.02` (`+5.6%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `BBB+`, Target `$101.81` (`-8.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `BBB`, Target `$84.25` (`-24.0%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `BBB+`, Target `$91.28` (`-17.6%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `Nonex`, Rating `BBB+`, Target `$108.83` (`-1.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-20`, accession `0000831001-26-000011`)
- Revenue `$85,225.0M` | EBITDA `$24,201.0M` (`28.4%`) | FCF `$-74,152.0M` | Debt `$888,903.0M` | Cash `$1,172,846.0M` | Net Leverage `-11.73x`

## 6. Provenance
- Model SHA-256: `1de673f3940aca99e906e9c79e8c838173c7f0f86a205a7eeb8b2b0385e492da` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000831001.json
