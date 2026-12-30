# MORGAN STANLEY (MS) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Financials | **SIC:** `6211` (Security Brokers, Dealers & Flotation Companies) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `MARKET_PERFORM` | **Live Price `[OBSERVED]`:** `$164.83` | **ADAM Target `[CALCULATED]`:** `$157.35` (`-4.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$208.91` (`22` analysts)
- **Target Range (Bear / Base / Bull):** `$122.73` / `$157.35` / `$195.11`
- **4-Model Credit Arbitration:** ADAM `A+` vs. S&P `A-` / Moody's `A1` (`CONSTRUCTIVE_VS_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA-` (BRP=`2`, FRP=`2`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`N/A_FINANCIAL`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `4.71σ`, 1Y EDF `26.0 bps`, Implied `A-`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `48.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `N/A_FINANCIAL`
- **Rating Bridge:** `AA-` → Merton `-1` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`A+`** (Confidence: `MEDIUM`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE` | WACC `7.36%` (DGS10=`5.04%`, Beta=`1.29`) | Near Growth `6.44%` | Terminal g `2.8%`
- **Method Outputs:** 10Y DCF `$141.89` | Peer Comps (`12.5x`) `$134.84` | Fwd P/E `$195.33` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$157.35` → Qual Overlay `+0.0%` → News `+0.0%` = **`$157.35`**
- **Consensus Attribution:** More conservative than Street (-24.7% vs. $208.91) due to live DGS10=5.04% WACC (7.36%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `A+`, Target `$157.35` (`-4.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `A+`, Target `$136.89` (`-17.0%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `A`, Target `$113.29` (`-31.3%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `A+`, Target `$122.73` (`-25.5%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `Nonex`, Rating `A+`, Target `$146.34` (`-11.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-19`, accession `0000895421-26-000086`)
- Revenue `$70,645.0M` | EBITDA `$26,612.0M` (`37.67%`) | FCF `$-17,889.0M` | Debt `$388,589.0M` | Cash `$767,412.0M` | Net Leverage `-14.24x`

## 6. Provenance
- Model SHA-256: `32dcefd24a3c8f4d553c3fdb541a518bc158fe25c457d91d95cc9045cacd8c71` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000895421.json
