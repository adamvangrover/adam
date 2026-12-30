# Blackstone Inc. (BX) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Financials | **SIC:** `6282` (Investment Advice) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$113.75` | **ADAM Target `[CALCULATED]`:** `$90.42` (`-20.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$139.13` (`23` analysts)
- **Target Range (Bear / Base / Bull):** `$70.53` / `$90.42` / `$112.12`
- **4-Model Credit Arbitration:** ADAM `AA-` vs. S&P `A+` / Moody's `A1` (`IN_LINE_WITH_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `AA-` (BRP=`2`, FRP=`2`, CICRA=`2`)
- **Model B (Altman Z''):** `None` (`N/A_FINANCIAL`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `7.11σ`, 1Y EDF `5.5 bps`, Implied `AA`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `47.5 bps` vs. Benchmark `96.0 bps` | Covenant Gate `N/A_FINANCIAL`
- **Rating Bridge:** `AA-` → Merton `+0` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`AA-`** (Confidence: `HIGH`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `FINANCIALS_EXCESS_RETURN_PB_AND_FWD_PE` | WACC `10.18%` (DGS10=`5.04%`, Beta=`1.32`) | Near Growth `9.38%` | Terminal g `3.5%`
- **Method Outputs:** 10Y DCF `$41.69` | Peer Comps (`17.38x`) `$80.39` | Fwd P/E `$146.48` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$89.52` → Qual Overlay `+0.0%` → News `+1.0%` = **`$90.42`**
- **Consensus Attribution:** More conservative than Street (-35.0% vs. $139.13) due to live DGS10=5.04% WACC (10.18%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `AA-`, Target `$90.42` (`-20.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `AA-`, Target `$78.67` (`-30.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `A+`, Target `$65.10` (`-42.8%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `AA-`, Target `$70.53` (`-38.0%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `Nonex`, Rating `AA-`, Target `$84.09` (`-26.1%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-27`, accession `0001193125-26-082531`)
- Revenue `$14,450.3M` | EBITDA `$7,269.6M` (`50.31%`) | FCF `$4,547.5M` | Debt `$13,521.9M` | Cash `$3,037.5M` | Net Leverage `1.44x`

## 6. Provenance
- Model SHA-256: `59cfdbeb34777b67677dca5890d80b4c6403ee09f7f11d0887d3c2e72286c06e` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001393818.json
