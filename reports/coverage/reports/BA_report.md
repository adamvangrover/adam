# THE BOEING COMPANY (BA) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Industrials | **SIC:** `3721` (Aircraft) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$159.75` | **ADAM Target `[CALCULATED]`:** `$32.45` (`-79.7%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$229.75` (`28` analysts)
- **Target Range (Bear / Base / Bull):** `$25.31` / `$32.45` / `$40.24`
- **4-Model Credit Arbitration:** ADAM `B-` vs. S&P `BBB-` / Moody's `Baa3` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`4`, FRP=`6`, CICRA=`3`)
- **Model B (Altman Z''):** `1.88` (`GREY`, Implied `BB-`)
- **Model C (Merton / KMV):** Distance-to-Default `6.02σ`, 1Y EDF `12.0 bps`, Implied `A+`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `698.4 bps` vs. Benchmark `391.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `-1` → Qualitative `-2` → 8-K/News `+0` = **`B-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `9.14%` (DGS10=`5.04%`, Beta=`1.21`) | Near Growth `-2.93%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$0.00` | Peer Comps (`14.82x`) `$0.00` | Fwd P/E `$35.27` | Reverse-DCF Implied FCF CAGR `55.0%`
- **Target Bridge:** Quant Intrinsic `$35.27` → Qual Overlay `-8.0%` → News `+0.0%` = **`$32.45`**
- **Consensus Attribution:** More conservative than Street (-85.9% vs. $229.75) due to live DGS10=5.04% WACC (9.14%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `16.59x`, Rating `B-`, Target `$32.45` (`-79.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `17.28x`, Rating `CCC`, Target `$28.23` (`-82.3%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `20.74x`, Rating `CCC`, Target `$23.36` (`-85.4%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `18.86x`, Rating `CCC`, Target `$25.31` (`-84.2%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `20.23x`, Rating `CCC`, Target `$24.66` (`-84.6%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-01-30`, accession `0001628280-26-004357`)
- Revenue `$89,463.0M` | EBITDA `$2,012.0M` (`2.25%`) | FCF `$-1,877.0M` | Debt `$54,098.0M` | Cash `$20,714.0M` | Net Leverage `16.59x`

## 6. Provenance
- Model SHA-256: `f96f8b0e115b54555342110224bd031d778e864e52030446c281dbee4555a2cf` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000012927.json
