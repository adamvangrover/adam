# IRON MOUNTAIN INC (IRM) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Real Estate | **SIC:** `6798` (Real Estate Investment Trusts) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$115.00` | **ADAM Target `[CALCULATED]`:** `$47.51` (`-58.7%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$137.83` (`12` analysts)
- **Target Range (Bear / Base / Bull):** `$37.06` / `$47.51` / `$58.91`
- **4-Model Credit Arbitration:** ADAM `B+` vs. S&P `BB-` / Moody's `Ba3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`4`, FRP=`6`, CICRA=`3`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `5.49σ`, 1Y EDF `18.0 bps`, Implied `A`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `443.6 bps` vs. Benchmark `391.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+0` → Policy/LMT `+0` → Qualitative `+0` → 8-K/News `+0` = **`B+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.99%` (DGS10=`5.04%`, Beta=`1.07`) | Near Growth `12.04%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$14.96` | Peer Comps (`17.11x`) `$72.68` | Fwd P/E `$53.48` | Reverse-DCF Implied FCF CAGR `29.2%`
- **Target Bridge:** Quant Intrinsic `$47.04` → Qual Overlay `+0.0%` → News `+1.0%` = **`$47.51`**
- **Consensus Attribution:** More conservative than Street (-65.5% vs. $137.83) due to live DGS10=5.04% WACC (8.99%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `9.28x`, Rating `B+`, Target `$47.51` (`-58.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `9.66x`, Rating `B-`, Target `$41.33` (`-64.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `11.6x`, Rating `B-`, Target `$34.21` (`-70.3%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `10.54x`, Rating `B-`, Target `$37.06` (`-67.8%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `9.66x`, Rating `B-`, Target `$36.11` (`-68.6%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-12`, accession `0001020569-26-000013`)
- Revenue `$6,901.7M` | EBITDA `$2,188.3M` (`31.71%`) | FCF `$-931.6M` | Debt `$20,491.0M` | Cash `$188.2M` | Net Leverage `9.28x`

## 6. Provenance
- Model SHA-256: `8d9db5e55ae1e409ea5c5428cfaf03c19e1b156c3a058df916f0c3160159461c` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001020569.json
