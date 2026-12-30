# Transocean Ltd. (RIG) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Energy | **SIC:** `1381` (Drilling Oil & Gas Wells) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$4.64` | **ADAM Target `[CALCULATED]`:** `$2.03` (`-56.2%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$6.51` (`14` analysts)
- **Target Range (Bear / Base / Bull):** `$1.58` / `$2.03` / `$2.52`
- **4-Model Credit Arbitration:** ADAM `B-` vs. S&P `B-` / Moody's `B3` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B-` (BRP=`6`, FRP=`4`, CICRA=`5`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `3.55σ`, 1Y EDF `55.0 bps`, Implied `BBB`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `698.4 bps` vs. Benchmark `391.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B-` → Merton `+1` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `+0` → Qualitative `-1` → 8-K/News `+0` = **`B-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `9.44%` (DGS10=`5.04%`, Beta=`1.14`) | Near Growth `3.29%` | Terminal g `1.0%`
- **Method Outputs:** 10Y DCF `$1.82` | Peer Comps (`6.59x`) `$2.54` | Fwd P/E `$2.12` | Reverse-DCF Implied FCF CAGR `15.1%`
- **Target Bridge:** Quant Intrinsic `$2.16` → Qual Overlay `-6.0%` → News `+0.0%` = **`$2.03`**
- **Consensus Attribution:** More conservative than Street (-68.8% vs. $6.51) due to live DGS10=5.04% WACC (9.44%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `3.0x`, Rating `B-`, Target `$2.03` (`-56.2%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `3.12x`, Rating `B-`, Target `$1.77` (`-61.9%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `3.75x`, Rating `CCC+`, Target `$1.46` (`-68.5%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `3.41x`, Rating `B-`, Target `$1.58` (`-65.9%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `3.65x`, Rating `CCC+`, Target `$1.54` (`-66.8%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-23`, accession `0001451505-26-000018`)
- Revenue `$3,965.0M` | EBITDA `$1,458.0M` (`36.77%`) | FCF `$626.0M` | Debt `$5,018.0M` | Cash `$649.0M` | Net Leverage `3.0x`

## 6. Provenance
- Model SHA-256: `1ea1caa6aebc4b596f731ac72109feeb632a61008211970ef665c0eec5c96799` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001451505.json
