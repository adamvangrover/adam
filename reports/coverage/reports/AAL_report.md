# American Airlines Group Inc. (AAL) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Industrials | **SIC:** `4512` (Air Transportation, Scheduled) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$12.47` | **ADAM Target `[CALCULATED]`:** `$6.95` (`-44.3%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$15.48` (`24` analysts)
- **Target Range (Bear / Base / Bull):** `$5.42` / `$6.95` / `$8.62`
- **4-Model Credit Arbitration:** ADAM `CCC` vs. S&P `B+` / Moody's `B1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `CCC` (BRP=`6`, FRP=`6`, CICRA=`5`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `2.37σ`, 1Y EDF `210.0 bps`, Implied `BB`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `1584.0 bps` vs. Benchmark `1335.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `CCC` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `-1` → Qualitative `-1` → 8-K/News `+0` = **`CCC`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `8.76%` (DGS10=`5.04%`, Beta=`1.62`) | Near Growth `11.51%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `n/a` | Peer Comps (`9.75x`) `$7.43` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$7.43` → Qual Overlay `-6.0%` → News `-0.5%` = **`$6.95`**
- **Consensus Attribution:** More conservative than Street (-55.1% vs. $15.48) due to live DGS10=5.04% WACC (8.76%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `6.36x`, Rating `CCC`, Target `$6.95` (`-44.3%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `6.62x`, Rating `CCC-`, Target `$6.05` (`-51.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `7.95x`, Rating `CCC-`, Target `$5.00` (`-59.9%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `7.23x`, Rating `CCC-`, Target `$5.42` (`-56.5%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `7.76x`, Rating `CCC-`, Target `$5.28` (`-57.7%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-18`, accession `0000006201-26-000014`)
- Revenue `$54,633.0M` | EBITDA `$3,667.0M` (`6.71%`) | FCF `$-680.0M` | Debt `$29,321.0M` | Cash `$5,999.0M` | Net Leverage `6.36x`

## 6. Provenance
- Model SHA-256: `29b03fcccda36f61cbd7056395ba8f6d708968b899f2cc6206ee13dd2d61665d` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000006201.json
