# Ford Motor Co (F) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Autos & Mobility | **SIC:** `3711` (Motor Vehicles & Passenger Car Bodies) | **Bucket:** `B` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED_CAPTIVE_FINANCE`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$12.52` | **ADAM Target `[CALCULATED]`:** `$7.19` (`-42.6%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$15.02` (`19` analysts)
- **Target Range (Bear / Base / Bull):** `$5.61` / `$7.19` / `$8.92`
- **4-Model Credit Arbitration:** ADAM `B` vs. S&P `BBB-` / Moody's `Ba1` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BB-` (BRP=`5`, FRP=`3`, CICRA=`4`)
- **Model B (Altman Z''):** `0.47` (`DISTRESS`, Implied `B-`)
- **Model C (Merton / KMV):** Distance-to-Default `4.32σ`, 1Y EDF `38.0 bps`, Implied `BBB+`
- **Model D (Agency & FRED OAS `BAMLH0A2HYB`):** Fair Spread `552.8 bps` vs. Benchmark `393.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BB-` → Merton `+0` → Altman `-1` → Qualitative `-1` → 8-K/News `+0` = **`B`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `8.09%` (DGS10=`5.04%`, Beta=`1.1`) | Near Growth `1.91%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$46.85` | Peer Comps (`7.66x`) `$5.07` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$7.61` → Qual Overlay `-6.0%` → News `+0.5%` = **`$7.19`**
- **Consensus Attribution:** More conservative than Street (-52.1% vs. $15.02) due to live DGS10=5.04% WACC (8.09%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `1.79x`, Rating `B`, Target `$7.19` (`-42.6%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `1.87x`, Rating `B`, Target `$6.26` (`-50.0%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `2.24x`, Rating `B-`, Target `$5.18` (`-58.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `2.04x`, Rating `B`, Target `$5.61` (`-55.2%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-11`, accession `0000037996-26-000015`)
- Revenue `$187,267.0M` | EBITDA `$6,805.0M` (`3.63%`) | FCF `$12,467.0M` | Debt `$46,321.2M` | Cash `$34,107.0M` | Net Leverage `1.79x`

## 6. Provenance
- Model SHA-256: `716096c03ae37b9a3414af6f36a07f44cb1a9d4c9bf3caff274099cf682ef3ee` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000037996.json
