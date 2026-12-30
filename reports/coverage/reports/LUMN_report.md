# LUMEN TECHNOLOGIES, INC. (LUMN) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T11:54:24Z | **Sector:** Telecom & Media | **SIC:** `4813` (Telephone Communications (No Radiotelephone)) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$5.12` | **ADAM Target `[CALCULATED]`:** `$1.91` (`-62.7%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$5.92` (`9` analysts)
- **Target Range (Bear / Base / Bull):** `$1.49` / `$1.91` / `$2.37`
- **4-Model Credit Arbitration:** ADAM `CCC-` vs. S&P `CCC+` / Moody's `Caa1` (`CAUTIOUS_VS_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `B` (BRP=`4`, FRP=`6`, CICRA=`4`)
- **Model B (Altman Z''):** `None` (`INSUFFICIENT_DATA`, Implied `None`)
- **Model C (Merton / KMV):** Distance-to-Default `1.25σ`, 1Y EDF `720.0 bps`, Implied `B`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `2204.0 bps` vs. Benchmark `1339.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `B` → Merton `-2` → Altman `+0` → Qualitative `-2` → 8-K/News `-2` = **`CCC-`**

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `11.24%` (DGS10=`5.04%`, Beta=`1.83`) | Near Growth `-4.0%` | Terminal g `0.5%`
- **Method Outputs:** 10Y DCF `$0.00` | Peer Comps (`6.73x`) `$2.10` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$2.10` → Qual Overlay `-10.0%` → News `+1.0%` = **`$1.91`**
- **Consensus Attribution:** More conservative than Street (-67.7% vs. $5.92) due to live DGS10=5.04% WACC (11.24%) and deterministic leverage/margin discipline.

## 4. 4-Scenario Macro & Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `6.31x`, Rating `CCC-`, Target `$1.91` (`-62.7%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `6.57x`, Rating `CCC-`, Target `$1.66` (`-67.6%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `7.88x`, Rating `CCC-`, Target `$1.38` (`-73.0%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `7.17x`, Rating `CCC-`, Target `$1.49` (`-70.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-20`, accession `0000018926-26-000014`)
- Revenue `$11,331.0M` | EBITDA `$1,937.0M` (`17.09%`) | FCF `$371.0M` | Debt `$13,193.0M` | Cash `$978.0M` | Net Leverage `6.31x`

## 6. Provenance
- Model SHA-256: `11ee4f106dff9ef2dc33af0910ab98a0d22c14d3a8648776ce3d9c8c3f0158bd` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000018926.json
