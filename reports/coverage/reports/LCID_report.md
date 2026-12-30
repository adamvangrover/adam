# Lucid Group, Inc. (LCID) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Discretionary | **SIC:** `3711` (Motor Vehicles & Passenger Car Bodies) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$2.70` | **ADAM Target `[CALCULATED]`:** `$0.50` (`-81.5%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$4.05` (`10` analysts)
- **Target Range (Bear / Base / Bull):** `$0.39` / `$0.50` / `$0.62`
- **4-Model Credit Arbitration:** ADAM `CCC-` vs. S&P `CCC+` / Moody's `Caa1` (`CAUTIOUS_VS_AGENCY`, HITL Divergence=`False`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `CCC` (BRP=`6`, FRP=`6`, CICRA=`5`)
- **Model B (Altman Z''):** `-10.09` (`DISTRESS`, Implied `CCC+`)
- **Model C (Merton / KMV):** Distance-to-Default `-1.04σ`, 1Y EDF `3400.0 bps`, Implied `CCC-`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `2204.0 bps` vs. Benchmark `1335.0 bps` | Covenant Gate `HOLD_NEGATIVE_EBITDA`
- **Rating Bridge:** `CCC` → Merton `-2` → Altman `+0` → Cyclical `-1` → Secular `+0` → Policy/LMT `-1` → Qualitative `-2` → 8-K/News `+0` = **`CCC-`** (Confidence: `HIGH`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `11.3%` (DGS10=`5.04%`, Beta=`1.95`) | Near Growth `14.0%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `n/a` | Peer Comps (`9.22x`) `$0.50` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$0.50` → Qual Overlay `-12.0%` → News `+0.0%` = **`$0.50`**
- **Consensus Attribution:** More conservative than Street (-87.7% vs. $4.05) due to live DGS10=5.04% WACC (11.3%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `Nonex`, Rating `CCC-`, Target `$0.50` (`-81.5%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `Nonex`, Rating `CCC-`, Target `$0.43` (`-84.1%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `Nonex`, Rating `CCC-`, Target `$0.36` (`-86.7%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `Nonex`, Rating `CCC-`, Target `$0.39` (`-85.6%`)
- **SUPPLY_CHAIN_SHOCK** (Supply Chain / AI CapEx & Power Shock (High Exposure)): Net Lev `Nonex`, Rating `CCC-`, Target `$0.38` (`-85.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-24`, accession `0001628280-26-011053`)
- Revenue `$1,353.8M` | EBITDA `$-3,437.8M` (`-253.94%`) | FCF `$-3,800.1M` | Debt `$4,448.9M` | Cash `$935.5M` | Net Leverage `Nonex`

## 6. Provenance
- Model SHA-256: `dbb23061690dcc1cae33d15f66c2a30f69c4e3441d7d54601a8009bbac4a1b93` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001811210.json
