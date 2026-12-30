# SL GREEN REALTY CORP (SLG) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Real Estate | **SIC:** `6798` (Real Estate Investment Trusts) | **Bucket:** `CCC` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$51.84` | **ADAM Target `[CALCULATED]`:** `$5.08` (`-90.2%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$54.71` (`17` analysts)
- **Target Range (Bear / Base / Bull):** `$3.96` / `$5.08` / `$6.30`
- **4-Model Credit Arbitration:** ADAM `CCC-` vs. S&P `BB` / Moody's `Ba2` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `EQUITY_EUPHORIA_VS_CREDIT_STRESS` — Equity prices rich growth / Buy consensus while credit metrics, Altman, or Merton DD flash stress.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `CCC` (BRP=`6`, FRP=`6`, CICRA=`5`)
- **Model B (Altman Z''):** `0.65` (`DISTRESS`, Implied `B`)
- **Model C (Merton / KMV):** Distance-to-Default `3.62σ`, 1Y EDF `55.0 bps`, Implied `BBB`
- **Model D (Agency & FRED OAS `BAMLH0A3HYC`):** Fair Spread `2204.0 bps` vs. Benchmark `1335.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `CCC` → Merton `+0` → Altman `+0` → Cyclical `-1` → Secular `-1` → Policy/LMT `+0` → Qualitative `-2` → 8-K/News `+0` = **`CCC-`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `DISTRESSED_EV_RECOVERY_WATERFALL` | WACC `9.04%` (DGS10=`5.04%`, Beta=`1.22`) | Near Growth `14.0%` | Terminal g `1.2%`
- **Method Outputs:** 10Y DCF `$0.00` | Peer Comps (`15.81x`) `$5.58` | Fwd P/E `n/a` | Reverse-DCF Implied FCF CAGR `n/a`
- **Target Bridge:** Quant Intrinsic `$5.58` → Qual Overlay `-10.0%` → News `+1.0%` = **`$5.08`**
- **Consensus Attribution:** More conservative than Street (-90.7% vs. $54.71) due to live DGS10=5.04% WACC (9.04%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `15.32x`, Rating `CCC-`, Target `$5.08` (`-90.2%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `15.96x`, Rating `CCC-`, Target `$4.42` (`-91.5%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `19.15x`, Rating `CCC-`, Target `$3.66` (`-92.9%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `17.41x`, Rating `CCC-`, Target `$3.96` (`-92.4%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `15.96x`, Rating `CCC-`, Target `$4.72` (`-90.9%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-31` (filed `2026-02-17`, accession `0001628280-26-008669`)
- Revenue `$1,003.0M` | EBITDA `$406.2M` (`40.5%`) | FCF `$82.9M` | Debt `$6,366.7M` | Cash `$143.9M` | Net Leverage `15.32x`

## 6. Provenance
- Model SHA-256: `1c15c96dd5099445ff7b0fb87933ad40bc9990109c267c27350a797ce518fdbe` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001040971.json
