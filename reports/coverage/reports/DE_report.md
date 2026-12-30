# DEERE & CO (DE) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Industrials | **SIC:** `3523` (Farm Machinery & Equipment) | **Bucket:** `IG` | **Layer 0:** `PASS` | **Reconciliation:** `RECONCILED_CAPTIVE_FINANCE`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `UNDERPERFORM` | **Live Price `[OBSERVED]`:** `$628.34` | **ADAM Target `[CALCULATED]`:** `$352.64` (`-43.9%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$704.05` (`24` analysts)
- **Target Range (Bear / Base / Bull):** `$275.06` / `$352.64` / `$437.27`
- **4-Model Credit Arbitration:** ADAM `BBB+` vs. S&P `A` / Moody's `A1` (`MODEL_DIVERGENCE_HITL`, HITL Divergence=`True`)
- **Dislocation Signal:** `ALIGNED` — Credit risk pricing and equity valuation expectations are broadly aligned.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB-` (BRP=`3`, FRP=`4`, CICRA=`3`)
- **Model B (Altman Z''):** `4.65` (`SAFE`, Implied `BBB`)
- **Model C (Merton / KMV):** Distance-to-Default `6.42σ`, 1Y EDF `8.0 bps`, Implied `AA-`
- **Model D (Agency & FRED OAS `BAMLC0A0CM`):** Fair Spread `56.2 bps` vs. Benchmark `96.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB-` → Merton `+1` → Altman `+0` → Cyclical `+0` → Secular `+1` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `+0` = **`BBB+`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `8.46%` (DGS10=`5.04%`, Beta=`0.83`) | Near Growth `-4.0%` | Terminal g `2.5%`
- **Method Outputs:** 10Y DCF `$198.91` | Peer Comps (`14.17x`) `$419.23` | Fwd P/E `$429.31` | Reverse-DCF Implied FCF CAGR `17.8%`
- **Target Bridge:** Quant Intrinsic `$349.15` → Qual Overlay `+0.0%` → News `+1.0%` = **`$352.64`**
- **Consensus Attribution:** More conservative than Street (-49.9% vs. $704.05) due to live DGS10=5.04% WACC (8.46%) and deterministic leverage/margin discipline.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `0.7x`, Rating `BBB+`, Target `$352.64` (`-43.9%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `0.73x`, Rating `BBB+`, Target `$306.80` (`-51.2%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `0.87x`, Rating `BBB`, Target `$253.90` (`-59.6%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `0.79x`, Rating `BBB+`, Target `$275.06` (`-56.2%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Moderate Exposure)): Net Lev `0.77x`, Rating `BBB+`, Target `$303.27` (`-51.7%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2026-11-01` (filed `2026-12-17`, accession `0001104659-26-138268`)
- Revenue `$47,704.0M` | EBITDA `$8,758.0M` (`18.36%`) | FCF `$4,834.0M` | Debt `$13,313.7M` | Cash `$7,211.0M` | Net Leverage `0.7x`

## 6. Provenance
- Model SHA-256: `a000a9d4505cc8c9a16dabf97a9f3616c0abe866a8599d11ee319ade983d6ecb` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0000315189.json
