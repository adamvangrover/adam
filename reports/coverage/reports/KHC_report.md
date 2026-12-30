# Kraft Heinz Co (KHC) — Institutional Credit & Equity Research Report (v2)

> **As of:** 2026-12-30T16:30:31Z | **Sector:** Consumer Staples | **SIC:** `2030` (Canned, Frozen & Preservd Fruit, Veg & Food Specialties) | **Bucket:** `BB` | **Layer 0:** `PASS` | **Reconciliation:** `CONTESTED_RECONCILED`

## 1. Executive Summary & Governance Signals
- **Recommendation:** `OUTPERFORM` | **Live Price `[OBSERVED]`:** `$24.34` | **ADAM Target `[CALCULATED]`:** `$41.62` (`+71.0%`) | **Street Mean `[OBSERVED_CONSENSUS]`:** `$25.17` (`18` analysts)
- **Target Range (Bear / Base / Bull):** `$32.46` / `$41.62` / `$51.61`
- **4-Model Credit Arbitration:** ADAM `BB` vs. S&P `BBB` / Moody's `Baa2` (`FALLEN_ANGEL_RISK`, HITL Divergence=`True`)
- **Dislocation Signal:** `ASYMMETRIC_HY_DELEVERAGING_OPTION` — High-yield/leveraged equity offers torque if deleveraging succeeds, but credit tail risk remains elevated.

## 2. 4-Model Credit Arbitration & Rating Bridge
- **Model A (S&P 6×6 BRP×FRP):** Anchor `BBB-` (BRP=`3`, FRP=`4`, CICRA=`3`)
- **Model B (Altman Z''):** `0.02` (`DISTRESS`, Implied `B-`)
- **Model C (Merton / KMV):** Distance-to-Default `6.13σ`, 1Y EDF `12.0 bps`, Implied `A+`
- **Model D (Agency & FRED OAS `BAMLH0A1HYBB`):** Fair Spread `217.8 bps` vs. Benchmark `204.0 bps` | Covenant Gate `HOLD`
- **Rating Bridge:** `BBB-` → Merton `+0` → Altman `-1` → Cyclical `+1` → Secular `+0` → Policy/LMT `+0` → Qualitative `+1` → 8-K/News `-2` = **`BB`** (Confidence: `REVIEW_HITL`)

## 3. Multi-Method Valuation, Consensus & Target Price Bridge
- **Methodology:** `10Y_CONSENSUS_DCF_AND_FORWARD_COMPS` | WACC `7.1%` (DGS10=`5.04%`, Beta=`0.65`) | Near Growth `14.0%` | Terminal g `1.5%`
- **Method Outputs:** 10Y DCF `$88.10` | Peer Comps (`11.86x`) `$45.36` | Fwd P/E `$27.76` | Reverse-DCF Implied FCF CAGR `-4.7%`
- **Target Bridge:** Quant Intrinsic `$41.41` → Qual Overlay `+0.0%` → News `+0.5%` = **`$41.62`**
- **Consensus Attribution:** More constructive than Street (+65.4% vs. $25.17) driven by 10Y FCF compounding and peer-multiple rerating potential.

## 4. 5-Scenario Macro & Supply-Chain Credit Stress
- **BASE** (Current Live FRED Curve & Observed EBITDA): Net Lev `3.58x`, Rating `BB`, Target `$41.62` (`+71.0%`)
- **RATES_PLUS_150** (Higher-for-Longer: Rates +150 bps / WACC +150 bps): Net Lev `3.73x`, Rating `BB-`, Target `$36.21` (`+48.8%`)
- **RECESSION_SHOCK** (Recession: EBITDA -20% / HY OAS +300 bps / Mult -1.5x): Net Lev `4.47x`, Rating `BB-`, Target `$29.97` (`+23.1%`)
- **REFI_CRUNCH** (Refi Wall Crunch: EBITDA -12% / Debt Cost +250 bps): Net Lev `4.06x`, Rating `BB-`, Target `$32.46` (`+33.4%`)
- **SUPPLY_CHAIN_SHOCK** (Exogenous Supply-Chain & Tariff Shock (Low Exposure)): Net Lev `3.73x`, Rating `BB-`, Target `$38.71` (`+59.0%`)

## 5. Observed Fundamentals (SEC EDGAR XBRL, Reconciled USD Millions)
- Filing `10-K` ended `2025-12-27` (filed `2026-02-12`, accession `0001637459-26-000009`)
- Revenue `$24,942.0M` | EBITDA `$5,400.0M` (`21.65%`) | FCF `$3,661.0M` | Debt `$21,219.0M` | Cash `$1,904.0M` | Net Leverage `3.58x`

## 6. Provenance
- Model SHA-256: `5a2c931084e65975e0410dc3a6e3a3bdffbfdca8a8db2a466061766a536e0468` | EDGAR: https://data.sec.gov/api/xbrl/companyfacts/CIK0001637459.json
