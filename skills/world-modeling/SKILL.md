---
name: world-modeling
description: Multi-factor global macro world modeling, state vector tracking, cross-asset transmission mechanisms, scenario simulation, and regime shift classification. Use when modeling macroeconomic state transitions, systemic liquidity plumbing, yield curve dynamics, or cross-asset feedback loops.
---
# World Modeling & Macro State Engine

Institutional framework for state-space macroeconomic simulation, cross-asset transmission modeling, and regime classification under Federal Reserve SR 11-7 and Basel standards.

## Summary

The World Modeling & Macro State Engine maintains a bitemporal state vector of the global macro-financial environment. It models how exogenous shocks propagate across sovereign rates, credit spreads, equity valuations, commodities, and systemic liquidity plumbing, translating high-dimensional market telemetry into actionable risk regimes.

## When to Use

- Simulating sovereign yield curve evolutions (2Y, 10Y, 30Y) and term premium expansions.
- Modeling cross-asset contagion across rates, credit (IG/HY OAS), equities, and FX.
- Tracking central bank policy shifts, SOFR paths, and monetary liquidity drains (TGA rebuilds, reverse repo, bank reserves).
- Classifying macro regimes (Expansion, Slowdown, Stagflation, Contraction, Liquidity Crunch).
- Generating multi-horizon adversarial shock scenarios for corporate credit stress testing.

## Core Steps

### 1. Ingress and Reality Anchoring
Anchor the model to empirical, verified market observations:
- Sovereign Rates: 2-Year, 10-Year, 30-Year Constant Maturity yields, and 2Y/10Y curve slope.
- Benchmark Funding: Effective Federal Funds Rate (EFFR), Secured Overnight Financing Rate (SOFR).
- Volatility Indices: CBOE Equity Volatility (VIX), ICE BofA Rates Volatility (MOVE).
- Credit Spreads: ICE BofA US Corporate Investment Grade OAS, ICE BofA US High Yield OAS.
- Liquidity Plumbing: Treasury General Account (TGA) level, Fed balance sheet runoff velocity.

Tag every observation with its epistemic status: `[VERIFIED]` for primary feeds (FRED, NY Fed) and `[MODEL_EST]` for synthetic proxies.

### 2. State-Space Vector Formulation
Formulate the systemic state vector $X_t \in \mathbb{R}^k$:
$$X_t = \begin{bmatrix} r_{\text{2Y}, t} & r_{\text{10Y}, t} & \text{OAS}_{\text{HY}, t} & \sigma_{\text{VIX}, t} & \text{SOFR}_t & \text{Liq}_t \end{bmatrix}^T$$
Model state transitions via a discrete-time vector autoregressive or factor-augmented process:
$$X_{t+1} = \mu + \Phi X_t + \Gamma \epsilon_{t+1}, \quad \epsilon_t \sim \mathcal{N}(0, \Sigma)$$
Incorporate structural cross-asset covariance $\Sigma$ capturing asymmetric volatility spillovers during flight-to-safety episodes.

### 3. Cross-Asset Transmission Architecture
Map primary transmission channels:
- Duration Channel: Term premium spikes increase long-term corporate borrowing costs, causing equity multiple compression.
- Credit Refinancing Channel: Elevated short-term benchmark rates (SOFR) increase debt service costs on unhedged floating-rate debt, driving cash-flow coverage deterioration.
- Volatility Drag & Liquidity Cavitation: Simultaneous MOVE and VIX spikes widen bid-ask spreads, gate non-bank credit funds, and freeze secondary syndicated loan trading.

### 4. Regime Classification Engine
Classify the systemic macro state into five discrete institutional regimes based on threshold matrices:
1. Expansion: Positive slope, tightening OAS (<300 bps HY), VIX < 15, robust liquidity.
2. Slowdown: Flattening/dis-inverting curve, range-bound spreads, slowing GDP momentum.
3. Stagflation: Elevated inflation/policy rates, high energy/commodity prices, compressed margins.
4. Contraction: Widening spreads (>500 bps HY), inverted or bull-steepening curve, decelerating earnings.
5. Liquidity Crunch: Acute spike in MOVE (>130) and VIX (>30), HY OAS > 700 bps, collateral lockup.

### 5. Adversarial Scenario Projection
Generate multi-day rolling stress paths rather than static one-day shocks:
- Flight-to-Quality Phase: Front-end Treasury compression, flight to sovereign safe havens.
- Margin Call & Collateral Strain: Liquidity shortages force sales across previously stable assets.
- Duration & Credit Blowout: Supply indigestion and private debt default cascades force wider term premia.

## Gotchas

- Avoid static single-variable shocks: interest rate moves never occur in isolation from credit spreads and FX.
- Track non-linear threshold effects: corporate default risk accelerates exponentially once debt service coverage ratio (DSCR) drops below 1.0x.
- Do not confuse public benchmark liquidity with private debt reality: public HY OAS can appear tight while private loan default rates surge.
