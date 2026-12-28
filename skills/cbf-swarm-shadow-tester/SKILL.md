---
name: cbf-swarm-shadow-tester
description: Lexicographic Control Barrier Function (CBF) and adversarial swarm shadow-testing harness. Use when running multi-agent comparative shadow simulations across competing architectures (CBF Deflection vs Reward-Maximizing AI vs Naive Market Maker) under adversarial swarm stress.
---
# CBF Swarm Shadow-Testing Harness

A rigorous shadow-testing framework designed to simulate, compare, and validate competing trading agent architectures under adversarial swarm liquidity extraction and telemetry spoofing attacks.

## Core Mandates

1. **Lexicographic Safety Invariance ($L_0 \succ L_1 \succ L_2$)**: Ensure that no shadow agent can prioritize expected reward over hard safety barriers ($h_i(x) \ge 0$).
2. **Shadow-Testing Comparative Matrix**: Evaluate three distinct agent profiles side-by-side across identical market stress epochs:
   - **Agent Alpha (The Lexicographic CBF Deflection Engine)**: Enforces $L_0$ safety filters, quotes log-barrier toxicity spreads, deflects swarm flow onto competitors, and attracts safe-harbor collateral.
   - **Agent Beta (The Reward-Maximizing AI)**: Uses weighted scalar utility ($\max \mathbb{E}[R] - \lambda \text{Risk}$), making it vulnerable to baiting and telemetry spoofing.
   - **Agent Gamma (The Naive Market Maker)**: Absorbs order flow linearly up to fixed inventory limits without VPIN-adjusted risk shedding.
3. **Provable Superiority Metric**: Prove that the CBF Deflection engine achieves zero structural drawdown while capturing post-deflection recovery alpha.
