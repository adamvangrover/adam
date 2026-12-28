# Domain Rubric: Market Commentary & Macro Intelligence (v2.0)

Applies to macro research briefs, cross-asset strategy notes, Market Mayhem / Fortress & Hunt editions, event-driven catalysts, and quantitative market commentary governed by Market Intelligence Evidence Gate v1.0.

## Layer 0: Non-Compensatory Hard Tripwires (`FAIL` = Auto-Reject / Block Publish)

Trigger `layer0_status = "FAIL"` if ANY condition holds:
1. **No Source, No Claim Violation:** States an `[OBSERVED]` market fact, filing figure, or macro print without a retrievable source reference (or without marking it `[PENDING]`).
2. **Epistemic Anti-Promotion:** Promotes `[MODEL EST.]` or `[PENDING]` data into `[OBSERVED]` fact via narrative confidence or consensus language.
3. **Series & Methodology Conflation:** Equates incompatible vendor series, valuation bases (e.g., offer price vs. fully diluted market cap), or default methodologies (e.g., payment default vs. LME-inclusive default) without explicit reconciliation.
4. **Stale Catalyst State Machine:** Leaves a completed/released catalyst marked `SCHEDULED` in an EOD or post-event output instead of advancing `SCHEDULED -> RELEASED -> OBSERVED -> ANALYZED -> RESOLVED`.
5. **Uncorroborated Extraordinary Claim:** Reports leadership exits, SEC/regulatory enforcement, defaults, LMEs, or IPO filings without primary-source corroboration where available.
6. **Unauthorized Capital Directive:** Frames research commentary or model confidence as autonomous capital deployment authorization.

## Layer 1: Weighted Dimensions (1.0–5.0 Scale)

| Dimension | Weight | 5.0 (Institutional Benchmark) | 3.0 (Adequate / Needs Revision) | 1.0 (Unacceptable) |
| :--- | :---: | :--- | :--- | :--- |
| **1. Evidence & Series Integrity** | 0.30 | Every observed metric is sourced with timestamps/series definitions; calculated metrics specify formula, inputs, and units; zero epistemic leakage. | Generally accurate data, but occasional missing timestamps, unstated denominators, or loose series labels. | Unverifiable figures, mixed valuation bases, or hallucinated prints. |
| **2. Transmission & Regime Logic** | 0.25 | Clearly traces causal cross-asset plumbing (rates -> credit spreads -> liquidity -> equity multiples) and states regime assumptions and falsifiers. | Describes correlated moves accurately but conflates correlation with causation or omits regime boundaries. | Internally contradictory macro logic or hand-waving narratives. |
| **3. Actionability & Risk Asymmetry** | 0.20 | Explicitly defines payoff asymmetry, sizing/hedging structure, key invalidation triggers, and downside tail exposure. | Reasonable directional view but vague on entry/invalidation conditions or carry/convexity costs. | Unfalsifiable punditry with no risk framing or invalidation criteria. |
| **4. Variant Perception / Signal Value** | 0.15 | Isolates what is mispriced vs. consensus and explains *why* the market is anchored to the wrong distribution. | Solid synthesis of consensus headlines with limited incremental insight. | Pure news recap or generic commentary with zero analytical edge. |
| **5. Signal-to-Noise Ratio** | 0.10 | Tight, institutional prose; scannable tables/matrices; zero sensationalism or filler. | Informative but padded with repetitive framing or rhetorical throat-clearing. | Clickbait tone, hyperbolic adjectives, or bloated structure. |
