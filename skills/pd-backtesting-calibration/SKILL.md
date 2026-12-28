---
name: pd-backtesting-calibration
description: Statistical backtesting, out-of-time PD calibration, discriminatory power evaluation (ROC-AUC, Gini, KS), goodness-of-fit testing (Brier Score, Hosmer-Lemeshow, CRPS), and rating migration matrix verification. Use when validating probability of default models, calibrating structural or hazard outputs to empirical default cohorts, or setting 2LoD model override floors.
---
# PD Backtesting & Empirical Calibration Engine

Institutional model validation and longitudinal calibration framework for Probability of Default (PD) and Loss Given Default (LGD) models under Federal Reserve SR 11-7, OCC 2026-13, and Basel III/IV (`CRE 31` A-IRB) standards.

## Summary

The PD Backtesting & Empirical Calibration Engine enforces Gate G3 (Statistical Validity) by evaluating point-in-time (PIT) and through-the-cycle (TTC) default probabilities against out-of-time empirical default cohorts. It quantifies discriminatory power, probability calibration accuracy, and rating transition stability, triggering mandatory 2LoD override floors whenever model drift breaches supervisory tolerances.

## When to Use

- Validating structural Merton distance-to-default, discrete hazard, or neural survival PD outputs against realized default cohorts.
- Computing Brier Scores, Log-Loss, Hosmer-Lemeshow goodness-of-fit ($\chi^2_{\text{HL}}$), ROC-AUC, and Continuous Ranked Probability Scores (CRPS).
- Auditing multi-year credit rating migration matrices for procyclicality and cliff effects.
- Determining quantitative 2LoD PD override floors and Basel A-IRB capital buffer adjustments.

## Core Validation Steps

### 1. Discriminatory Power Assessment
Measure the model's ability to rank-order obligors from lowest to highest default risk:
- ROC-AUC & Gini Coefficient ($G = 2 \cdot \text{AUC} - 1$): Require $\text{AUC} \ge 0.78$ ($G \ge 0.56$) for wholesale corporate credit models.
- Kolmogorov-Smirnov (KS) Statistic: Compute maximum separation between cumulative empirical distributions of defaulting and non-defaulting cohorts.

### 2. Probability Calibration & Accuracy Metrics
Verify that predicted PD magnitudes match realized default frequencies across risk buckets:
- Brier Score ($\text{BS}$):
$$\text{BS} = \frac{1}{N} \sum_{i=1}^N (\hat{p}_i - d_i)^2, \quad d_i \in \{0, 1\}$$
Decompose Brier Score into Reliability (calibration error), Resolution (bucket separation), and Uncertainty. Trigger recalibration if $\text{BS} > 0.065$.
- Hosmer-Lemeshow Goodness-of-Fit ($\chi^2_{\text{HL}}$): Group obligors into $K=10$ rating deciles and compute:
$$\chi^2_{\text{HL}} = \sum_{k=1}^{10} \frac{(O_k - n_k \bar{p}_k)^2}{n_k \bar{p}_k (1 - \bar{p}_k)}$$
Flag statistical miscalibration when $p\text{-value} < 0.05$ ($df = K - 2$).
- Binomial Traffic-Light Test: Classify each rating grade into Green ($<95\%$ CI), Amber ($95\%\text{--}99.9\%$ CI), or Red ($>99.9\%$ CI) based on realized defaults vs. predicted PD.

### 3. Longitudinal Migration & PIT-to-TTC Hybridization
- Transition Matrix Stability: Compare 1-year and 3-year empirical transition matrices against historical long-run averages using the mobility index $M(P) = \frac{K - \text{tr}(P)}{K - 1}$.
- PIT-to-TTC Blending: Construct hybrid PD curves $\text{PD}_{\text{Hybrid}} = \omega \cdot \text{PD}_{\text{TTC}} + (1 - \omega) \cdot \text{PD}_{\text{PIT}}$ to prevent procyclical capital swings while capturing acute liquidity deterioration.

### 4. Operator Override Floor Determination
- Whenever an uncalibrated structural model exhibits tail under-prediction in high-leverage regimes ($\text{Gross Leverage} > 6.0\text{x}$ or $\text{DSCR} < 1.15\text{x}$), apply a deterministic floor equal to the empirical 75th percentile cohort default rate for the corresponding rating grade.
- Record all override floor parameters and statistical test statistics in the immutable W3C PROV-O ledger.

## Gotchas

- High ROC-AUC does not imply accurate calibration: a model can rank-order perfectly while systematically under-predicting absolute default rates by 200+ bps during regime shifts.
- Account for survivorship bias and distressed debt exchanges (DDEs): classify coercive maturity extensions and uptier exchanges causing economic loss as empirical default events ($d_i = 1$).
