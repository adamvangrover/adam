"""ADAM v30.1 Neuro-Symbolic Sovereign Risk & Longitudinal Learning Engine.

Architecture: Quantitative Credit Stress, QMC Tail PD, W3C PROV-O Lineage &
Bayesian Forecast Calibration
Compliance: Basel III/IV / SR 11-7 / OCC 2026-13 Model Risk Governance
"""

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Any, Dict, List


@dataclass
class CapitalStructureInput:
    entity_name: str
    ticker: str
    total_debt_m: float
    senior_floating_pct: float
    senior_floating_spread_bps: float
    senior_fixed_pct: float
    senior_fixed_coupon_pct: float
    base_sofr_pct: float
    sofr_90d_avg_pct: float
    ebitda_m: float
    maintenance_capex_m: float
    mandatory_amort_pct: float
    liquidation_ebitda_multiple: float
    stressed_liquidation_multiple: float
    hazard_rates: List[float]
    revolver_utilization_pct: float = 68.5
    covenant_headroom_turns: float = 0.35
    is_defaulted_or_sub_bb_minus: bool = False


@dataclass
class MacroClearingInput:
    observation_timestamp: str
    spx_level: float
    dji_level: float
    ixic_level: float
    rut_level: float
    us_10y_yield_pct: float
    us_2y_yield_pct: float
    sofr_spot_pct: float
    sofr_90d_avg_pct: float
    sofr_index: float
    brent_crude_usd: float
    wti_crude_usd: float
    vix_level: float
    cdx_hy_spread_bps: float


class CreditStressEngine:
    """Executes deterministic DSCR, APR LGD waterfall, and QMC-adjusted PD."""

    def __init__(self, cs: CapitalStructureInput):
        self.cs = cs

    def compute_amortization_and_coverage(self) -> Dict[str, Any]:
        senior_floating = self.cs.total_debt_m * self.cs.senior_floating_pct
        senior_fixed = self.cs.total_debt_m * self.cs.senior_fixed_pct
        all_in_floating = (
            self.cs.base_sofr_pct + self.cs.senior_floating_spread_bps / 10000.0
        )
        lagged_reset_shock_bps = (
            self.cs.base_sofr_pct - self.cs.sofr_90d_avg_pct
        ) * 10000.0
        annual_amort = senior_floating * self.cs.mandatory_amort_pct
        cads = self.cs.ebitda_m - self.cs.maintenance_capex_m

        # Year 1
        y1_float_int = senior_floating * all_in_floating
        y1_fixed_int = senior_fixed * (self.cs.senior_fixed_coupon_pct / 100.0)
        y1_total_int = y1_float_int + y1_fixed_int
        y1_debt_service = y1_total_int + annual_amort

        # Year 2 (Post Year-1 Amortization)
        y2_senior_floating = senior_floating - annual_amort
        y2_float_int = y2_senior_floating * all_in_floating
        y2_total_int = y2_float_int + y1_fixed_int
        y2_debt_service = y2_total_int + annual_amort

        return {
            "all_in_floating_rate_pct": round(all_in_floating * 100, 3),
            "lagged_90d_sofr_step_up_bps": round(lagged_reset_shock_bps, 2),
            "gross_leverage_x": round(self.cs.total_debt_m / self.cs.ebitda_m, 2),
            "cads_m": round(cads, 2),
            "year_1": {
                "senior_principal_m": round(senior_floating, 2),
                "total_interest_m": round(y1_total_int, 2),
                "mandatory_amort_m": round(annual_amort, 2),
                "total_debt_service_m": round(y1_debt_service, 2),
                "ebitda_interest_coverage_x": round(
                    self.cs.ebitda_m / y1_total_int, 3
                ),
                "cash_fcf_dscr_x": round(cads / y1_debt_service, 3),
                "net_fcf_after_debt_service_m": round(cads - y1_debt_service, 2),
            },
            "year_2": {
                "senior_principal_m": round(y2_senior_floating, 2),
                "total_interest_m": round(y2_total_int, 2),
                "mandatory_amort_m": round(annual_amort, 2),
                "total_debt_service_m": round(y2_debt_service, 2),
                "ebitda_interest_coverage_x": round(
                    self.cs.ebitda_m / y2_total_int, 3
                ),
                "cash_fcf_dscr_x": round(cads / y2_debt_service, 3),
                "net_fcf_after_debt_service_m": round(cads - y2_debt_service, 2),
            },
        }

    def compute_valuation_waterfall_and_lgd(
        self, multiple: float, post_year1_amort: bool = False
    ) -> Dict[str, Any]:
        liq_ev = self.cs.ebitda_m * multiple
        orig_senior = self.cs.total_debt_m * self.cs.senior_floating_pct
        annual_amort = orig_senior * self.cs.mandatory_amort_pct if post_year1_amort else 0.0
        senior_claim = max(0.0, orig_senior - annual_amort)
        unsecured_claim = self.cs.total_debt_m * self.cs.senior_fixed_pct
        total_claim = senior_claim + unsecured_claim

        senior_rec = min(liq_ev, senior_claim)
        rem_ev = max(0.0, liq_ev - senior_claim)
        unsecured_rec = min(rem_ev, unsecured_claim)

        sr_rate = senior_rec / senior_claim if senior_claim > 0 else 1.0
        unsec_rate = unsecured_rec / unsecured_claim if unsecured_claim > 0 else 0.0
        total_rate = (senior_rec + unsecured_rec) / total_claim if total_claim > 0 else 1.0

        return {
            "multiple_applied_x": multiple,
            "post_year1_amort": post_year1_amort,
            "distressed_ev_m": round(liq_ev, 2),
            "senior_secured": {
                "claim_m": round(senior_claim, 2),
                "recovery_m": round(senior_rec, 2),
                "recovery_pct": round(sr_rate * 100, 2),
                "lgd_pct": round((1.0 - sr_rate) * 100, 2),
            },
            "senior_unsecured": {
                "claim_m": round(unsecured_claim, 2),
                "recovery_m": round(unsecured_rec, 2),
                "recovery_pct": round(unsec_rate * 100, 2),
                "lgd_pct": round((1.0 - unsec_rate) * 100, 2),
            },
            "enterprise_blended": {
                "claim_m": round(total_claim, 2),
                "recovery_m": round(senior_rec + unsecured_rec, 2),
                "recovery_pct": round(total_rate * 100, 2),
                "lgd_pct": round((1.0 - total_rate) * 100, 2),
            },
        }

    def compute_pd_and_qmc_tail(self, asset_correlation: float = 0.24) -> Dict[str, Any]:
        survival = 1.0
        for h in self.cs.hazard_rates:
            survival *= 1.0 - h
        base_cum_pd = 1.0 - survival

        # Deterministic Vasicek single-factor 99th-percentile conditional default probability
        # (Basel III IRB corporate correlation rho in [0.12, 0.24], zero RNG).
        rho = max(0.01, min(0.95, asset_correlation))
        clamped_pd = max(1e-6, min(1.0 - 1e-6, base_cum_pd))
        std_norm = NormalDist()
        z_pd = std_norm.inv_cdf(clamped_pd)
        z_99 = std_norm.inv_cdf(0.99)
        vasicek_99_pd = std_norm.cdf((z_pd + math.sqrt(rho) * z_99) / math.sqrt(1.0 - rho))

        # Basel III Standardized Approach (CRE20): unrated corporate = 100%; 150% applies
        # to defaulted/past-due exposures (>90d) or external ratings below BB-, not covenant breach alone.
        basel_rw = 150.0 if self.cs.is_defaulted_or_sub_bb_minus else 100.0

        return {
            "marginal_hazard_rates": self.cs.hazard_rates,
            "cumulative_3y_survival_pct": round(survival * 100, 2),
            "cumulative_3y_pd_pct": round(base_cum_pd * 100, 2),
            "tail_model": "vasicek_single_factor_99pct",
            "asset_correlation_rho": rho,
            "vasicek_99th_percentile_3y_pd_pct": round(vasicek_99_pd * 100, 2),
            "qmc_99th_percentile_3y_pd_pct": round(vasicek_99_pd * 100, 2),
            "basel_iii_std_risk_weight_pct": basel_rw,
            "basel_iii_std_risk_weight_note": (
                "CRE20: 150% requires defaulted (>90d past-due) or <BB- rating; unrated corporate is 100%."
            ),
        }

    def evaluate_json_logic_covenants(
        self, dscr_y1: float, gross_lev: float
    ) -> Dict[str, Any]:
        breach = (
            (dscr_y1 < 1.05)
            and (gross_lev > 6.50)
            and (
                (self.cs.revolver_utilization_pct > 65.0)
                or (self.cs.covenant_headroom_turns < 0.50)
            )
        )
        return {
            "rule_engine": "jsonLogic_v1_deterministic",
            "watchlist_escalation_triggered": breach,
            "regulatory_classification": (
                "SUBSTANDARD / CRITICALLY STRESSED" if breach else "PASS / MONITOR"
            ),
        }
