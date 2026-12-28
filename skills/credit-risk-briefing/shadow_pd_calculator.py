import math
from dataclasses import dataclass
from typing import Optional

from scipy.stats import norm


@dataclass
class CreditMetrics:
    months_to_default: float
    distance_to_default: float
    shadow_pd_1y_real_world: Optional[float]
    implied_pd_1y_risk_neutral: float
    cds_basis_signal: str
    equity_outlook: str
    drift_basis: str = "real_world_asset_drift"


class ShadowPDCruncher:
    """
    Computes fundamental 'Shadow PD' and Months-to-Default from 10-Q/10-K data,
    and compares it to Market-Implied PD extracted from CDS spreads and equity volatility.
    """

    def __init__(self, recovery_rate: float = 0.40, risk_free_rate: float = 0.04):
        self.recovery = recovery_rate
        self.rf = risk_free_rate

    def calculate_months_to_liquidity_exhaustion(self, cash: float, undrawn_rcf: float, monthly_burn: float) -> float:
        """Calculates absolute months to default (liquidity exhaustion)."""
        if monthly_burn <= 0:
            return float("inf")
        return (cash + undrawn_rcf) / monthly_burn

    def calculate_distance_to_default(
        self,
        equity_val: float,
        total_debt: float,
        equity_vol: float,
        t: float = 1.0,
        asset_drift: Optional[float] = None,
    ) -> float:
        """Merton Structural Model: Distance to Default (DD).

        Requires an explicit real-world `asset_drift` for real-world DD; falls back to
        `self.rf` only for risk-neutral DD.
        """
        asset_val = equity_val + total_debt
        asset_vol = equity_vol * (equity_val / asset_val)

        if asset_vol == 0 or total_debt == 0:
            return float("inf")

        mu = self.rf if asset_drift is None else asset_drift
        dd = (math.log(asset_val / total_debt) + (mu - 0.5 * asset_vol**2) * t) / (asset_vol * math.sqrt(t))
        return dd

    def calculate_real_world_pd(self, distance_to_default: float) -> float:
        """Converts real-world Distance to Default to a Real-World Shadow PD."""
        return float(norm.cdf(-distance_to_default))

    def calculate_risk_neutral_pd(self, cds_spread_bps: float, t: float = 1.0) -> float:
        """Calculates market-implied Risk-Neutral PD from CDS spread."""
        spread_dec = cds_spread_bps / 10000.0
        # P_RN = 1 - e^(-(s / (1-R)) * t)
        hazard_rate = spread_dec / (1 - self.recovery)
        return 1.0 - math.exp(-hazard_rate * t)

    def generate_arbitrage_signal(
        self,
        cash: float,
        undrawn_rcf: float,
        monthly_burn: float,
        equity_val: float,
        total_debt: float,
        equity_vol: float,
        cds_spread_bps: float,
        asset_drift: Optional[float] = None,
    ) -> CreditMetrics:
        # 1. Fundamental 10-Q Liquidity Horizon
        mtd = self.calculate_months_to_liquidity_exhaustion(cash, undrawn_rcf, monthly_burn)

        # 2. Structural Distance to Default
        dd = self.calculate_distance_to_default(equity_val, total_debt, equity_vol, asset_drift=asset_drift)

        # 3. Market-Implied PD (Risk-Neutral)
        implied_pd = self.calculate_risk_neutral_pd(cds_spread_bps)

        if asset_drift is None:
            if mtd < 6:
                signal = "BUY CDS / SHORT EQUITY (Liquidity event imminent)"
                eq_outlook = "BEARISH (Liquidity event imminent)"
            else:
                signal = "ABSTAIN (Explicit real-world asset_drift required for CDS basis signal)"
                eq_outlook = "ABSTAIN (Real-world drift not provided)"
            return CreditMetrics(
                months_to_default=mtd,
                distance_to_default=dd,
                shadow_pd_1y_real_world=None,
                implied_pd_1y_risk_neutral=implied_pd,
                cds_basis_signal=signal,
                equity_outlook=eq_outlook,
                drift_basis="risk_neutral_rf_fallback",
            )

        # 4. Real-World Shadow PD vs Market-Implied Risk-Neutral PD
        shadow_pd = self.calculate_real_world_pd(dd)
        basis = implied_pd - shadow_pd

        if basis > 0.05 and mtd > 24:
            signal = "SELL CDS / LONG CREDIT (Market Overpricing Risk)"
            eq_outlook = "BULLISH (Credit spread tightening expected)"
        elif basis < -0.05 or mtd < 6:
            signal = "BUY CDS / SHORT EQUITY (Market Underpricing Risk)"
            eq_outlook = "BEARISH (Liquidity event imminent)"
        else:
            signal = "NEUTRAL (Market properly prices fundamental risk)"
            eq_outlook = "NEUTRAL"

        return CreditMetrics(
            months_to_default=mtd,
            distance_to_default=dd,
            shadow_pd_1y_real_world=shadow_pd,
            implied_pd_1y_risk_neutral=implied_pd,
            cds_basis_signal=signal,
            equity_outlook=eq_outlook,
            drift_basis="real_world_asset_drift",
        )


if __name__ == "__main__":
    cruncher = ShadowPDCruncher(recovery_rate=0.40)
    res = cruncher.generate_arbitrage_signal(
        cash=450,
        undrawn_rcf=150,
        monthly_burn=5,
        equity_val=250,
        total_debt=500,
        equity_vol=0.35,
        cds_spread_bps=200,
        asset_drift=0.06,
    )
    print("Months to Default:", res.months_to_default)
    print("Shadow PD (1Y):", f"{res.shadow_pd_1y_real_world:.2%}" if res.shadow_pd_1y_real_world is not None else "N/A")
    print("Implied PD (1Y):", f"{res.implied_pd_1y_risk_neutral:.2%}")
    print("Signal:", res.cds_basis_signal)