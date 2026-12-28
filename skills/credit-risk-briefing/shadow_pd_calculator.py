import math
from scipy.stats import norm
from dataclasses import dataclass
from typing import Dict

@dataclass
class CreditMetrics:
    months_to_default: float
    distance_to_default: float
    shadow_pd_1y_real_world: float
    implied_pd_1y_risk_neutral: float
    cds_basis_signal: str
    equity_outlook: str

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
            return float('inf')
        return (cash + undrawn_rcf) / monthly_burn

    def calculate_distance_to_default(self, equity_val: float, total_debt: float, equity_vol: float, t: float = 1.0) -> float:
        """Merton Structural Model: Distance to Default (DD)."""
        # simplified asset vol mapping: asset_vol = equity_vol * (equity_val / (equity_val + total_debt))
        asset_val = equity_val + total_debt
        asset_vol = equity_vol * (equity_val / asset_val)
        
        if asset_vol == 0 or total_debt == 0:
            return float('inf')
            
        dd = (math.log(asset_val / total_debt) + (self.rf - 0.5 * asset_vol**2) * t) / (asset_vol * math.sqrt(t))
        return dd

    def calculate_real_world_pd(self, distance_to_default: float) -> float:
        """Converts Distance to Default to a Real-World Shadow PD."""
        return norm.cdf(-distance_to_default)

    def calculate_risk_neutral_pd(self, cds_spread_bps: float, t: float = 1.0) -> float:
        """Calculates market-implied Risk-Neutral PD from CDS spread."""
        spread_dec = cds_spread_bps / 10000.0
        # P_RN = 1 - e^(-(s / (1-R)) * t)
        hazard_rate = spread_dec / (1 - self.recovery)
        return 1.0 - math.exp(-hazard_rate * t)

    def generate_arbitrage_signal(self, 
                                  cash: float, 
                                  undrawn_rcf: float, 
                                  monthly_burn: float, 
                                  equity_val: float, 
                                  total_debt: float, 
                                  equity_vol: float, 
                                  cds_spread_bps: float) -> CreditMetrics:
        
        # 1. Fundamental 10-Q Liquidity Horizon
        mtd = self.calculate_months_to_liquidity_exhaustion(cash, undrawn_rcf, monthly_burn)
        
        # 2. Structural Shadow PD (Real-World)
        dd = self.calculate_distance_to_default(equity_val, total_debt, equity_vol)
        shadow_pd = self.calculate_real_world_pd(dd)
        
        # 3. Market-Implied PD (Risk-Neutral)
        implied_pd = self.calculate_risk_neutral_pd(cds_spread_bps)
        
        # 4. Compare Basis (Shadow vs Market)
        basis = implied_pd - shadow_pd
        
        if basis > 0.05 and mtd > 24:
            # Market is overpricing risk compared to strong liquidity and balance sheet
            signal = "SELL CDS / LONG CREDIT (Market Overpricing Risk)"
            eq_outlook = "BULLISH (Credit spread tightening expected)"
        elif basis < -0.05 or mtd < 6:
            # Market is underpricing severe fundamental/liquidity risk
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
            equity_outlook=eq_outlook
        )

if __name__ == '__main__':
    # Test Example (First Internet Bancorp INBK parameters proxy)
    # Market implies tight spread, but fundamental liquidity may show different PD
    cruncher = ShadowPDCruncher(recovery_rate=0.40)
    res = cruncher.generate_arbitrage_signal(
        cash=450, undrawn_rcf=150, monthly_burn=5, # 10-Q Fundamentals
        equity_val=250, total_debt=500, equity_vol=0.35, # Merton Inputs
        cds_spread_bps=200 # CDS Trading Levels
    )
    print("Months to Default:", res.months_to_default)
    print("Shadow PD (1Y):", f"{res.shadow_pd_1y_real_world:.2%}")
    print("Implied PD (1Y):", f"{res.implied_pd_1y_risk_neutral:.2%}")
    print("Signal:", res.cds_basis_signal)