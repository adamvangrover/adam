import asyncio
from unittest.mock import patch

import pandas as pd

from core.agents.specialized import market_regime_agent as mra
from core.market_data import observed_path


def test_symbols_map_to_observed_series_with_provenance():
    assert observed_path.series_for_symbol("^gspc") == ("spx", False)
    assert observed_path.series_for_symbol("SPY") == ("spx", True)
    assert observed_path.series_for_symbol("BTC-USD") == ("btc", False)
    assert observed_path.load_series("SPY", allow_proxy=False) is None
    assert observed_path.load_series("UNKNOWN") is None
    s = observed_path.load_series("^GSPC")
    assert len(s.dates) == len(s.closes) > 200
    assert s.provenance["_estimated"] is False and s.provenance["source"]["id"] == "SP500"
    assert len(s.provenance["content_hash"]) == 64 and s.provenance["proxy"] is False
    assert s.provenance["as_of"] == s.dates[-1].isoformat()


def test_regime_agent_falls_back_to_observed_closes_without_yfinance():
    with patch.object(mra, "yf", None):
        result = asyncio.run(mra.MarketRegimeAgent({}).execute(symbol="^GSPC"))
        proxy = asyncio.run(mra.MarketRegimeAgent({}).execute(symbol="SPY"))
        strict = asyncio.run(mra.MarketRegimeAgent({"allow_proxy": False}).execute(symbol="SPY"))
    assert result["status"] == "success" and result["data_source"] == observed_path.SNAPSHOT
    assert result["provenance"]["close_only"] is True and result["provenance"]["series"] == "spx"
    assert result["_estimated"] is False
    assert proxy["_estimated"] is True and proxy["provenance"]["analyzed_instrument"] == "SP500"
    assert strict["status"] == "error"
    assert result["regime"] in {"HIGH_VOLATILITY_CRASH_RISK", "STRONG_TREND", "MEAN_REVERSION",
                                "NASCENT_TREND", "UNDEFINED_NOISE"}


def test_regime_agent_prefers_live_provider_when_it_returns_data():
    idx = pd.date_range("2026-01-01", periods=120)
    df = pd.DataFrame({"Open": range(100, 220), "High": range(101, 221), "Low": range(99, 219),
                       "Close": range(100, 220)}, index=idx, dtype=float)
    with patch.object(mra.yf, "Ticker") as ticker:
        ticker.return_value.history.return_value = df
        result = asyncio.run(mra.MarketRegimeAgent({}).execute(symbol="SPY"))
    assert result["data_source"] == "yfinance" and "close_only" not in result["provenance"]


def test_regime_agent_errors_for_unmapped_symbol_without_data():
    with patch.object(mra, "yf", None):
        result = asyncio.run(mra.MarketRegimeAgent({}).execute(symbol="NOPE"))
    assert result["status"] == "error"
