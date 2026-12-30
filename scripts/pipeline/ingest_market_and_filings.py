#!/usr/bin/env python3
"""Stage 1 Institutional Data Ingestion: FRED macro/credit rates, SEC EDGAR XBRL fundamentals, and live equity quotes.

    python3 scripts/pipeline/ingest_market_and_filings.py [--tickers AAPL,MSFT] [--offline]

Writes compact, point-in-time, SHA-256-attested snapshots into:
  - data/market_snapshots/macro_latest.json
  - data/market_snapshots/equity_latest.json
  - data/fundamentals/<TICKER>.json
  - data/fundamentals/manifest.json
Zero API keys required; uses official FRED CSV, SEC EDGAR XBRL API, and Yahoo Finance chart API.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_CFG = REPO_ROOT / "config" / "coverage_universe.yaml"
FUNDAMENTALS_DIR = REPO_ROOT / "data" / "fundamentals"
SNAPSHOTS_DIR = REPO_ROOT / "data" / "market_snapshots"
LOCAL_FACT_DIRS = (
    REPO_ROOT / "data" / "filings" / "companyfacts",
    REPO_ROOT / "evals" / "financial_tools" / "companyfacts",
)
CSV_ROW_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}),(-?\d+(?:\.\d+)?)\s*$", re.MULTILINE)

# Ordered XBRL us-gaap tag preference lists (first valid annual 10-K/20-F match wins).
DURATION_TAGS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "RevenuesNetOfInterestExpense",
        "TotalRevenuesAndOtherIncome",
    ),
    "operating_income": (
        "OperatingIncomeLoss",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "da": (
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "Depreciation",
    ),
    "interest_expense": (
        "InterestExpense",
        "InterestExpenseDebt",
        "InterestExpenseNonoperating",
        "InterestAndDebtExpense",
    ),
    "operating_cash_flow": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "CapitalExpendituresIncurredButNotYetPaid",
    ),
}

INSTANT_TAGS: dict[str, tuple[str, ...]] = {
    "cash": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsAndShortTermInvestments",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "Cash",
    ),
    "short_term_investments": ("MarketableSecuritiesCurrent", "ShortTermInvestments"),
    "long_term_debt": (
        "LongTermDebtNoncurrent",
        "LongTermDebt",
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebtExcludingCurrentMaturities",
    ),
    "short_term_debt": (
        "LongTermDebtCurrent",
        "LongTermDebtAndCapitalLeaseObligationsCurrent",
        "ShortTermBorrowings",
        "DebtCurrent",
        "CommercialPaper",
    ),
    "total_debt_combined": (
        "DebtLongtermAndShorttermCombinedAmount",
        "DebtAndCapitalLeaseObligations",
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
    ),
    "stockholders_equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "total_assets": ("Assets",),
    "current_assets": ("AssetsCurrent",),
    "current_liabilities": ("LiabilitiesCurrent",),
    "total_liabilities": ("Liabilities",),
    "retained_earnings": ("RetainedEarningsAccumulatedDeficit",),
}

SHARE_TAGS: tuple[str, ...] = (
    "CommonStockSharesOutstanding",
    "EntityCommonStockSharesOutstanding",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfSharesOutstandingBasic",
)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310 - vetted public hosts
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
            return gzip.decompress(raw)
        return raw


def ingest_fred_macro(series_specs: list[dict[str, Any]], *, offline: bool = False) -> dict[str, Any]:
    out_path = SNAPSHOTS_DIR / "macro_latest.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    start = (date.today() - timedelta(days=400)).isoformat()
    end = date.today().isoformat()

    results: dict[str, Any] = {}
    for spec in series_specs:
        sid = spec["id"]
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}&coed={end}"
        if offline:
            if sid in existing.get("series", {}):
                results[sid] = existing["series"][sid]
            continue
        try:
            raw = _http_get(url, timeout=20)
            text = raw.decode("utf-8", errors="replace")
            rows = [(m.group(1), float(m.group(2))) for m in CSV_ROW_RE.finditer(text)]
            if not rows:
                raise ValueError("no parseable observations")
            latest_date, latest_val = rows[-1]
            prev_date, prev_val = rows[-2] if len(rows) >= 2 else (latest_date, latest_val)
            yr_ago_val = rows[0][1]
            results[sid] = {
                "id": sid,
                "name": spec["name"],
                "unit": spec["unit"],
                "category": spec["category"],
                "epistemic": "OBSERVED",
                "value": round(latest_val, 4),
                "observation_date": latest_date,
                "prev_value": round(prev_val, 4),
                "prev_date": prev_date,
                "change_1d": round(latest_val - prev_val, 4),
                "change_1y": round(latest_val - yr_ago_val, 4),
                "history_tail": [{"date": d, "value": round(v, 4)} for d, v in rows[-30:]],
                "source_uri": url,
                "source_sha256": _sha256(raw),
            }
        except Exception as exc:
            prev = existing.get("series", {}).get(sid)
            if prev:
                results[sid] = {**prev, "fetch_warning": str(exc)}
            else:
                results[sid] = {"id": sid, "name": spec["name"], "epistemic": "PENDING", "error": str(exc)}

    payload = {
        "schema_version": "1.0.0",
        "as_of": as_of,
        "source": "FRED (Federal Reserve Bank of St. Louis)",
        "series_count": len(results),
        "series": results,
    }
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _daily_returns(closes: list[float]) -> list[float]:
    return [(closes[i] / closes[i - 1]) - 1.0 for i in range(1, len(closes)) if closes[i - 1] > 0 and closes[i] > 0]


def _vol_and_drawdown(closes: list[float]) -> tuple[float, float]:
    rets = _daily_returns(closes)
    if len(rets) < 10:
        return 0.30, 0.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / max(1, len(rets) - 1)
    vol_ann = round((var ** 0.5) * (252.0 ** 0.5), 4)
    peak = closes[0]
    max_dd = 0.0
    for c in closes:
        if c > peak:
            peak = c
        dd = (c - peak) / peak if peak > 0 else 0.0
        if dd < max_dd:
            max_dd = dd
    return vol_ann, round(max_dd * 100.0, 2)


def _realized_beta(closes: list[float], spy_rets: list[float]) -> float | None:
    rets = _daily_returns(closes)
    n = min(len(rets), len(spy_rets))
    if n < 30:
        return None
    r_a, r_m = rets[-n:], spy_rets[-n:]
    ma, mm = sum(r_a) / n, sum(r_m) / n
    cov = sum((a - ma) * (m - mm) for a, m in zip(r_a, r_m)) / (n - 1)
    varm = sum((m - mm) ** 2 for m in r_m) / (n - 1)
    return round(cov / varm, 2) if varm > 1e-12 else None


def ingest_equity_quotes(issuers: list[dict[str, Any]], *, offline: bool = False) -> dict[str, Any]:
    out_path = SNAPSHOTS_DIR / "equity_latest.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    quotes: dict[str, Any] = dict(existing.get("quotes", {}))

    spy_rets: list[float] = []
    if not offline:
        try:
            spy_raw = _http_get("https://query1.finance.yahoo.com/v8/finance/chart/SPY?range=1y&interval=1d", headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            spy_res = json.loads(spy_raw.decode("utf-8"))["chart"]["result"][0]
            spy_closes = [float(c) for c in (spy_res.get("indicators", {}).get("quote", [{}])[0].get("close") or []) if c is not None]
            spy_rets = _daily_returns(spy_closes)
        except Exception:
            spy_rets = []

    for issuer in issuers:
        ticker = issuer["ticker"]
        if offline and ticker in quotes:
            continue
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1y&interval=1d"
        try:
            raw = _http_get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            body = json.loads(raw.decode("utf-8"))
            res = body["chart"]["result"][0]
            meta = res["meta"]
            closes = [float(c) for c in (res.get("indicators", {}).get("quote", [{}])[0].get("close") or []) if c is not None]
            price = float(meta.get("regularMarketPrice") or (closes[-1] if closes else 0.0))
            prev_close = float(closes[-2]) if len(closes) >= 2 else float(meta.get("chartPreviousClose") or price)
            chg_pct = ((price - prev_close) / prev_close * 100.0) if prev_close else 0.0
            ret_3m = round(((price / closes[-63]) - 1.0) * 100.0, 2) if len(closes) >= 64 and closes[-63] > 0 else None
            ret_12m = round(((price / closes[0]) - 1.0) * 100.0, 2) if closes and closes[0] > 0 else None
            vol_1y, max_dd = _vol_and_drawdown(closes)
            beta_1y = _realized_beta(closes, spy_rets) if spy_rets else None
            quotes[ticker] = {
                "ticker": ticker,
                "epistemic": "OBSERVED",
                "currency": meta.get("currency", "USD"),
                "exchange": meta.get("exchangeName", ""),
                "price": round(price, 2),
                "prev_close": round(prev_close, 2),
                "change_1d_pct": round(chg_pct, 2),
                "return_3m_pct": ret_3m,
                "return_12m_pct": ret_12m,
                "max_drawdown_1y_pct": max_dd,
                "vol_1y_ann": vol_1y,
                "beta_1y_realized": beta_1y,
                "fifty_two_week_high": round(float(meta.get("fiftyTwoWeekHigh") or (max(closes) if closes else price)), 2),
                "fifty_two_week_low": round(float(meta.get("fiftyTwoWeekLow") or (min(closes) if closes else price)), 2),
                "market_time": datetime.fromtimestamp(int(meta.get("regularMarketTime") or 0), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source_uri": url,
                "source_sha256": _sha256(raw),
            }
            time.sleep(0.06)
        except Exception as exc:
            if ticker not in quotes:
                quotes[ticker] = {"ticker": ticker, "epistemic": "PENDING", "error": str(exc)}

    payload = {
        "schema_version": "1.1.0",
        "as_of": as_of,
        "source": "Yahoo Finance 1Y Daily Chart API",
        "quote_count": len(quotes),
        "quotes": quotes,
    }
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _pick_latest_fact(
    facts_root: dict[str, Any],
    tags: tuple[str, ...],
    *,
    unit: str = "USD",
    duration: bool = True,
    namespace: str = "us-gaap",
) -> dict[str, Any] | None:
    ns_map = facts_root.get("facts", {}).get(namespace, {})
    best_overall: tuple[str, str, int, int, dict[str, Any], str] | None = None
    for prio, tag in enumerate(tags):
        units = ns_map.get(tag, {}).get("units", {})
        rows = units.get(unit, [])
        if not rows:
            continue
        for r in rows:
            form = str(r.get("form", ""))
            if form not in ("10-K", "10-K/A", "20-F", "10-Q"):
                continue
            val = r.get("val")
            end = str(r.get("end", ""))
            if val is None or not end:
                continue
            if duration:
                start = str(r.get("start", ""))
                if not start or form == "10-Q":
                    continue
                try:
                    days = (date.fromisoformat(end) - date.fromisoformat(start)).days
                except ValueError:
                    continue
                if days < 330 or days > 395:
                    continue
            key = (end, str(r.get("filed", "")), 1 if form in ("10-K", "20-F") else 0, -prio)
            if best_overall is None or key > best_overall[:4]:
                best_overall = (*key, r, tag)
    if best_overall is None:
        return None
    best, tag = best_overall[4], best_overall[5]
    return {
        "value": float(best["val"]),
        "tag": f"{namespace}:{tag}",
        "end": best.get("end"),
        "start": best.get("start"),
        "filed": best.get("filed"),
        "form": best.get("form"),
        "accn": best.get("accn"),
        "fy": best.get("fy"),
    }


def _pick_multi_year_series(facts_root: dict[str, Any], tags: tuple[str, ...]) -> list[dict[str, Any]]:
    ns_map = facts_root.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        rows = ns_map.get(tag, {}).get("units", {}).get("USD", [])
        by_end: dict[str, tuple[str, float]] = {}
        for r in rows:
            if str(r.get("form", "")) not in ("10-K", "10-K/A", "20-F"):
                continue
            start, end, val = str(r.get("start", "")), str(r.get("end", "")), r.get("val")
            if not start or not end or val is None:
                continue
            try:
                days = (date.fromisoformat(end) - date.fromisoformat(start)).days
            except ValueError:
                continue
            if 330 <= days <= 395:
                filed = str(r.get("filed", ""))
                if end not in by_end or filed > by_end[end][0]:
                    by_end[end] = (filed, float(val))
        if len(by_end) >= 2:
            ordered = sorted(by_end.items())[-4:]
            return [{"period_end": k, "value_usd": v[1]} for k, v in ordered]
    return []


def _extract_fundamentals(issuer: dict[str, Any], facts: dict[str, Any], source_uri: str, source_sha256: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    tags_used: dict[str, str] = {}
    latest_filing: dict[str, Any] = {}

    for key, tag_list in DURATION_TAGS.items():
        hit = _pick_latest_fact(facts, tag_list, unit="USD", duration=True)
        if hit:
            metrics[key] = hit["value"]
            tags_used[key] = hit["tag"]
            if not latest_filing or str(hit.get("end", "")) > str(latest_filing.get("period_end", "")):
                latest_filing = {
                    "period_end": hit.get("end"),
                    "filed": hit.get("filed"),
                    "form": hit.get("form"),
                    "accession": hit.get("accn"),
                    "fiscal_year": hit.get("fy"),
                }

    for key, tag_list in INSTANT_TAGS.items():
        hit = _pick_latest_fact(facts, tag_list, unit="USD", duration=False)
        if hit:
            metrics[key] = hit["value"]
            tags_used[key] = hit["tag"]

    shares_hit = _pick_latest_fact(facts, SHARE_TAGS, unit="shares", duration=False, namespace="dei") or _pick_latest_fact(
        facts, SHARE_TAGS, unit="shares", duration=False, namespace="us-gaap"
    ) or _pick_latest_fact(facts, SHARE_TAGS, unit="shares", duration=True, namespace="us-gaap")
    if shares_hit:
        metrics["shares_outstanding"] = shares_hit["value"]
        tags_used["shares_outstanding"] = shares_hit["tag"]

    # Derived standardized line items (explicitly deterministic)
    cash_total = float(metrics.get("cash", 0.0)) + float(metrics.get("short_term_investments", 0.0))
    total_debt = float(metrics.get("total_debt_combined", 0.0))
    if total_debt <= 0.0:
        total_debt = float(metrics.get("long_term_debt", 0.0)) + float(metrics.get("short_term_debt", 0.0))
    ebit = float(metrics.get("operating_income", 0.0))
    da = abs(float(metrics.get("da", 0.0)))
    ebitda = ebit + da if ebit else 0.0
    ocf = float(metrics.get("operating_cash_flow", 0.0))
    capex = abs(float(metrics.get("capex", 0.0)))
    fcf = ocf - capex if ocf else 0.0

    rev_hist = _pick_multi_year_series(facts, DURATION_TAGS["revenue"])
    rev_cagr = None
    if len(rev_hist) >= 2 and rev_hist[0]["value_usd"] > 0 and rev_hist[-1]["value_usd"] > 0:
        n_yrs = max(1, len(rev_hist) - 1)
        rev_cagr = round((rev_hist[-1]["value_usd"] / rev_hist[0]["value_usd"]) ** (1.0 / n_yrs) - 1.0, 4)

    return {
        "schema_version": "1.0.0",
        "ticker": issuer["ticker"],
        "entity_name": facts.get("entityName") or issuer["name"],
        "cik": issuer["cik"],
        "sector": issuer["sector"],
        "credit_tier": issuer["credit_tier"],
        "is_financial": bool(issuer.get("is_financial", False)),
        "epistemic": "OBSERVED",
        "filing": latest_filing,
        "usd_millions": {
            "revenue": round(float(metrics.get("revenue", 0.0)) / 1e6, 2),
            "operating_income": round(ebit / 1e6, 2),
            "da": round(da / 1e6, 2),
            "ebitda": round(ebitda / 1e6, 2),
            "net_income": round(float(metrics.get("net_income", 0.0)) / 1e6, 2),
            "interest_expense": round(abs(float(metrics.get("interest_expense", 0.0))) / 1e6, 2),
            "operating_cash_flow": round(ocf / 1e6, 2),
            "capex": round(capex / 1e6, 2),
            "fcf": round(fcf / 1e6, 2),
            "cash_and_st_investments": round(cash_total / 1e6, 2),
            "short_term_debt": round(float(metrics.get("short_term_debt", 0.0)) / 1e6, 2),
            "long_term_debt": round(float(metrics.get("long_term_debt", 0.0)) / 1e6, 2),
            "total_debt": round(total_debt / 1e6, 2),
            "net_debt": round((total_debt - cash_total) / 1e6, 2),
            "stockholders_equity": round(float(metrics.get("stockholders_equity", 0.0)) / 1e6, 2),
            "total_assets": round(float(metrics.get("total_assets", 0.0)) / 1e6, 2),
            "current_assets": round(float(metrics.get("current_assets", 0.0)) / 1e6, 2),
            "current_liabilities": round(float(metrics.get("current_liabilities", 0.0)) / 1e6, 2),
            "total_liabilities": round(float(metrics.get("total_liabilities", 0.0)) / 1e6, 2),
            "retained_earnings": round(float(metrics.get("retained_earnings", 0.0)) / 1e6, 2),
        },
        "shares_millions": round(float(metrics.get("shares_outstanding", 0.0)) / 1e6, 2),
        "revenue_history_usd_m": [
            {"period_end": p["period_end"], "revenue_usd_m": round(p["value_usd"] / 1e6, 2)} for p in rev_hist
        ],
        "revenue_cagr_3y": rev_cagr,
        "xbrl_tags_used": tags_used,
        "provenance": {
            "source_uri": source_uri,
            "source_sha256": source_sha256,
            "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    }


def _load_edgar_facts(issuer: dict[str, Any], user_agent: str, *, offline: bool = False) -> tuple[dict[str, Any], str, str]:
    ciks = [issuer["cik"]] + ([issuer["alt_cik"]] if issuer.get("alt_cik") else [])
    if not offline:
        for cik in ciks:
            url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
            try:
                raw = _http_get(url, headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"}, timeout=30)
                parsed = json.loads(raw.decode("utf-8"))
                if parsed.get("facts", {}).get("us-gaap"):
                    time.sleep(0.14)
                    return parsed, url, _sha256(raw)
            except Exception:
                continue
    for d in LOCAL_FACT_DIRS:
        for cik in ciks:
            p = d / f"{issuer['ticker']}_{cik}.json"
            if p.is_file():
                raw = p.read_bytes()
                return json.loads(raw.decode("utf-8")), f"repo://{p.relative_to(REPO_ROOT).as_posix()}", _sha256(raw)
    raise RuntimeError(f"Could not fetch or locate EDGAR companyfacts for {issuer['ticker']} ({ciks})")


def ingest_fundamentals(issuers: list[dict[str, Any]], user_agent: str, *, offline: bool = False) -> dict[str, Any]:
    FUNDAMENTALS_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for issuer in issuers:
        ticker = issuer["ticker"]
        dest = FUNDAMENTALS_DIR / f"{ticker}.json"
        if offline and dest.is_file():
            data = json.loads(dest.read_text(encoding="utf-8"))
            summary.append({"ticker": ticker, "status": "CACHED", "period_end": data.get("filing", {}).get("period_end"), "source_sha256": data.get("provenance", {}).get("source_sha256")})
            continue
        try:
            facts, uri, sha = _load_edgar_facts(issuer, user_agent, offline=offline)
            record = _extract_fundamentals(issuer, facts, uri, sha)
            dest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            summary.append({
                "ticker": ticker,
                "status": "OBSERVED",
                "period_end": record["filing"].get("period_end"),
                "revenue_usd_m": record["usd_millions"]["revenue"],
                "ebitda_usd_m": record["usd_millions"]["ebitda"],
                "source_sha256": sha,
            })
        except Exception as exc:
            summary.append({"ticker": ticker, "status": "PENDING", "error": str(exc)})

    manifest = {
        "schema_version": "1.0.0",
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issuer_count": len(summary),
        "observed_count": sum(1 for s in summary if s["status"] in ("OBSERVED", "CACHED")),
        "issuers": summary,
    }
    (FUNDAMENTALS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1: Ingest FRED macro, Yahoo equity quotes, and SEC EDGAR XBRL fundamentals.")
    parser.add_argument("--tickers", help="Optional comma-separated ticker subset (default: full universe)")
    parser.add_argument("--offline", action="store_true", help="Use cached/local artifacts only (no network calls)")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(UNIVERSE_CFG.read_text(encoding="utf-8"))
    issuers = cfg["issuers"]
    if args.tickers:
        wanted = {t.strip().upper() for t in args.tickers.split(",") if t.strip()}
        issuers = [i for i in issuers if i["ticker"].upper() in wanted]

    macro = ingest_fred_macro(cfg["macro_series"], offline=args.offline)
    quotes = ingest_equity_quotes(issuers, offline=args.offline)
    funds = ingest_fundamentals(issuers, cfg.get("edgar_user_agent", "AdamFinancialOS contact@adamfinancialos.org"), offline=args.offline)

    print(
        f"Stage 1 Ingestion Complete: macro={macro['series_count']} series, "
        f"quotes={quotes['quote_count']} tickers, fundamentals={funds['observed_count']}/{funds['issuer_count']} observed"
    )
    return 0 if funds["observed_count"] > 0 else 4


if __name__ == "__main__":
    sys.exit(main())
