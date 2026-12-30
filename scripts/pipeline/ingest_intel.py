#!/usr/bin/env python3
"""Stage 1B Intelligence Ingester: Wall Street Consensus Targets, SEC 8-K Material Events & Live News Sentiment.

    python3 scripts/pipeline/ingest_intel.py [--tickers AAPL,NVDA] [--offline]

Writes:
  - data/intel/consensus_latest.json        (Street target mean/high/low, analyst count, forward PE/EV-EBITDA, rev/EPS growth)
  - data/intel/events_and_news_latest.json  (SEC SIC code, 8-K material event item codes, live news headlines & sentiment)
Zero API keys required; all records carry source_uri and source_sha256.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import http.cookiejar
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_CFG = REPO_ROOT / "config" / "coverage_universe.yaml"
INTEL_DIR = REPO_ROOT / "data" / "intel"

ITEM_SEVERITY: dict[str, tuple[str, str]] = {
    "1.03": ("RED_FLAG", "Bankruptcy or Receivership"),
    "2.04": ("RED_FLAG", "Triggering Event / Debt Acceleration"),
    "4.02": ("RED_FLAG", "Non-Reliance on Financial Statements"),
    "3.01": ("RED_FLAG", "Notice of Delisting / Transfer"),
    "2.06": ("WATCH", "Material Impairments"),
    "5.02": ("WATCH", "Executive / Director Departure or Appointment"),
    "1.01": ("CATALYST", "Entry into Material Definitive Agreement / Credit Facility"),
    "2.03": ("CATALYST", "Creation of Direct Financial Obligation / Debt Issuance"),
    "2.02": ("INFO", "Results of Operations & Financial Condition"),
    "7.01": ("INFO", "Regulation FD Disclosure"),
}

POS_WORDS = ("beat", "beats", "upgrade", "upgraded", "raises", "raised", "record", "surge", "surges", "strong", "growth", "approval", "approved", "deleverag", "refinanc", "outperform", "buyback", "dividend", "expansion")
NEG_WORDS = ("downgrade", "downgraded", "miss", "misses", "cut", "cuts", "lawsuit", "investigation", "default", "bankrupt", "distress", "probe", "recall", "strike", "impairment", "layoff", "warning", "slump", "plunge", "tariff", "debt exchange", "restructur")

BUCKET_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("CREDIT_BALANCE_SHEET", ("debt", "bond", "credit", "rating", "moody", "fitch", "s&p", "downgrade", "upgrade", "refinanc", "default", "lme", "maturity", "liquidity")),
    ("EARNINGS_GUIDANCE", ("earnings", "revenue", "quarter", "q1", "q2", "q3", "q4", "guidance", "outlook", "eps", "margin", "profit", "beat", "miss")),
    ("MA_ACTIVIST", ("acquir", "merger", "buyout", "activist", "spinoff", "spin-off", "divest", "takeover", "deal")),
    ("REGULATORY_LEGAL", ("sec ", "doj", "ftc", "faa", "fda", "antitrust", "lawsuit", "settlement", "tariff", "regulat", "probe")),
    ("MANAGEMENT_GOV", ("ceo", "cfo", "chief executive", "board", "resign", "appoint", "chair", "director")),
)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _raw_val(obj: Any) -> Any:
    if isinstance(obj, dict):
        return obj.get("raw")
    return obj


def _yahoo_opener() -> tuple[urllib.request.OpenerDirector, str]:
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    op.addheaders = [("User-Agent", "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36")]
    try:
        op.open("https://fc.yahoo.com", timeout=8)
    except Exception:
        pass
    crumb = op.open("https://query1.finance.yahoo.com/v1/test/getcrumb", timeout=10).read().decode("utf-8").strip()
    return op, crumb


def ingest_consensus(issuers: list[dict[str, Any]], *, offline: bool = False) -> dict[str, Any]:
    out_path = INTEL_DIR / "consensus_latest.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    records: dict[str, Any] = dict(existing.get("issuers", {}))
    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    op, crumb = (None, "")
    if not offline:
        try:
            op, crumb = _yahoo_opener()
        except Exception:
            op, crumb = None, ""

    for issuer in issuers:
        tkr = issuer["ticker"]
        if offline and tkr in records:
            continue
        if op is None or not crumb:
            continue
        url = (
            f"https://query1.finance.yahoo.com/v10/finance/quoteSummary/{urllib.parse.quote(tkr)}"
            f"?modules=financialData,defaultKeyStatistics,recommendationTrend&crumb={urllib.parse.quote(crumb)}"
        )
        try:
            raw = op.open(url, timeout=12).read()
            res = json.loads(raw.decode("utf-8"))["quoteSummary"]["result"][0]
            fd = res.get("financialData") or {}
            ks = res.get("defaultKeyStatistics") or {}
            rt_list = (res.get("recommendationTrend") or {}).get("trend") or []
            rt0 = rt_list[0] if rt_list else {}

            def m_usd(k: str) -> float | None:
                v = _raw_val(fd.get(k))
                return round(float(v) / 1e6, 2) if v is not None else None

            records[tkr] = {
                "ticker": tkr,
                "epistemic": "OBSERVED_CONSENSUS",
                "target_mean": _raw_val(fd.get("targetMeanPrice")),
                "target_median": _raw_val(fd.get("targetMedianPrice")),
                "target_high": _raw_val(fd.get("targetHighPrice")),
                "target_low": _raw_val(fd.get("targetLowPrice")),
                "analyst_count": _raw_val(fd.get("numberOfAnalystOpinions")),
                "recommendation_key": fd.get("recommendationKey"),
                "recommendation_mean": _raw_val(fd.get("recommendationMean")),
                "buy_count": int(rt0.get("strongBuy", 0)) + int(rt0.get("buy", 0)),
                "hold_count": int(rt0.get("hold", 0)),
                "sell_count": int(rt0.get("sell", 0)) + int(rt0.get("strongSell", 0)),
                "forward_pe": _raw_val(ks.get("forwardPE")),
                "ev_to_ebitda": _raw_val(ks.get("enterpriseToEbitda")),
                "price_to_book": _raw_val(ks.get("priceToBook")),
                "shares_outstanding_m": round(float(_raw_val(ks.get("sharesOutstanding"))) / 1e6, 2)
                if _raw_val(ks.get("sharesOutstanding"))
                else None,
                "revenue_growth_fwd": _raw_val(fd.get("revenueGrowth")),
                "earnings_growth_fwd": _raw_val(fd.get("earningsGrowth")),
                "operating_margins": _raw_val(fd.get("operatingMargins")),
                "ebitda_margins": _raw_val(fd.get("ebitdaMargins")),
                "roe": _raw_val(fd.get("returnOnEquity")),
                "total_debt_yahoo_m": m_usd("totalDebt"),
                "total_cash_yahoo_m": m_usd("totalCash"),
                "ebitda_yahoo_m": m_usd("ebitda"),
                "revenue_yahoo_m": m_usd("totalRevenue"),
                "fcf_yahoo_m": m_usd("freeCashflow"),
                "source_uri": f"https://query1.finance.yahoo.com/v10/finance/quoteSummary/{tkr}",
                "source_sha256": _sha256(raw),
            }
            time.sleep(0.06)
        except Exception as exc:
            if tkr not in records:
                records[tkr] = {"ticker": tkr, "epistemic": "PENDING", "error": str(exc)}

    payload = {
        "schema_version": "1.0.0",
        "as_of": as_of,
        "source": "Yahoo Finance quoteSummary (Street Consensus & Key Statistics)",
        "observed_count": sum(1 for v in records.values() if v.get("epistemic") == "OBSERVED_CONSENSUS"),
        "issuers": records,
    }
    INTEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _score_headline(title: str) -> tuple[float, str]:
    low = title.lower()
    pos = sum(1 for w in POS_WORDS if w in low)
    neg = sum(1 for w in NEG_WORDS if w in low)
    score = max(-1.0, min(1.0, (pos - neg) / max(1, pos + neg))) if (pos or neg) else 0.0
    bucket = "MACRO_SECTOR"
    for bname, kws in BUCKET_RULES:
        if any(k in low for k in kws):
            bucket = bname
            break
    return round(score, 2), bucket


def _fetch_sec_8k(cik: str, user_agent: str) -> dict[str, Any]:
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=20) as resp:  # nosec B310 - official SEC host
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
    data = json.loads(raw.decode("utf-8"))
    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    items_col = recent.get("items", [])
    accns = recent.get("accessionNumber", [])
    cutoff = (date.today() - timedelta(days=180)).isoformat()

    events = []
    red_flags = 0
    watch_flags = 0
    for idx, form in enumerate(forms[:80]):
        fdate = dates[idx] if idx < len(dates) else ""
        if form != "8-K" or fdate < cutoff:
            continue
        raw_items = items_col[idx] if idx < len(items_col) else []
        if isinstance(raw_items, str):
            raw_items = [x.strip() for x in raw_items.split(",") if x.strip()]
        sev = "INFO"
        labels = []
        for code in raw_items:
            if code in ITEM_SEVERITY:
                s, lbl = ITEM_SEVERITY[code]
                labels.append(f"{code}: {lbl}")
                if s == "RED_FLAG":
                    sev = "RED_FLAG"
                elif s == "WATCH" and sev != "RED_FLAG":
                    sev = "WATCH"
                elif s == "CATALYST" and sev == "INFO":
                    sev = "CATALYST"
        if sev == "RED_FLAG":
            red_flags += 1
        elif sev == "WATCH":
            watch_flags += 1
        events.append({
            "date": fdate,
            "form": form,
            "items": raw_items,
            "severity": sev,
            "summary": "; ".join(labels) or ", ".join(raw_items),
            "accession": accns[idx] if idx < len(accns) else "",
        })
        if len(events) >= 8:
            break

    return {
        "sic": str(data.get("sic", "")),
        "sic_description": str(data.get("sicDescription", "")),
        "events_180d": events,
        "red_flag_count": red_flags,
        "watch_count": watch_flags,
        "source_uri": url,
        "source_sha256": _sha256(raw),
    }


def _fetch_ticker_news(ticker: str) -> dict[str, Any]:
    url = f"https://query1.finance.yahoo.com/v1/finance/search?q={urllib.parse.quote(ticker)}&newsCount=6&quotesCount=0"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=12) as resp:  # nosec B310 - public Yahoo endpoint
        raw = resp.read()
    items = json.loads(raw.decode("utf-8")).get("news", [])[:6]
    headlines = []
    scores = []
    for it in items:
        title = str(it.get("title", "")).strip()
        if not title:
            continue
        sc, bucket = _score_headline(title)
        scores.append(sc)
        pub_ts = it.get("providerPublishTime")
        pub_dt = datetime.fromtimestamp(int(pub_ts), tz=timezone.utc).strftime("%Y-%m-%d") if pub_ts else ""
        headlines.append({
            "title": title,
            "publisher": str(it.get("publisher", "")),
            "date": pub_dt,
            "link": str(it.get("link", "")),
            "bucket": bucket,
            "sentiment": sc,
        })
    avg_sent = round(sum(scores) / len(scores), 2) if scores else 0.0
    label = "POSITIVE" if avg_sent >= 0.2 else ("NEGATIVE" if avg_sent <= -0.2 else "NEUTRAL")
    return {
        "headline_count": len(headlines),
        "sentiment_score": avg_sent,
        "sentiment_label": label,
        "headlines": headlines,
        "source_uri": url,
        "source_sha256": _sha256(raw),
    }


def ingest_events_and_news(issuers: list[dict[str, Any]], user_agent: str, *, offline: bool = False) -> dict[str, Any]:
    out_path = INTEL_DIR / "events_and_news_latest.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    records: dict[str, Any] = dict(existing.get("issuers", {}))
    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for issuer in issuers:
        tkr = issuer["ticker"]
        if offline and tkr in records:
            continue
        sec_info: dict[str, Any] = records.get(tkr, {}).get("sec_8k", {})
        news_info: dict[str, Any] = records.get(tkr, {}).get("news", {})
        try:
            sec_info = _fetch_sec_8k(issuer["cik"], user_agent)
            time.sleep(0.12)
        except Exception as exc:
            if not sec_info:
                sec_info = {"error": str(exc), "events_180d": [], "red_flag_count": 0, "watch_count": 0}
        try:
            news_info = _fetch_ticker_news(tkr)
            time.sleep(0.06)
        except Exception as exc:
            if not news_info:
                news_info = {"error": str(exc), "headline_count": 0, "sentiment_score": 0.0, "sentiment_label": "NEUTRAL", "headlines": []}
        records[tkr] = {"ticker": tkr, "sec_8k": sec_info, "news": news_info}

    payload = {
        "schema_version": "1.0.0",
        "as_of": as_of,
        "issuer_count": len(records),
        "issuers": records,
    }
    INTEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1B: Ingest Wall Street consensus, SEC 8-K events, and live news sentiment.")
    parser.add_argument("--tickers", help="Optional comma-separated ticker subset")
    parser.add_argument("--offline", action="store_true", help="Reuse cached snapshots only")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(UNIVERSE_CFG.read_text(encoding="utf-8"))
    issuers = cfg["issuers"]
    if args.tickers:
        wanted = {t.strip().upper() for t in args.tickers.split(",") if t.strip()}
        issuers = [i for i in issuers if i["ticker"].upper() in wanted]

    cons = ingest_consensus(issuers, offline=args.offline)
    ev = ingest_events_and_news(issuers, cfg.get("edgar_user_agent", "AdamFinancialOS contact@adamfinancialos.org"), offline=args.offline)
    print(
        f"Stage 1B Intel Complete: consensus={cons['observed_count']}/{len(issuers)} observed, "
        f"sec_8k_and_news={ev['issuer_count']} issuers"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
