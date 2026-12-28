#!/usr/bin/env python3
"""Download SEC company facts for the filing parser, trimmed to recent 10-K and 10-Q us-gaap USD facts.

    SEC_USER_AGENT="Your Name you@example.com" python scripts/fetch_sec_filings.py MU MSFT
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "filings" / "companyfacts"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"


def _get(url: str, agent: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": agent}), timeout=60) as resp:  # nosec B310 - https only, fixed hosts
        return json.load(resp)


def trim(doc: dict, since: str) -> dict:
    gaap = {}
    for tag, fact in doc["facts"].get("us-gaap", {}).items():
        rows = [r for r in fact["units"].get("USD", []) if r["form"] in ("10-K", "10-Q") and r["filed"] >= since]
        if rows:
            gaap[tag] = {"units": {"USD": rows}}
    return {"cik": doc["cik"], "entityName": doc["entityName"], "facts": {"us-gaap": gaap}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tickers", nargs="+")
    parser.add_argument("--since", default="2025-07-01", help="keep facts filed on or after this date")
    args = parser.parse_args()
    agent = os.environ.get("SEC_USER_AGENT")
    if not agent:
        print("fetch_sec_filings: set SEC_USER_AGENT to your name and email (SEC access policy)", file=sys.stderr)
        return 2
    ciks = {row["ticker"]: str(row["cik_str"]).zfill(10) for row in _get(TICKERS, agent).values()}
    missing = [t for t in args.tickers if t.upper() not in ciks]
    if missing:
        print(f"fetch_sec_filings: no SEC registrant for {', '.join(missing)}", file=sys.stderr)
        return 4
    OUT.mkdir(parents=True, exist_ok=True)
    for ticker in map(str.upper, args.tickers):
        path = OUT / f"{ticker}_{ciks[ticker]}.json"
        doc = trim(_get(FACTS.format(cik=ciks[ticker]), agent), args.since)
        path.write_text(json.dumps(doc, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(OUT.parents[2])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
