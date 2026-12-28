#!/usr/bin/env python3
"""Download SEC company facts for the filing parser, trimmed to recent 10-K and 10-Q us-gaap USD facts.

Company facts leave out figures a company tags with its own names, so those named in filing_line_items_v1.json are
read from the latest 10-K and 10-Q themselves.

    SEC_USER_AGENT="Your Name you@example.com" python scripts/fetch_sec_filings.py MU MSFT
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

import defusedxml.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "filings" / "companyfacts"
LINE_ITEMS = ROOT / "assets" / "rules" / "filing_line_items_v1.json"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
FILING = "https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/"
XBRLI = "{http://www.xbrl.org/2003/instance}"


def _get(url: str, agent: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": agent}), timeout=60) as resp:  # nosec B310 - https only, fixed hosts
        return resp.read()


def company_tags(cik: str) -> set[str]:
    items = json.loads(LINE_ITEMS.read_text(encoding="utf-8"))["company_line_items"].get(cik, {})
    return {tag for formulas in items.values() for formula in formulas for tag in formula["sum"] if ":" in tag}


def company_facts(instance: bytes, tags: set[str], filing: dict) -> dict[str, list[dict]]:
    """Whole-company USD values of the given prefix:Name tags in one filing's XBRL instance."""
    root = ET.fromstring(instance)
    periods = {}
    for context in root.iter(f"{XBRLI}context"):
        if not any(True for part in ("segment", "scenario") for _ in context.iter(f"{XBRLI}{part}")):
            periods[context.get("id")] = {node.tag.removeprefix(XBRLI): node.text.strip() for node in context.find(f"{XBRLI}period")}
    usd = {unit.get("id") for unit in root.iter(f"{XBRLI}unit")
           if [node.text.strip() for node in unit.iter(f"{XBRLI}measure")] == ["iso4217:USD"]}
    names = {tag.partition(":")[2]: tag for tag in tags}
    found: dict[str, list[dict]] = {}
    for fact in root:
        namespace, _, name = fact.tag[1:].partition("}")
        period = periods.get(fact.get("contextRef"))
        if name not in names or namespace.startswith("http://fasb.org/") or not period or fact.get("unitRef") not in usd or not fact.text:
            continue
        row = {**filing, "end": period.get("instant") or period["endDate"], "val": int(fact.text)}
        if "startDate" in period:
            row["start"] = period["startDate"]
        if row not in found.setdefault(names[name], []):
            found[names[name]].append(row)
    return found


def fetch_company_facts(cik: str, assets: list[dict], tags: set[str], agent: str) -> dict:
    facts: dict[str, dict] = {}
    for form in ("10-K", "10-Q"):
        rows = [row for row in assets if row["form"] == form]
        if not rows:
            continue
        latest = max(rows, key=lambda row: (row["filed"], row["end"]))
        base = FILING.format(cik=int(cik), accn=latest["accn"].replace("-", ""))
        files = [item["name"] for item in json.loads(_get(base + "index.json", agent))["directory"]["item"]]
        instance = next(name for name in files if name.endswith("_htm.xml"))
        filing = {key: latest[key] for key in ("accn", "filed", "form")}
        for tag, found in company_facts(_get(base + instance, agent), tags, filing).items():
            facts.setdefault(tag, {"units": {"USD": []}})["units"]["USD"] += found
    return facts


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
    ciks = {row["ticker"]: str(row["cik_str"]).zfill(10) for row in json.loads(_get(TICKERS, agent)).values()}
    missing = [t for t in args.tickers if t.upper() not in ciks]
    if missing:
        print(f"fetch_sec_filings: no SEC registrant for {', '.join(missing)}", file=sys.stderr)
        return 4
    OUT.mkdir(parents=True, exist_ok=True)
    for ticker in map(str.upper, args.tickers):
        path = OUT / f"{ticker}_{ciks[ticker]}.json"
        doc = trim(json.loads(_get(FACTS.format(cik=ciks[ticker]), agent)), args.since)
        if tags := company_tags(ciks[ticker]):
            assets = doc["facts"]["us-gaap"].get("Assets", {"units": {"USD": []}})["units"]["USD"]
            doc["facts"]["company"] = fetch_company_facts(ciks[ticker], assets, tags, agent)
        path.write_text(json.dumps(doc, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(OUT.parents[2])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
