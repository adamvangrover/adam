"""Read line items from locally stored SEC company facts (scripts/fetch_sec_filings.py downloads them)."""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.adam.core.tools.common import REPO_ROOT, as_float, file_sha256, prov

FACTS_DIR = REPO_ROOT / "data" / "filings" / "companyfacts"
LINE_ITEMS = REPO_ROOT / "assets" / "rules" / "filing_line_items_v1.json"
# Quarterly and annual durations; 52/53-week years and 12- to 14-week quarters fall inside these.
DURATION_DAYS = {"10-K": (350, 380), "10-Q": (80, 100)}
ENTITY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,14}$")


def _facts_file(entity: str, facts_dir: Path) -> Path | None:
    if not ENTITY_RE.match(entity):
        return None
    names = [entity.upper()]
    if entity.isdigit():
        names.append(entity.zfill(10))
    for path in sorted(facts_dir.glob("*.json")):
        ticker, _, cik = path.stem.rpartition("_")
        if ticker in names or cik in names:
            return path
    return None


def _usd(fact: dict[str, Any]) -> list[dict[str, Any]]:
    return fact.get("units", {}).get("USD", [])


def _value(gaap: dict[str, Any], tag: str, form: str, accn: str, end: str) -> Decimal | None:
    low, high = DURATION_DAYS[form]
    values = {
        str(row["val"])
        for row in _usd(gaap.get(tag, {}))
        if row["accn"] == accn and row["end"] == end
        and ("start" not in row or low <= (date.fromisoformat(end) - date.fromisoformat(row["start"])).days + 1 <= high)
    }
    if len(values) > 1:
        raise ValueError(f"{tag} has conflicting values in filing {accn}")
    return Decimal(values.pop()) if values else None


def _depreciation_tag(gaap: dict[str, Any], check: dict[str, Any], form: str, accn: str, end: str) -> str:
    """Pick the tag holding all depreciation and amortization, or raise when the filing does not give one exact figure."""
    def value(tag: str) -> Decimal | None:
        return _value(gaap, tag, form, accn, end)

    totals = {tag: found for tag in check["totals"] if (found := value(tag)) is not None}
    if totals:
        largest = max(totals, key=lambda tag: totals[tag])
        # A smaller total is explained only when it leaves out exactly the amortization of intangibles.
        explained = (totals[largest], totals[largest] - (value(check["amortization"]) or 0))
        if any(total not in explained for total in totals.values()):
            raise ValueError(f"depreciation totals disagree in filing {accn}")
        return largest
    depreciation = value(check["depreciation"])
    if depreciation and depreciation % check["rounded_to_usd"] == 0:
        raise ValueError(f"depreciation is only given as a rounded note amount in filing {accn}")
    return check["depreciation"]


def parse_line_item(entity: str, filing_type: str, line_item: str, *, facts_dir: Path = FACTS_DIR) -> dict[str, Any]:
    """Return a value from the entity's latest stored filing of this type, or value=None with the reason."""
    out: dict[str, Any] = {"entity_ticker": entity, "filing_type": filing_type, "line_item": line_item,
                           "value": None, "status": "UNAVAILABLE", "epistemic_class": "PENDING"}

    def unavailable(reason: str) -> dict[str, Any]:
        return {**out, "reason": reason, "prov_o_audit_trail": prov("filing_lookup_failed", [entity, filing_type, line_item], [])}

    if filing_type not in DURATION_DAYS:
        return unavailable(f"{filing_type} has no structured financial statements; use 10-K or 10-Q")
    path = _facts_file(entity, facts_dir)
    if path is None:
        return unavailable("no stored filing data; run scripts/fetch_sec_filings.py for this entity")
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))["facts"]
        gaap = {**stored["us-gaap"], **stored.get("company", {})}
        sheets = [row for row in _usd(gaap.get("Assets", {})) if row["form"] == filing_type]
        if not sheets:
            return unavailable(f"no {filing_type} balance sheet in the stored data")
        latest = max(sheets, key=lambda row: (row["filed"], row["end"]))
        accn, end = latest["accn"], latest["end"]
        rules = json.loads(LINE_ITEMS.read_text(encoding="utf-8"))
        name = line_item.strip().removeprefix("us-gaap:")
        formulas = rules["line_items"].get(name.lower()) or [{"sum": [name]}]
        own = [formula for formula in rules["company_line_items"].get(path.stem.rpartition("_")[2], {}).get(name.lower(), [])
               if all(_value(gaap, tag, filing_type, accn, end) is not None for tag in formula["sum"])]
        if own:
            formulas = own
        elif name.lower() == "ebitda":
            tag = _depreciation_tag(gaap, rules["depreciation_check"], filing_type, accn, end)
            formulas = [formula for formula in formulas if tag in formula["sum"]]
        for formula in formulas:
            parts = {tag: _value(gaap, tag, filing_type, accn, end) for tag in formula["sum"]}
            if any(value is None for value in parts.values()):
                continue
            extra = {tag: _value(gaap, tag, filing_type, accn, end) for tag in formula.get("optional", [])}
            parts.update({tag: value for tag, value in extra.items() if value is not None})
            break
        else:
            return unavailable(f"{line_item} is not tagged for {end} in {filing_type} {accn}")
    except (KeyError, TypeError, ValueError) as exc:
        return unavailable(f"stored filing data is unusable: {exc}")
    cik = path.stem.rpartition("_")[2]
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn.replace('-', '')}/"
    digest = file_sha256(path)
    return {
        **out,
        "value": as_float(sum(parts.values(), Decimal(0)), 2),
        "unit": "USD",
        "status": "OK",
        "epistemic_class": "OBSERVED" if len(parts) == 1 else "CALCULATED",
        "components": {tag: as_float(value, 2) for tag, value in parts.items()},
        "optional_not_tagged": sorted(tag for tag, value in extra.items() if value is None),
        "period_end": end,
        "filed": latest["filed"],
        "accession_number": accn,
        "source_sha256": digest,
        "ruleset_id": rules["ruleset_id"],
        "prov_o_audit_trail": prov(f"Extracted {line_item}", [accn, end, sorted(parts)], [url, f"sha256:{digest}"]),
    }
