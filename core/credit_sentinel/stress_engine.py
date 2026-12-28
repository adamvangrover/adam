"""Capital-structure stress for one obligor and session, compared with the session before it.

    python -m core.credit_sentinel.stress_engine --ledger BLTC-2026-12-23          # one-row change
    python -m core.credit_sentinel.stress_engine --ledger BLTC-2026-12-23 --full   # adds the recovery waterfall

Ledger IDs are <OBLIGOR>-<DATE>, read from data/stress_ledgers/<OBLIGOR>.json. The formulas match
capitalStructureStress in assets/js/deterministic-math.js, which the stress console uses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

VERSION = "stress_engine.v1"
LEDGERS = Path(__file__).resolve().parents[2] / "data" / "stress_ledgers"
LEDGER_ID = re.compile(r"([A-Z][A-Z0-9]{0,9})-(\d{4}-\d{2}-\d{2})")
TERMS = ("ebitda", "capex", "senior_debt", "junior_debt", "junior_coupon_pct", "senior_amort_pct", "senior_spread_bps", "ev_multiple")


def _amount(source: dict[str, Any], name: str) -> Decimal:
    value = source.get(name)
    if type(value) not in (int, float) or not Decimal(str(value)).is_finite():
        raise ValueError(f"{name} must be a number")
    return Decimal(str(value))


def stress(terms: dict[str, Any], sofr_pct: Decimal) -> dict[str, float]:
    """Dollar amounts are in the ledger's units (USD millions)."""
    t = {name: _amount(terms, name) for name in TERMS}
    if t["senior_debt"] <= 0 or t["ebitda"] <= 0 or min(t.values()) < 0:
        raise ValueError("terms must not be negative, and EBITDA and senior debt must be above zero")
    rate = sofr_pct + t["senior_spread_bps"] / 100
    service = t["senior_debt"] * (rate + t["senior_amort_pct"]) / 100 + t["junior_debt"] * t["junior_coupon_pct"] / 100
    if service <= 0:
        raise ValueError("debt service must be above zero")
    cash = t["ebitda"] - t["capex"]
    value = t["ebitda"] * t["ev_multiple"]
    senior = min(value, t["senior_debt"])
    junior = min(value - senior, t["junior_debt"])
    return {
        "senior_rate_pct": round(float(rate), 4),
        "dscr": round(float(cash / service), 4),
        "net_cash_flow": round(float(cash - service), 4),
        "enterprise_value": round(float(value), 4),
        "senior_recovery_pct": round(float(senior / t["senior_debt"] * 100), 2),
        "junior_recovery_pct": round(float(junior / t["junior_debt"] * 100), 2) if t["junior_debt"] else None,
    }


def run(ledger_id: str, root: Path = LEDGERS) -> dict[str, Any]:
    match = LEDGER_ID.fullmatch(ledger_id)
    if not match:
        raise ValueError("ledger ID must look like BLTC-2026-12-23")
    obligor, day = match.groups()
    path = root / f"{obligor}.json"
    if not path.is_file():
        raise ValueError(f"no stress ledger for {obligor}")
    raw = path.read_bytes()
    doc = json.loads(raw)
    sessions = doc["sessions"]
    if day not in sessions:
        raise ValueError(f"{obligor} has no session for {day}; latest is {max(sessions)}")
    earlier = [d for d in sessions if d < day]
    if not earlier:
        raise ValueError(f"{obligor} has no session before {day} to compare with")
    prior = max(earlier)
    sofr = {d: _amount(sessions[d], "sofr_pct") for d in (day, prior)}
    oas = {d: _amount(sessions[d], "hy_oas_bps") for d in (day, prior)}
    return {
        "ledger_id": ledger_id, "obligor": obligor, "session": day, "prior_session": prior,
        "jsonLogic_version": VERSION, "ledger_sha256": hashlib.sha256(raw).hexdigest(), "sources": doc["sources"],
        "terms_label": doc["terms_label"], "sofr_pct": float(sofr[day]), "hy_oas_bps": float(oas[day]),
        "sofr_change_bps": float((sofr[day] - sofr[prior]) * 100), "hy_oas_change_bps": float(oas[day] - oas[prior]),
        "later_sessions": sorted(d for d in sessions if d > day),
        "current": stress(doc["terms"], sofr[day]), "prior": stress(doc["terms"], sofr[prior]),
    }


def render(result: dict[str, Any], full: bool = False) -> str:
    now, was = result["current"], result["prior"]
    lines = [
        f"| {result['terms_label']} | vs. | SOFR | HY OAS | First-lien rate | DSCR | Cash after debt service |",
        "|---|---|---|---|---|---|---|",
        f"| {result['obligor']} {result['session']} | {result['prior_session']} "
        f"| {result['sofr_pct']:.2f}% ({result['sofr_change_bps']:+.0f} bps) | {result['hy_oas_bps']:.0f} bps ({result['hy_oas_change_bps']:+.0f}) "
        f"| {now['senior_rate_pct']:.2f}% | {now['dscr']:.3f}x ({now['dscr'] - was['dscr']:+.3f}) "
        f"| {_usd(now['net_cash_flow'])} ({now['net_cash_flow'] - was['net_cash_flow']:+.2f}) |",
    ]
    if full:
        junior = "n/a" if now["junior_recovery_pct"] is None else f"{now['junior_recovery_pct']:.2f}%"
        lines += ["", "| Enterprise value | First-lien recovery | Notes recovery |", "|---|---|---|",
                  f"| {_usd(now['enterprise_value'])} | {now['senior_recovery_pct']:.2f}% | {junior} |"]
    lines += ["", f"SOFR and HY OAS are [OBSERVED]: {result['sources']['sofr_pct']}, {result['sources']['hy_oas_bps']}. "
              f"The rest is calculated by {result['jsonLogic_version']} from ledger sha256:{result['ledger_sha256']}."]
    return "\n".join(lines)


def _usd(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.2f}M"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ledger", required=True, metavar="LEDGER_ID")
    parser.add_argument("--full", action="store_true", help="add the recovery waterfall")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run(args.ledger)
    except (KeyError, TypeError, ValueError) as exc:
        print(f"stress_engine: {exc}", file=sys.stderr)
        return 4
    print(json.dumps(result, indent=2) if args.json else render(result, args.full))
    return 0


if __name__ == "__main__":
    sys.exit(main())
