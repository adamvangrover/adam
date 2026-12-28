"""Absolute-priority recovery and private-fund carry waterfalls in exact decimal arithmetic."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from itertools import groupby
from typing import Any

from src.adam.core.tools.common import ToolInputError, as_float, number, prov

ZERO, ONE = Decimal(0), Decimal(1)


def _fraction(value: Any, name: str) -> Decimal:
    parsed = number(value, name)
    if parsed > 1:
        raise ToolInputError(f"{name} must be a fraction between 0 and 1")
    return parsed


def apr_waterfall(enterprise_values: dict[str, Any], tranches: list[dict[str, Any]], *, admin_claims: Any = 0,
                  collateral_leakage_pct: Any = 0) -> dict[str, Any]:
    """Pay tranches in priority order (1 first) under each EV case; equal priorities share pro rata by claim."""
    if not enterprise_values or not tranches:
        raise ToolInputError("enterprise_values and tranches must not be empty")
    admin, leakage = number(admin_claims, "admin_claims"), _fraction(collateral_leakage_pct, "collateral_leakage_pct")
    rows = []
    for tranche in tranches:
        name, priority = tranche.get("name"), tranche.get("priority")
        if not name or type(priority) is not int or priority < 1:
            raise ToolInputError("each tranche needs a name and a whole-number priority from 1")
        claim = number(tranche.get("claim"), f"{name} claim")
        if claim == 0:
            raise ToolInputError(f"{name} claim must be above zero")
        rows.append((priority, name, claim))
    if len({row[1] for row in rows}) != len(rows):
        raise ToolInputError("tranche names must be unique")
    rows.sort(key=lambda row: row[0])
    cases = {}
    for case, raw in enterprise_values.items():
        gross = number(raw, f"enterprise_values.{case}")
        after_leakage = gross * (ONE - leakage)
        admin_paid = min(after_leakage, admin)
        left, recoveries = after_leakage - admin_paid, []
        for priority, group in groupby(rows, key=lambda row: row[0]):
            members = list(group)
            owed = sum((claim for _, _, claim in members), ZERO)
            share = min(left / owed, ONE)
            for _, name, claim in members:
                recoveries.append({"tranche": name, "priority": priority, "claim": as_float(claim),
                                   "recovered": as_float(claim * share), "recovery_pct": as_float(share),
                                   "lgd_pct": as_float(ONE - share)})
            left -= owed * share
        cases[case] = {"enterprise_value": as_float(gross), "leakage": as_float(gross - after_leakage),
                       "admin_paid": as_float(admin_paid), "tranches": recoveries, "residual_to_equity": as_float(left)}
    inputs = [enterprise_values, tranches, admin_claims, collateral_leakage_pct]
    return {"status": "OK", "epistemic_class": "CALCULATED", "cases": cases, "prov_o_audit_trail": prov("apr_waterfall", inputs, [])}


def _split(cash: Decimal, hurdle: Decimal, lp_profit: Decimal, gp: Decimal, carry: Decimal,
           catch_up: Decimal) -> tuple[Decimal, Decimal, Decimal]:
    """Split one distribution into LP hurdle, GP catch-up and residual cash."""
    to_hurdle = min(cash, hurdle)
    cash -= to_hurdle
    if catch_up <= carry:
        return to_hurdle, ZERO, cash
    # Cash x for which gp + catch_up*x == carry * (total profit so far + x).
    needed = max((carry * (lp_profit + gp) - gp) / (catch_up - carry), ZERO)
    return to_hurdle, min(cash, needed), max(cash - needed, ZERO)


def carry_waterfall(cash_flows: list[dict[str, Any]], *, preferred_return: Any, carry: Any, catch_up: Any = 1,
                    as_of: str | None = None) -> dict[str, Any]:
    """Whole-fund (European) waterfall: capital plus annually compounded pref, GP catch-up, then the carry split.

    Each flow is {date, type: contribution|distribution, amount}. Actual/365; contributions precede same-day distributions.
    """
    pref, rate, catch = number(preferred_return, "preferred_return"), _fraction(carry, "carry"), _fraction(catch_up, "catch_up")
    if rate == 1:
        raise ToolInputError("carry must be below 1")
    flows = []
    for flow in cash_flows:
        if flow.get("type") not in ("contribution", "distribution"):
            raise ToolInputError("flow type must be contribution or distribution")
        try:
            when = date.fromisoformat(flow["date"])
        except (KeyError, TypeError, ValueError):
            raise ToolInputError("each flow needs an ISO date") from None
        flows.append((when, flow["type"] == "distribution", number(flow.get("amount"), "amount")))
    flows.sort(key=lambda row: row[:2])
    if not flows or flows[0][1]:
        raise ToolInputError("the first cash flow must be a contribution")
    try:
        end = date.fromisoformat(as_of) if as_of else flows[-1][0]
    except ValueError:
        raise ToolInputError("as_of must be an ISO date") from None
    if end < flows[-1][0]:
        raise ToolInputError("as_of is before the last cash flow")
    hurdle = contributed = lp = gp = ZERO
    previous, schedule = flows[0][0], []

    def grow(balance: Decimal, days: int) -> Decimal:
        return balance * (ONE + pref) ** (Decimal(days) / Decimal(365))

    for when, is_distribution, amount in flows:
        hurdle, previous = grow(hurdle, (when - previous).days), when
        if not is_distribution:
            contributed += amount
            hurdle += amount
            continue
        to_hurdle, catch_cash, rest = _split(amount, hurdle, max(lp + min(amount, hurdle) - contributed, ZERO), gp, rate, catch)
        gp_paid = catch_cash * catch + rest * rate
        hurdle -= to_hurdle
        lp += amount - gp_paid
        gp += gp_paid
        schedule.append({"date": when.isoformat(), "distributed": as_float(amount, 2), "to_capital_and_pref": as_float(to_hurdle, 2),
                         "catch_up": as_float(catch_cash, 2), "to_lp": as_float(amount - gp_paid, 2), "to_gp_carry": as_float(gp_paid, 2)})
    hurdle = grow(hurdle, (end - previous).days)
    allowed = max(lp + gp - contributed, ZERO) * rate
    clawback = min(gp, max(gp - allowed, hurdle, ZERO))
    inputs = [cash_flows, preferred_return, carry, catch_up, as_of]
    return {"status": "OK", "epistemic_class": "CALCULATED", "method": "whole-fund, annual compounding, actual/365",
            "contributed": as_float(contributed, 2), "lp_total": as_float(lp, 2), "gp_carry_total": as_float(gp, 2),
            "unpaid_capital_and_pref": as_float(hurdle, 2), "gp_clawback_due": as_float(clawback, 2),
            "schedule": schedule, "prov_o_audit_trail": prov("carry_waterfall", inputs, [])}


def management_fees(periods: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum basis x rate x days/365 less offsets for periods of {start, end, basis, annual_rate, offset?}; end is exclusive."""
    if not periods:
        raise ToolInputError("periods must not be empty")
    rows = []
    for period in periods:
        try:
            start, end = date.fromisoformat(period["start"]), date.fromisoformat(period["end"])
        except (KeyError, TypeError, ValueError):
            raise ToolInputError("each period needs ISO start and end dates") from None
        if end <= start or (rows and start < rows[-1][1]):
            raise ToolInputError("periods must be in order and must not overlap")
        gross = (number(period.get("basis"), "basis") * _fraction(period.get("annual_rate"), "annual_rate")
                 * Decimal((end - start).days) / Decimal(365))
        rows.append((start, end, gross, max(gross - number(period.get("offset", 0), "offset"), ZERO)))
    return {"status": "OK", "epistemic_class": "CALCULATED", "total_fee": as_float(sum((row[3] for row in rows), ZERO), 2),
            "periods": [{"start": str(s), "end": str(e), "gross_fee": as_float(g, 2), "net_fee": as_float(n, 2)} for s, e, g, n in rows],
            "prov_o_audit_trail": prov("management_fees", periods, [])}
