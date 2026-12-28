"""Covenant tests and the EBITDA cushion before each one is breached, from a ruleset in assets/covenants/."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.adam.core.adapters.local import JsonLogicKernel
from src.adam.core.tools.common import REPO_ROOT, ToolInputError, as_float, file_sha256, number, prov

COVENANTS_DIR = REPO_ROOT / "assets" / "covenants"
LEVERAGE = ("leverage", "net_leverage", "first_lien_net_leverage")
COVERAGE = ("fccr", "dscr")
ONE = Decimal(1)


def _threshold(rule: Any) -> tuple[str, str, Decimal]:
    try:
        ((op, (var, level)),) = rule.items()
        metric = var["var"]
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ToolInputError("each covenant rule must compare one metric with one level") from None
    if (op, metric in LEVERAGE, metric in COVERAGE) not in (("<=", True, False), (">=", False, True)):
        raise ToolInputError(f"unsupported covenant rule: {op} {metric}")
    level = number(level, f"{metric} level")
    if level == 0:
        raise ToolInputError(f"{metric} level must be above zero")
    return op, metric, level


def _capped_addbacks(ebitda: Decimal, addbacks: Decimal, cap: dict[str, Any] | None) -> Decimal:
    if cap is None or not addbacks:
        return addbacks
    pct = number(cap.get("pct"), "addback_cap.pct")
    if cap.get("basis") == "before_addbacks":
        return min(addbacks, ebitda * pct)
    if cap.get("basis") == "after_addbacks" and pct < 1:
        return min(addbacks, ebitda * pct / (ONE - pct))
    raise ToolInputError("addback_cap.basis must be before_addbacks or after_addbacks (pct below 1)")


def covenant_headroom(ebitda: Any, total_debt: Any, interest_expense: Any, ruleset_id: str, *, addbacks: Any = 0,
                      cash: Any = 0, first_lien_debt: Any = None, debt_service: Any = None,
                      covenants_dir: Path = COVENANTS_DIR) -> dict[str, Any]:
    """Return PASS, HOLD or FAIL. A missing ruleset or input holds; it never passes."""
    inputs = dict(ebitda=ebitda, total_debt=total_debt, interest_expense=interest_expense, addbacks=addbacks, cash=cash,
                  first_lien_debt=first_lien_debt, debt_service=debt_service, ruleset_id=ruleset_id)
    base = number(ebitda, "ebitda", minimum=None)
    debt, interest = number(total_debt, "total_debt"), number(interest_expense, "interest_expense")
    out: dict[str, Any] = {
        "fccr": as_float(base / interest, 4) if interest else None,
        "leverage": as_float(debt / base, 4) if base > 0 else None,
        "covenant_ruleset_id": ruleset_id, "status": "HOLD", "ebitda_cushion_pct": None, "hitl_required": True,
    }

    def hold(reason: str) -> dict[str, Any]:
        return {**out, "reason": reason, "prov_o_audit_trail": prov("covenant_headroom_calc", inputs, [])}

    path = covenants_dir / f"{ruleset_id}.json"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", ruleset_id) or not path.is_file():
        return hold("covenant ruleset not found in assets/covenants")
    if base <= 0:
        return {**hold("EBITDA is not positive"), "status": "FAIL"}
    try:
        ruleset = json.loads(path.read_text(encoding="utf-8"))
        if ruleset.get("ruleset_id") != ruleset_id or not ruleset.get("rules"):
            raise ToolInputError("ruleset has no rules or the wrong ruleset_id")
        adjusted = base + _capped_addbacks(base, number(addbacks, "addbacks"), ruleset.get("addback_cap"))
        netted = number(cash, "cash")
        if ruleset.get("cash_netting_cap") is not None:
            netted = min(netted, number(ruleset["cash_netting_cap"], "cash_netting_cap"))
        # Each metric is numerator / EBITDA (leverage) or EBITDA / charge (coverage).
        amounts: dict[str, Decimal | None] = {
            "leverage": debt, "net_leverage": max(debt - netted, Decimal(0)),
            "first_lien_net_leverage": None if first_lien_debt is None
            else max(number(first_lien_debt, "first_lien_debt") - netted, Decimal(0)),
            "fccr": interest, "dscr": None if debt_service is None else number(debt_service, "debt_service"),
        }
        kernel, tests, cushions = JsonLogicKernel(), [], []
        for name, rule in ruleset["rules"].items():
            op, metric, level = _threshold(rule)
            amount = amounts[metric]
            if amount is None:
                raise ToolInputError(f"{metric} needs {'first_lien_debt' if metric in LEVERAGE else 'debt_service'}")
            if metric in COVERAGE and amount == 0:
                raise ToolInputError(f"{metric} needs a non-zero charge")
            value = amount / adjusted if op == "<=" else adjusted / amount
            breakeven = amount / level if op == "<=" else amount * level
            passed = kernel.evaluate(ruleset, name, {metric: float(value)})
            cushions.append(ONE - breakeven / adjusted)
            tests.append({"covenant": name, "metric": metric, "actual": as_float(value, 4), "level": as_float(level, 4),
                          "passed": bool(passed), "breach_ebitda": as_float(breakeven, 2),
                          "ebitda_cushion_pct": as_float(cushions[-1])})
        floor = number(ruleset.get("hitl_cushion_pct"), "hitl_cushion_pct")
    except (KeyError, TypeError, ValueError) as exc:
        return hold(str(exc))
    cushion = min(cushions)
    failed = not all(test["passed"] for test in tests)
    illustrative = bool(ruleset.get("illustrative"))
    thin = cushion < floor
    return {
        **out,
        "status": "FAIL" if failed else "HOLD" if thin or illustrative else "PASS",
        "reason": "covenant breached" if failed else "illustrative ruleset" if illustrative
        else f"EBITDA cushion is below {floor:.0%}" if thin else None,
        "adjusted_ebitda": as_float(adjusted, 2), "tests": tests, "ebitda_cushion_pct": as_float(cushion),
        "hitl_required": failed or thin or illustrative, "jsonLogic_version": ruleset["jsonLogic_version"],
        "prov_o_audit_trail": prov("covenant_headroom_calc", inputs, [f"assets/covenants/{path.name}", f"sha256:{file_sha256(path)}"]),
    }
