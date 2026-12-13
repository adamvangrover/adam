"""``system3_quant`` side of the ``QuantServiceKernel`` contract (``POST /v1/pdil/evaluate``).

Framework-free so it is testable without FastAPI; ``src/api/routers/pdil.py`` only adapts it to HTTP.
Evaluation runs the same in-repo engine as the ``core`` profile (``JsonLogicKernel``); every rejection is a
non-200 status, which the client turns into a Layer 0 FAIL.
"""

from __future__ import annotations

from typing import Any, Mapping

from src.adam.core.adapters.local import JsonLogicKernel


def evaluate_request(payload: Any) -> tuple[int, dict[str, Any]]:
    if not isinstance(payload, Mapping):
        return 400, {"detail": "body must be a JSON object"}
    version, rule = payload.get("jsonLogic_version"), payload.get("rule")
    ruleset, data = payload.get("ruleset"), payload.get("data")
    if not (isinstance(version, str) and version and isinstance(rule, str) and rule
            and isinstance(ruleset, Mapping) and isinstance(data, Mapping)):
        return 400, {"detail": "need string jsonLogic_version and rule, object ruleset and data"}
    if ruleset.get("jsonLogic_version") != version:
        return 422, {"detail": f"ruleset is {ruleset.get('jsonLogic_version')!r}, request names {version!r}"}
    try:
        result = JsonLogicKernel().evaluate(ruleset, rule, data)
    except (KeyError, ValueError) as exc:
        return 422, {"detail": f"{type(exc).__name__}: {exc}"}
    return 200, {"jsonLogic_version": version, "rule": rule, "result": result}
