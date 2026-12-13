"""``system3_quant`` side of the ``QuantServiceKernel`` contract (``POST /v1/pdil/evaluate``).

Framework-free so it is testable without FastAPI; ``src/api/routers/pdil.py`` only adapts it to HTTP.
Only a ruleset identical to the version pinned in ``config/trusted_manifest.json`` (``adam verify``) is evaluated,
and with the service's own verified copy: caller-supplied JSONLogic can call Python methods (``method``) and grow
without bound (``reduce``/``cat``). Evaluation runs the ``core`` engine (``JsonLogicKernel``); every rejection is a
non-200 status, which the client turns into a Layer 0 FAIL. Rejection details never echo exception text.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

from src.adam.core.adapters.local import JsonLogicKernel
from src.adam.core.verify import MANIFEST, REPO_ROOT, sha256_file

Pinned = Callable[[str], "Mapping[str, Any] | None"]


def pinned_ruleset(version: str, manifest: Path = MANIFEST, root: Path = REPO_ROOT) -> dict[str, Any] | None:
    """The pinned ruleset for ``version`` if its file still matches the manifest digest, else ``None``."""
    try:
        entry = (json.loads(manifest.read_text(encoding="utf-8")).get("pdil_rulesets") or {}).get(version)
        if not isinstance(entry, Mapping) or not isinstance(entry.get("path"), str):
            return None
        path = root / entry["path"]
        if sha256_file(path) != entry.get("sha256"):
            return None
        ruleset = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError):
        return None
    return ruleset if isinstance(ruleset, dict) and ruleset.get("jsonLogic_version") == version else None


def evaluate_request(payload: Any, pinned: Pinned = pinned_ruleset) -> tuple[int, dict[str, Any]]:
    if not isinstance(payload, Mapping):
        return 400, {"detail": "body must be a JSON object"}
    version, rule = payload.get("jsonLogic_version"), payload.get("rule")
    ruleset, data = payload.get("ruleset"), payload.get("data")
    if not (isinstance(version, str) and version and isinstance(rule, str) and rule
            and isinstance(ruleset, Mapping) and isinstance(data, Mapping)):
        return 400, {"detail": "need string jsonLogic_version and rule, object ruleset and data"}
    if ruleset.get("jsonLogic_version") != version:
        return 422, {"detail": "ruleset version does not match the request"}
    trusted = pinned(version)
    if trusted is None or trusted != ruleset:
        return 422, {"detail": "ruleset is not the pinned PDIL ruleset for this version"}
    try:
        result = JsonLogicKernel().evaluate(trusted, rule, data)
    except KeyError:
        return 422, {"detail": "unknown rule or missing input variable"}
    except ValueError:
        return 422, {"detail": "rule evaluation rejected"}
    return 200, {"jsonLogic_version": version, "rule": rule, "result": result}
