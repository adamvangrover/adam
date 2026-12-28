"""Deterministic order gate (ADAM-30). It decides whether an order may go out; it never sends one."""

from __future__ import annotations

import base64
import binascii
import fcntl
import json
import re
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from src.adam.core.adapters.local import FileHaltLatch, JsonLogicKernel
from src.adam.core.tools.common import REPO_ROOT, ToolInputError, as_float, canonical_sha256, file_sha256, number, prov

POLICY = REPO_ROOT / "assets" / "rules" / "trade_policy_v1.json"
LEDGER = REPO_ROOT / "state" / "policy_gate_ledger.jsonl"
ORDER_FIELDS = {"idempotency_key", "symbol", "side", "quantity", "limit_price", "currency"}
SIGNED_FIELDS = ("approver", "order_sha256", "approved_at", "sentinel_clearance")


def signing_bytes(envelope: dict[str, Any]) -> bytes:
    return canonical_sha256({field: envelope.get(field) for field in SIGNED_FIELDS}).encode("ascii")


def _order_notional(order: dict[str, Any]) -> Decimal:
    if set(order) != ORDER_FIELDS:
        raise ToolInputError(f"order must have exactly these fields: {', '.join(sorted(ORDER_FIELDS))}")
    if not isinstance(order["idempotency_key"], str) or not re.fullmatch(r"[A-Za-z0-9._:-]{8,128}", order["idempotency_key"]):
        raise ToolInputError("idempotency_key must be 8 to 128 letters, digits or . _ : -")
    if order["side"] not in ("BUY", "SELL") or order["currency"] != "USD" or not order["symbol"]:
        raise ToolInputError("order needs a symbol, side BUY or SELL, and currency USD")
    notional = number(order["quantity"], "quantity") * number(order["limit_price"], "limit_price")
    if notional == 0:
        raise ToolInputError("order notional must be above zero")
    return notional


def _check_signature(envelope: dict[str, Any], order_sha256: str, policy: dict[str, Any], now: datetime) -> None:
    key = policy["approvers"].get(envelope.get("approver"))
    if not key:
        raise ToolInputError("approver has no public key in the policy")
    try:
        public = Ed25519PublicKey.from_public_bytes(base64.b64decode(key, validate=True))
        public.verify(base64.b64decode(envelope["signature"], validate=True), signing_bytes(envelope))
        age = (now - datetime.fromisoformat(envelope["approved_at"])).total_seconds()
    except (InvalidSignature, KeyError, TypeError, ValueError, binascii.Error):
        raise ToolInputError("approval signature is invalid") from None
    if envelope.get("order_sha256") != order_sha256:
        raise ToolInputError("approval is for a different order")
    if not 0 <= age <= policy["max_approval_age_seconds"]:
        raise ToolInputError("approval has expired or is dated in the future")


def policy_gate_check(order: dict[str, Any], approval: dict[str, Any] | None, *, policy_path: Path = POLICY,
                      ledger_path: Path = LEDGER, now: datetime | None = None, halt: Any = None) -> dict[str, Any]:
    """ALLOW uses up the idempotency key. ESCALATE_HITL means only a signature is missing. Anything else blocks."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    order_sha = canonical_sha256(order)
    result: dict[str, Any] = {"decision": "BLOCK_UNAUTHORIZED", "order_sha256": order_sha, "reason": None}

    def done(decision: str, reason: str | None) -> dict[str, Any]:
        out = {**result, "decision": decision, "reason": reason,
               "prov_o_audit_trail": prov("policy_gate_check", [order, approval], [str(policy_path.name)])}
        return {**out, "prov_o_sha256": canonical_sha256(out)}

    try:
        if (halt or FileHaltLatch(REPO_ROOT / ".adam_halt")).is_halted():
            return done("BLOCK_UNAUTHORIZED", "kill latch is active")
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        notional = _order_notional(order)
        result.update(jsonLogic_version=policy["jsonLogic_version"], policy_sha256=file_sha256(policy_path),
                      notional_usd=as_float(notional, 2))
        kernel = JsonLogicKernel()
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a+", encoding="utf-8") as ledger:
            fcntl.flock(ledger, fcntl.LOCK_EX)
            ledger.seek(0)
            used = [json.loads(line) for line in ledger.read().splitlines()]
            if any(row["idempotency_key"] == order["idempotency_key"] for row in used):
                return done("BLOCK_UNAUTHORIZED", "idempotency_key was already used")
            today = sum((Decimal(row["notional_usd"]) for row in used if row["at"][:10] == now.date().isoformat()), Decimal(0))
            facts = {"notional_usd": float(notional), "daily_notional_usd": float(today + notional), "limits": policy["limits"]}
            for rule, limit in (("within_order_limit", "max_order_notional_usd"), ("within_daily_limit", "max_daily_notional_usd")):
                number(policy["limits"][limit], f"policy limit {limit}")
                if kernel.evaluate(policy, rule, facts) is not True:
                    return done("BLOCK_UNAUTHORIZED", f"order fails {rule}")
            if not approval:
                return done("ESCALATE_HITL", "order needs a signed approval")
            _check_signature(approval, order_sha, policy, now)
            if kernel.evaluate(policy, "sentinel_clear", {"sentinel_clearance": approval["sentinel_clearance"]}) is not True:
                return done("BLOCK_UNAUTHORIZED", "AFOS-SNT-01 has not cleared this order")
            ledger.write(json.dumps({"idempotency_key": order["idempotency_key"], "order_sha256": order_sha,
                                     "notional_usd": str(notional), "approver": approval["approver"],
                                     "at": now.isoformat()}, sort_keys=True) + "\n")
            ledger.flush()
            return done("ALLOW", None)
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as exc:
        return done("BLOCK_UNAUTHORIZED", str(exc))
