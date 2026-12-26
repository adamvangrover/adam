"""JSON-RPC 2.0 deterministic adapter over jsonLogic + rust_ext (read-only)."""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Any, Final

from json_logic import jsonLogic

try:
    from adam_os.contexts.governance.engine import DeterministicPolicyEngine, FinancialContext
except ImportError:  # pragma: no cover - optional structlog dep
    DeterministicPolicyEngine = None  # type: ignore[assignment,misc]
    FinancialContext = None  # type: ignore[assignment,misc]

from . import otel_keys
from .contracts import CreditKernelRPCRequest, CreditKernelRPCResponse
from .prov_logger import ProvLogger

try:
    import rust_ext as _rust_ext
except ImportError:  # pragma: no cover - optional native wheel
    _rust_ext = None

LIVE_WRITES_ENABLED: Final[bool] = False


class RPCContractError(ValueError):
    """Raised when a JSON-RPC 2.0 request violates kernel contract invariants."""


def _require_finite_float(params: dict[str, Any], key: str) -> float:
    if key not in params or params[key] is None or isinstance(params[key], bool):
        raise RPCContractError(f"Missing or non-numeric required parameter: {key}")
    try:
        val = float(params[key])
    except (TypeError, ValueError) as exc:
        raise RPCContractError(f"Invalid numeric parameter {key!r}: {params[key]!r}") from exc
    if not math.isfinite(val):
        raise RPCContractError(f"Non-finite parameter rejected: {key}={val}")
    return val


class CreditKernelRPC:
    """Path B deterministic RPC boundary with live writes strictly disabled."""

    def __init__(
        self,
        *,
        boot_sha256: str,
        jsonlogic_version: str,
        prov_logger: ProvLogger,
        rules_payload: dict[str, Any] | None = None,
    ) -> None:
        self._boot_sha256 = boot_sha256
        self._jsonlogic_version = jsonlogic_version
        self._prov_logger = prov_logger
        self._rules_payload = dict(rules_payload or {})
        self._policy_engine = (
            DeterministicPolicyEngine(ruleset=self._rules_payload or None)
            if DeterministicPolicyEngine is not None
            else None
        )

    @property
    def live_writes_enabled(self) -> bool:
        return LIVE_WRITES_ENABLED

    @property
    def boot_sha256(self) -> str:
        return self._boot_sha256

    @property
    def jsonlogic_version(self) -> str:
        return self._jsonlogic_version

    def dispatch(self, request: CreditKernelRPCRequest) -> CreditKernelRPCResponse:
        """Validate envelope and execute deterministic PDIL calculation."""
        if not isinstance(request, CreditKernelRPCRequest):
            raise RPCContractError("Request must be a CreditKernelRPCRequest instance.")
        if request.boot_sha256 != self._boot_sha256:
            raise RPCContractError(
                f"boot_sha256 mismatch: expected {self._boot_sha256}, got {request.boot_sha256}"
            )
        if request.jsonlogic_version != self._jsonlogic_version:
            raise RPCContractError(
                f"jsonlogic_version mismatch: expected {self._jsonlogic_version}, got {request.jsonlogic_version}"
            )

        handlers = {
            "simulate_credit_risk": self._handle_simulate_credit_risk,
            "covenant_headroom_calculator": self._handle_covenant_headroom,
            "arbitration_calculator": self._handle_arbitration,
            "log_state_transition": self._handle_log_state_transition,
        }
        result, formula, input_refs, units, rounding = handlers[request.method](request.params)

        event_id = self._prov_logger.emit_activity(
            f"rpc.{request.method}",
            boot_sha256=self._boot_sha256,
            otel_attributes={
                otel_keys.GEN_AI_TOOL_NAME: request.method,
                otel_keys.ADAM_JSONLOGIC_VERSION: self._jsonlogic_version,
                otel_keys.ADAM_LIVE_WRITES_ENABLED: LIVE_WRITES_ENABLED,
            },
            used=input_refs,
            metadata={"request_id": request.request_id, "formula": formula, "result": result},
        )
        return CreditKernelRPCResponse(
            jsonrpc="2.0",
            request_id=request.request_id,
            result=result,
            formula=formula,
            input_refs=input_refs,
            units=units,
            rounding=rounding,
            jsonlogic_version=self._jsonlogic_version,
            prov_o_event_id=event_id,
        )

    def _handle_simulate_credit_risk(
        self, params: dict[str, Any]
    ) -> tuple[dict[str, Any], str, list[str], str, str]:
        pd = _require_finite_float(params, "pd")
        lgd = _require_finite_float(params, "lgd")
        ead = _require_finite_float(params, "ead")
        if not (0.0 <= pd <= 1.0) or not (0.0 <= lgd <= 1.0) or ead < 0.0:
            raise RPCContractError("Invalid simulate_credit_risk inputs: require 0<=pd,lgd<=1 and ead>=0.")
        expected_loss = round(float(jsonLogic({"*": [{"var": "pd"}, {"var": "lgd"}, {"var": "ead"}]},
                                              {"pd": pd, "lgd": lgd, "ead": ead})), 2)
        result: dict[str, Any] = {"expected_loss": expected_loss, "engine": "jsonLogic"}
        refs = ["params.pd", "params.lgd", "params.ead"]

        if "stress_factor" in params:
            sf = _require_finite_float(params, "stress_factor")
            if not (0.0 <= sf <= 1.0):
                raise RPCContractError("stress_factor must be in [0.0, 1.0] (drawdown shock fraction).")
            refs.append("params.stress_factor")
            if _rust_ext is not None:
                stressed = _rust_ext.apply_stress_scenario([ead], sf)[0]
                result["stressed_ead"] = round(float(stressed), 2)
                result["stressed_expected_loss"] = round(pd * lgd * float(stressed), 2)
                result["engine"] = "jsonLogic+rust_ext"
            else:
                stressed = ead * (1.0 - sf)
                result["stressed_ead"] = round(stressed, 2)
                result["stressed_expected_loss"] = round(pd * lgd * stressed, 2)

        if "asset_value_usd" in params and "total_debt_usd" in params:
            asset = _require_finite_float(params, "asset_value_usd")
            debt = _require_finite_float(params, "total_debt_usd")
            if asset <= 0.0 or debt < 0.0:
                raise RPCContractError("asset_value_usd must be > 0 and total_debt_usd >= 0.")
            rule_name = str(params.get("policy_rule", "default_credit_risk"))
            ltv = debt / asset
            if self._policy_engine is not None and FinancialContext is not None and rule_name in self._policy_engine.ruleset:
                ctx = FinancialContext(entity_id=str(params.get("entity_id", "lab-entity")),
                                       asset_value_usd=asset, total_debt_usd=debt)
                pr = self._policy_engine.evaluate(rule_name, ctx)
                result["ltv"] = round(ctx.ltv, 6)
                result["policy_rule"] = rule_name
                result["policy_passed"] = pr.passed
                refs.extend(["params.asset_value_usd", "params.total_debt_usd"])
            elif rule_name in self._rules_payload:
                rule_def = self._rules_payload[rule_name]
                rule_logic = rule_def.get("logic", rule_def) if isinstance(rule_def, dict) else rule_def
                result["ltv"] = round(ltv, 6)
                result["policy_rule"] = rule_name
                result["policy_passed"] = bool(jsonLogic(rule_logic, {"ltv": ltv}))
                refs.extend(["params.asset_value_usd", "params.total_debt_usd"])

        return result, "EL = PD * LGD * EAD", refs, "currency_usd", "2_decimals"

    def _handle_covenant_headroom(
        self, params: dict[str, Any]
    ) -> tuple[dict[str, Any], str, list[str], str, str]:
        actual = _require_finite_float(params, "actual_leverage")
        max_cov = _require_finite_float(params, "max_leverage")
        if max_cov <= 0.0:
            raise RPCContractError("max_leverage must be positive.")
        if actual < 0.0:
            raise RPCContractError("actual_leverage must be non-negative.")

        passed = bool(jsonLogic({"<=": [{"var": "actual_leverage"}, {"var": "max_leverage"}]},
                                {"actual_leverage": actual, "max_leverage": max_cov}))
        headroom_turns = round(max_cov - actual, 4)
        headroom_pct = round(((max_cov - actual) / max_cov) * 100.0, 2)
        result: dict[str, Any] = {
            "headroom_turns": headroom_turns,
            "headroom_pct": headroom_pct,
            "breached": not passed,
            "engine": "jsonLogic",
        }
        refs = ["params.actual_leverage", "params.max_leverage"]

        if "net_operating_income" in params or "debt_service" in params:
            noi = _require_finite_float(params, "net_operating_income")
            ds = _require_finite_float(params, "debt_service")
            if ds <= 0.0:
                raise RPCContractError("debt_service must be positive (divide-by-zero blocked).")
            min_dscr = _require_finite_float(params, "min_dscr") if "min_dscr" in params else 1.25
            dscr_pass = bool(
                jsonLogic(
                    {">=": [{"var": "noi"}, {"var": "required_noi"}]},
                    {"noi": Decimal(str(noi)), "required_noi": Decimal(str(min_dscr)) * Decimal(str(ds))},
                )
            )
            result["dscr"] = round(noi / ds, 4)
            result["dscr_breached"] = not dscr_pass
            refs.extend(["params.net_operating_income", "params.debt_service"])

        return (
            result,
            "headroom_turns = max_leverage - actual_leverage; headroom_pct = (headroom_turns / max_leverage) * 100",
            refs,
            "turns_and_percent",
            "4_decimals_turns_2_decimals_pct",
        )

    def _handle_arbitration(
        self, params: dict[str, Any]
    ) -> tuple[dict[str, Any], str, list[str], str, str]:
        arb_rule = self._rules_payload.get("arbitration_decision")
        if isinstance(arb_rule, dict) and "logic" in arb_rule and "layer0_status" in params:
            defaults = dict(arb_rule.get("defaults") or {})
            data = {
                "sentinel_alert": bool(params.get("sentinel_alert", False)),
                "layer0_status": str(params["layer0_status"]),
                "epistemic_violation": bool(params.get("epistemic_violation", False)),
                "pd_divergence_bps": float(params.get("pd_divergence_bps", 0.0)),
                "notch_delta": int(params.get("notch_delta", 0)),
                "lme_split": bool(params.get("lme_split", False)),
                "pdil_headroom_pct": float(params.get("pdil_headroom_pct", 100.0)),
                "input_mismatch": bool(params.get("input_mismatch", False)),
                "repair_cycle": int(params.get("repair_cycle", 0)),
                **defaults,
            }
            for override_key in ("policy_theta_bps", "narrow_headroom_floor_pct", "max_repair_cycles"):
                if override_key in params:
                    data[override_key] = params[override_key]
            decision = str(jsonLogic(arb_rule["logic"], data))
            if data["layer0_status"] != "PASS" and decision == "COMMIT_AUTO":
                decision = "ESCALATE_HITL"
            return (
                {"decision": decision, "engine": "jsonLogic", "inputs": data},
                "jsonLogic(rules.jsonLogic::arbitration_decision)",
                [f"params.{k}" for k in sorted(params.keys())],
                "arbitration_decision",
                "exact",
            )

        layer0 = str(params.get("layer0_verdict", "HOLD"))
        g = _require_finite_float(params, "grounding")
        r = _require_finite_float(params, "reasoning")
        eff = _require_finite_float(params, "learning")
        weighted = round(0.45 * g + 0.35 * r + 0.20 * eff, 2)
        multiplier = 1 if layer0 == "PASS" else 0
        final_score = round(weighted * multiplier, 2)
        return (
            {"weighted_score": weighted, "layer0_multiplier": multiplier, "final_score": final_score},
            "final = (1 if layer0 == PASS else 0) * (0.45*G + 0.35*R + 0.20*L)",
            ["params.layer0_verdict", "params.grounding", "params.reasoning", "params.learning"],
            "score_0_to_5",
            "2_decimals",
        )

    def _handle_log_state_transition(
        self, params: dict[str, Any]
    ) -> tuple[dict[str, Any], str, list[str], str, str]:
        from_state = str(params.get("from_state", ""))
        to_state = str(params.get("to_state", ""))
        if not from_state or not to_state:
            raise RPCContractError("from_state and to_state are required.")
        return (
            {"from_state": from_state, "to_state": to_state, "persisted_live": LIVE_WRITES_ENABLED},
            "transition(from_state -> to_state) [read_only_lab_log]",
            ["params.from_state", "params.to_state"],
            "state_label",
            "exact",
        )
