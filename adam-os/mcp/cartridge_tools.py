#!/usr/bin/env python3
"""ADAM OS Cartridge MCP server & deterministic financial math kernel.

Exposes frontend assets and PDIL-compliant deterministic kernels over MCP JSON-RPC 2.0 (stdio):
  - get_cartridge(name)
  - list_skins()
  - get_site_map()
  - run_deterministic_math(fn, params)  [creditWaterfall | barbellCarry | bsmGreeks]
  - emit_prov_trace(artifact)           [W3C PROV-O JSON-LD + SHA-256]

Pure stdlib Python — exact mathematical & SHA-256 parity with assets/js/deterministic-math.js & prov.js.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CARTRIDGES_DIR = REPO_ROOT / "assets" / "cartridges"
SKINS_DIR = REPO_ROOT / "assets" / "skins"
SITE_MAP_CANDIDATES = [
    REPO_ROOT / "_site" / "site_map.json",
    REPO_ROOT / "showcase" / "data" / "site_map.json",
]

MATH_VERSION = "adam.deterministic-math.v1"
PROV_VERSION = "adam.prov.v1"
EPISTEMIC_TAGS = ("LIVE_OBSERVED", "STRESS_SIM_TAIL", "FEED_REQ", "API_HYDRATE")
PROV_CONTEXT = {
    "prov": "http://www.w3.org/ns/prov#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "adam": "https://adamvangrover.github.io/adam/ns#",
    "prov:value": {"@id": "http://www.w3.org/ns/prov#value", "@type": "@json"},
}
SKINS_REGISTRY = [
    {"id": "cyber-retro", "label": "Cyber-Retro Terminal", "mode": "dark"},
    {"id": "bloomberg-pro", "label": "Bloomberg Pro", "mode": "dark"},
    {"id": "institutional-light", "label": "Institutional Light", "mode": "light"},
    {"id": "monochrome-ink", "label": "Monochrome Ink", "mode": "light"},
    {"id": "midnight-glass", "label": "Midnight Glass", "mode": "dark"},
]


def _js_round(x: float, dp: int = 4) -> float:
    if not math.isfinite(x):
        return x
    factor = 10 ** dp
    return math.floor((x + sys.float_info.epsilon) * factor + 0.5) / factor


def _num(v: Any, name: str) -> float:
    n = float(v)
    if not math.isfinite(n):
        raise ValueError(f"AdamMath: '{name}' must be a finite number")
    return n


def _erf_as(x: float) -> float:
    """Abramowitz & Stegun 7.1.26 — matches assets/js/deterministic-math.js exactly."""
    sign = -1.0 if x < 0 else 1.0
    a = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592
    ) * t * math.exp(-a * a)
    return sign * y


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + _erf_as(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def credit_waterfall(p: dict[str, Any]) -> dict[str, Any]:
    ebitda = _num(p["ebitda"], "ebitda")
    capex = _num(p.get("capex", 0), "capex")
    senior_debt = _num(p["seniorDebt"], "seniorDebt")
    mezz_debt = _num(p.get("mezzDebt", 0), "mezzDebt")
    sofr_pct = _num(p["sofrPct"], "sofrPct")
    spread_bps = _num(p["seniorSpreadBps"], "seniorSpreadBps")
    mezz_coupon_pct = _num(p.get("mezzCouponPct", 0), "mezzCouponPct")
    amort_pct = _num(p.get("amortPct", 0), "amortPct")
    haircut_pct = _num(p.get("ebitdaHaircutPct", 0), "ebitdaHaircutPct")
    rate_shock_bps = _num(p.get("rateShockBps", 0), "rateShockBps")

    stressed_ebitda = ebitda * (1.0 - haircut_pct / 100.0)
    senior_apr_pct = sofr_pct + rate_shock_bps / 100.0 + spread_bps / 100.0
    cfads = stressed_ebitda - capex
    senior_interest = senior_debt * senior_apr_pct / 100.0
    senior_amort = senior_debt * amort_pct / 100.0
    mezz_interest = mezz_debt * mezz_coupon_pct / 100.0
    senior_service = senior_interest + senior_amort
    total_service = senior_service + mezz_interest
    total_debt = senior_debt + mezz_debt

    remaining = cfads
    steps: list[dict[str, Any]] = []
    for label, due in (
        ("SENIOR_INTEREST", senior_interest),
        ("SENIOR_AMORTIZATION", senior_amort),
        ("MEZZ_INTEREST", mezz_interest),
    ):
        paid = max(0.0, min(remaining, due))
        remaining -= paid
        steps.append({
            "tier": label,
            "due": _js_round(due, 4),
            "paid": _js_round(paid, 4),
            "shortfall": _js_round(due - paid, 4),
            "residual": _js_round(remaining, 4),
        })
    steps.append({
        "tier": "EQUITY_RESIDUAL",
        "due": 0,
        "paid": _js_round(max(0.0, remaining), 4),
        "shortfall": 0,
        "residual": _js_round(remaining, 4),
    })

    dscr = cfads / total_service if total_service > 0 else math.inf
    senior_dscr = cfads / senior_service if senior_service > 0 else math.inf
    interest_sum = senior_interest + mezz_interest
    return {
        "version": MATH_VERSION,
        "cfads": _js_round(cfads, 4),
        "stressedEbitda": _js_round(stressed_ebitda, 4),
        "seniorAprPct": _js_round(senior_apr_pct, 4),
        "blendedAprPct": _js_round(interest_sum / total_debt * 100.0, 4) if total_debt > 0 else 0,
        "seniorDebtService": _js_round(senior_service, 4),
        "totalDebtService": _js_round(total_service, 4),
        "dscr": _js_round(dscr, 4),
        "seniorDscr": _js_round(senior_dscr, 4),
        "leverage": _js_round(total_debt / stressed_ebitda, 4) if stressed_ebitda > 0 else math.inf,
        "interestCoverage": _js_round(stressed_ebitda / interest_sum, 4) if interest_sum > 0 else math.inf,
        "breach": dscr < 1.0,
        "waterfall": steps,
    }


def barbell_carry(p: dict[str, Any]) -> dict[str, Any]:
    notional = _num(p["notionalUsdM"], "notionalUsdM")
    wf = _num(p["frontWeight"], "frontWeight")
    wl = _num(p["longWeight"], "longWeight")
    if abs(wf + wl - 1.0) > 1e-9:
        raise ValueError("AdamMath: barbell weights must sum to 1")
    yf = _num(p["frontYieldPct"], "frontYieldPct")
    yl = _num(p["longYieldPct"], "longYieldPct")
    df = _num(p["frontDuration"], "frontDuration")
    dl = _num(p["longDuration"], "longDuration")
    shock = _num(p.get("shockBps", 0), "shockBps")

    blended = wf * yf + wl * yl
    duration = wf * df + wl * dl
    carry = notional * blended / 100.0
    dv01 = notional * 1e6 * duration * 0.0001
    shock_pnl = -duration * (shock / 10000.0) * notional
    breakeven = blended * 100.0 / duration if duration > 0 else 0.0
    return {
        "version": MATH_VERSION,
        "frontWeight": wf,
        "longWeight": wl,
        "blendedYieldPct": _js_round(blended, 4),
        "durationYears": _js_round(duration, 4),
        "annualCarryUsdM": _js_round(carry, 4),
        "dv01Usd": _js_round(dv01, 2),
        "shockPnlUsdM": _js_round(shock_pnl, 4),
        "netUsdM": _js_round(carry + shock_pnl, 4),
        "breakevenShockBps": _js_round(breakeven, 2),
    }


def bsm_greeks(p: dict[str, Any]) -> dict[str, Any]:
    s = _num(p["spot"], "spot")
    k = _num(p["strike"], "strike")
    r = _num(p["rate"], "rate")
    v = _num(p["vol"], "vol")
    t = _num(p["tenorYears"], "tenorYears")
    opt_type = "put" if p.get("type") == "put" else "call"
    if s <= 0 or k <= 0 or v <= 0 or t <= 0:
        raise ValueError("AdamMath: spot, strike, vol and tenor must be > 0")
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (r + 0.5 * v * v) * t) / (v * sqrt_t)
    d2 = d1 - v * sqrt_t
    disc = math.exp(-r * t)
    if opt_type == "call":
        price = s * _norm_cdf(d1) - k * disc * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta = (-s * _norm_pdf(d1) * v / (2.0 * sqrt_t) - r * k * disc * _norm_cdf(d2)) / 365.0
    else:
        price = k * disc * _norm_cdf(-d2) - s * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta = (-s * _norm_pdf(d1) * v / (2.0 * sqrt_t) + r * k * disc * _norm_cdf(-d2)) / 365.0
    gamma = _norm_pdf(d1) / (s * v * sqrt_t)
    vega = s * _norm_pdf(d1) * sqrt_t / 100.0
    return {
        "version": MATH_VERSION,
        "type": opt_type,
        "d1": _js_round(d1, 6),
        "d2": _js_round(d2, 6),
        "price": _js_round(price, 4),
        "delta": _js_round(delta, 6),
        "gamma": _js_round(gamma, 6),
        "vega": _js_round(vega, 6),
        "theta": _js_round(theta, 6),
    }


def _canonical_json(value: Any) -> str:
    """Matches assets/js/prov.js canonicalize() for identical SHA-256 digests."""
    if value is None or isinstance(value, (bool, str)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return json.dumps("Infinity" if value > 0 else ("-Infinity" if value < 0 else "NaN"))
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ",".join(_canonical_json(v) for v in value) + "]"
    if isinstance(value, dict):
        items = [f"{json.dumps(str(k), ensure_ascii=False)}:{_canonical_json(value[k])}" for k in sorted(value)]
        return "{" + ",".join(items) + "}"
    return json.dumps(str(value), ensure_ascii=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _slug(s: str) -> str:
    return re.sub(r"^-|-$", "", re.sub(r"[^a-z0-9]+", "-", (s or "unnamed").lower()))


# ---- MCP Tool Functions ----

def get_cartridge(name: str = "finance-macro") -> dict[str, Any]:
    safe = Path(name).stem
    path = CARTRIDGES_DIR / f"{safe}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Cartridge not found: {safe}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_skins() -> dict[str, Any]:
    css_files = sorted(p.name for p in SKINS_DIR.glob("*") if p.is_file()) if SKINS_DIR.is_dir() else []
    return {"skins": SKINS_REGISTRY, "assets": css_files, "count": len(SKINS_REGISTRY)}


def get_site_map() -> dict[str, Any]:
    for cand in SITE_MAP_CANDIDATES:
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
    return {"pages": [], "note": "Run `adam build-site` to generate _site/site_map.json"}


def run_deterministic_math(fn: str, params: dict[str, Any]) -> dict[str, Any]:
    dispatch = {
        "creditWaterfall": credit_waterfall,
        "credit_waterfall": credit_waterfall,
        "barbellCarry": barbell_carry,
        "barbell_carry": barbell_carry,
        "bsmGreeks": bsm_greeks,
        "bsm_greeks": bsm_greeks,
    }
    if fn not in dispatch:
        raise ValueError(f"Unsupported deterministic math fn '{fn}'. Allowed: {sorted(dispatch)}")
    return dispatch[fn](params)


def emit_prov_trace(artifact: dict[str, Any]) -> dict[str, Any]:
    tag = artifact.get("epistemicTag") or artifact.get("epistemic") or "API_HYDRATE"
    if tag not in EPISTEMIC_TAGS:
        raise ValueError(f"Unknown epistemicTag '{tag}'. Expected one of {EPISTEMIC_TAGS}")
    deterministic = bool(artifact.get("deterministic", False))
    now = "1970-01-01T00:00:00Z" if deterministic else datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    inputs = artifact.get("inputs", {})
    outputs = artifact.get("outputs", artifact)
    in_hash = _digest(inputs)
    out_hash = _digest(outputs)
    activity = str(artifact.get("activity") or "cartridge-artifact")
    agent = str(artifact.get("agent") or "adam-os-mcp")
    activity_id = f"adam:activity/{_slug(activity)}/{out_hash[:12]}"
    agent_id = f"adam:agent/{_slug(agent)}"
    in_entity = f"adam:entity/input/{in_hash[:16]}"
    out_entity = f"adam:entity/output/{out_hash[:16]}"
    trace_hash = _digest({"a": activity_id, "i": in_hash, "o": out_hash})
    return {
        "@context": PROV_CONTEXT,
        "@id": f"adam:trace/{trace_hash[:24]}",
        "adam:version": PROV_VERSION,
        "adam:jsonLogicVersion": artifact.get("jsonLogicVersion"),
        "adam:epistemicTag": tag,
        "adam:sha256": out_hash,
        "@graph": [
            {"@id": agent_id, "@type": "prov:SoftwareAgent", "prov:label": agent},
            {
                "@id": activity_id,
                "@type": "prov:Activity",
                "prov:startedAtTime": {"@value": artifact.get("startedAt", now), "@type": "xsd:dateTime"},
                "prov:endedAtTime": {"@value": artifact.get("endedAt", now), "@type": "xsd:dateTime"},
                "prov:wasAssociatedWith": {"@id": agent_id},
                "prov:used": {"@id": in_entity},
            },
            {"@id": in_entity, "@type": "prov:Entity", "adam:sha256": in_hash},
            {
                "@id": out_entity,
                "@type": "prov:Entity",
                "adam:sha256": out_hash,
                "prov:wasGeneratedBy": {"@id": activity_id},
                "prov:wasAttributedTo": {"@id": agent_id},
            },
        ],
    }


TOOLS_SCHEMA = [
    {"name": "get_cartridge", "description": "Load a shared ADAM OS JSON cartridge by name (default: finance-macro).", "inputSchema": {"type": "object", "properties": {"name": {"type": "string", "default": "finance-macro"}}}},
    {"name": "list_skins", "description": "List the 5 ADAM OS skins and CSS/JS asset files.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "get_site_map", "description": "Return the built Pages site_map.json index.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "run_deterministic_math", "description": "Run PDIL deterministic financial math (creditWaterfall, barbellCarry, bsmGreeks).", "inputSchema": {"type": "object", "required": ["fn", "params"], "properties": {"fn": {"type": "string", "enum": ["creditWaterfall", "barbellCarry", "bsmGreeks"]}, "params": {"type": "object"}}}},
    {"name": "emit_prov_trace", "description": "Emit a W3C PROV-O JSON-LD provenance trace with SHA-256 digest.", "inputSchema": {"type": "object", "required": ["artifact"], "properties": {"artifact": {"type": "object"}}}},
]


def _handle_rpc(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05", "serverInfo": {"name": "adam-cartridge-mcp", "version": "1.0.0"}, "capabilities": {"tools": {}, "resources": {}}}
    elif method == "tools/list":
        result = {"tools": TOOLS_SCHEMA}
    elif method == "resources/list":
        result = {"resources": [{"uri": "adam://cartridge/finance-macro", "name": "Finance Macro Cartridge", "mimeType": "application/json"}, {"uri": "adam://skins", "name": "ADAM OS Skins", "mimeType": "application/json"}]}
    elif method == "resources/read":
        uri = params.get("uri", "")
        payload = get_cartridge("finance-macro") if "cartridge" in uri else list_skins()
        result = {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(payload)}]}
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if name == "get_cartridge":
                out = get_cartridge(args.get("name", "finance-macro"))
            elif name == "list_skins":
                out = list_skins()
            elif name == "get_site_map":
                out = get_site_map()
            elif name == "run_deterministic_math":
                out = run_deterministic_math(args["fn"], args["params"])
            elif name == "emit_prov_trace":
                out = emit_prov_trace(args["artifact"])
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {name}"}}
            result = {"content": [{"type": "text", "text": json.dumps(out, sort_keys=True)}]}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}
    else:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def serve_stdio() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n")
            sys.stdout.flush()
            continue
        resp = _handle_rpc(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ADAM OS Cartridge MCP server")
    parser.add_argument("--list-tools", action="store_true", help="print tools/list JSON and exit")
    args = parser.parse_args(argv)
    if args.list_tools:
        print(json.dumps({"tools": TOOLS_SCHEMA}, indent=2))
        return 0
    serve_stdio()
    return 0


if __name__ == "__main__":
    sys.exit(main())
