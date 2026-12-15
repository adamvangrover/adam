"""ADAM OS MCP Cartridge Tools — deterministic tools with zero LLM math.

Exposes:
- get_cartridge(cartridge_id="finance-macro")
- list_skins()
- get_site_map(site_dir="_site")
- run_deterministic_math(op, params)
- emit_prov_trace(action, payload, json_logic_version="pdil_v30.next.2026-11-25")
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CARTRIDGE_DIR = REPO_ROOT / "assets" / "cartridges"

SKINS: list[dict[str, str]] = [
    {"id": "obsidian-quant", "label": "Obsidian Quant", "mode": "dark"},
    {"id": "cyber-retro-95", "label": "Cyber Retro 95", "mode": "dark"},
    {"id": "swiss-editorial", "label": "Swiss Editorial", "mode": "light"},
    {"id": "phosphor-terminal", "label": "Phosphor Terminal", "mode": "dark"},
    {"id": "spatial-glass", "label": "Spatial Glass", "mode": "dark"},
]

BARBELL_PRESETS: dict[str, dict[str, float]] = {
    "65_35": {
        "notionalUsdM": 100.0,
        "frontWeight": 0.65,
        "longWeight": 0.35,
        "frontYieldPct": 4.35,
        "longYieldPct": 4.78,
        "frontDuration": 0.45,
        "longDuration": 15.8,
    },
    "75_25": {
        "notionalUsdM": 100.0,
        "frontWeight": 0.75,
        "longWeight": 0.25,
        "frontYieldPct": 4.35,
        "longYieldPct": 4.78,
        "frontDuration": 0.45,
        "longDuration": 15.8,
    },
}


def _round(x: float, dp: int = 4) -> float:
    return round(float(x), dp)


def get_cartridge(cartridge_id: str = "finance-macro", repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Load a shared CartridgeConfig JSON from assets/cartridges/."""
    safe_id = Path(cartridge_id).name.removesuffix(".json")
    path = repo_root / "assets" / "cartridges" / f"{safe_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Cartridge not found: {safe_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_skins() -> list[dict[str, str]]:
    """Return the 5 canonical ADAM OS skins."""
    return list(SKINS)


def get_site_map(site_dir: str = "_site", repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Read generated site_map.json if present, else return a graceful fallback map."""
    target = (repo_root / site_dir / "site_map.json").resolve()
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    return {
        "generated": False,
        "fallback": True,
        "featured": {
            "market_mayhem": "market-mayhem/",
            "fortress_hunt": "fortress-hunt/",
        },
        "surfaces": [
            {"id": "portal", "path": "adam_os_v31_1_portal.html", "archetype": "terminal"},
            {"id": "analytical-os", "path": "analytical-os/", "archetype": "react-app"},
        ],
    }


def _credit_waterfall(p: dict[str, Any]) -> dict[str, Any]:
    ebitda = float(p["ebitda"])
    capex = float(p["capex"])
    senior_debt = float(p["seniorDebt"])
    mezz_debt = float(p["mezzDebt"])
    sofr_pct = float(p["sofrPct"])
    senior_spread_bps = float(p["seniorSpreadBps"])
    mezz_coupon_pct = float(p["mezzCouponPct"])
    amort_pct = float(p["amortPct"])
    cash_taxes = float(p.get("cashTaxes", 0.0))
    min_dscr_covenant = float(p.get("minDscrCovenant", 1.0))
    haircut_pct = float(p.get("ebitdaHaircutPct", 0.0))
    rate_shock_bps = float(p.get("rateShockBps", 0.0))
    spread_shock_bps = float(p.get("spreadShockBps", 0.0))

    stressed_ebitda = ebitda * (1.0 - haircut_pct / 100.0)
    senior_apr_pct = sofr_pct + rate_shock_bps / 100.0 + (senior_spread_bps + spread_shock_bps) / 100.0
    cfads = stressed_ebitda - capex - cash_taxes
    senior_int = (senior_debt * senior_apr_pct) / 100.0
    senior_amort = (senior_debt * amort_pct) / 100.0
    mezz_int = (mezz_debt * mezz_coupon_pct) / 100.0
    total_service = senior_int + senior_amort + mezz_int
    total_debt = senior_debt + mezz_debt

    remaining = cfads
    waterfall: list[dict[str, Any]] = []
    for tier, due in (
        ("SENIOR_INTEREST", senior_int),
        ("SENIOR_AMORTIZATION", senior_amort),
        ("MEZZ_INTEREST", mezz_int),
    ):
        paid = max(0.0, min(remaining, due))
        remaining -= paid
        waterfall.append(
            {
                "tier": tier,
                "due": _round(due, 2),
                "paid": _round(paid, 2),
                "shortfall": _round(due - paid, 2),
                "residual": _round(remaining, 2),
            }
        )
    waterfall.append(
        {
            "tier": "EQUITY_RESIDUAL",
            "due": 0.0,
            "paid": _round(max(0.0, remaining), 2),
            "shortfall": 0.0,
            "residual": _round(remaining, 2),
        }
    )

    finite = math.isfinite(total_service) and math.isfinite(cfads)
    raw_dscr = (cfads / total_service) if total_service > 0 else (math.inf if cfads >= 0 else 0.0)
    dscr: float | str = 0.0 if not finite else (_round(raw_dscr, 3) if total_service > 0 else ("INF" if cfads >= 0 else 0.0))
    rounded_cov = _round(min_dscr_covenant, 3)
    breach = True if not finite else ((dscr < rounded_cov if isinstance(dscr, (int, float)) else False) if total_service > 0 else cfads < 0)

    return {
        "cfads": _round(cfads, 2),
        "stressedEbitda": _round(stressed_ebitda, 2),
        "seniorAprPct": _round(senior_apr_pct, 3),
        "totalDebtService": _round(total_service, 2),
        "dscr": dscr,
        "minDscrCovenant": rounded_cov,
        "leverage": _round(total_debt / stressed_ebitda, 2) if stressed_ebitda > 0 else 0.0,
        "breach": breach,
        "waterfall": waterfall,
    }


def _barbell_carry(p: dict[str, Any]) -> dict[str, Any]:
    base = dict(BARBELL_PRESETS[p["preset"]]) if "preset" in p and p["preset"] in BARBELL_PRESETS else {}
    cfg = {**base, **p}
    notional = float(cfg["notionalUsdM"])
    fw, lw = float(cfg["frontWeight"]), float(cfg["longWeight"])
    fy, ly = float(cfg["frontYieldPct"]), float(cfg["longYieldPct"])
    fd, ld = float(cfg["frontDuration"]), float(cfg["longDuration"])
    shock_bps = float(cfg.get("shockBps", 0.0))

    blended_yield = fw * fy + lw * ly
    duration = fw * fd + lw * ld
    annual_carry = (notional * blended_yield) / 100.0
    shock_pnl = -duration * (shock_bps / 10000.0) * notional
    return {
        "blendedYieldPct": _round(blended_yield, 3),
        "durationYears": _round(duration, 2),
        "annualCarryUsdM": _round(annual_carry, 2),
        "shockPnlUsdM": _round(shock_pnl, 2),
        "netUsdM": _round(annual_carry + shock_pnl, 2),
    }


def _bsm_greeks(p: dict[str, Any]) -> dict[str, Any]:
    spot = float(p["spot"])
    strike = float(p["strike"])
    rate = float(p["rate"])
    vol = max(float(p["vol"]), 1e-4)
    t = max(float(p["tenorYears"]), 1e-6)
    is_put = p.get("type", "call") == "put"

    sqrt_t = math.sqrt(t)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc = math.exp(-rate * t)
    cdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    pdf = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

    price = strike * disc * cdf(-d2) - spot * cdf(-d1) if is_put else spot * cdf(d1) - strike * disc * cdf(d2)
    delta = cdf(d1) - 1.0 if is_put else cdf(d1)
    gamma = pdf(d1) / (spot * vol * sqrt_t)
    vega = (spot * pdf(d1) * sqrt_t) / 100.0
    theta = (
        (-spot * pdf(d1) * vol) / (2.0 * sqrt_t)
        + (rate * strike * disc * cdf(-d2) if is_put else -rate * strike * disc * cdf(d2))
    ) / 365.0
    return {
        "price": _round(price, 2),
        "delta": _round(delta, 4),
        "gamma": _round(gamma, 6),
        "vega": _round(vega, 3),
        "theta": _round(theta, 3),
    }


def run_deterministic_math(op: str, params: dict[str, Any]) -> dict[str, Any]:
    """Execute deterministic financial math (credit_waterfall | barbell_carry | bsm_greeks)."""
    dispatch = {
        "credit_waterfall": _credit_waterfall,
        "barbell_carry": _barbell_carry,
        "bsm_greeks": _bsm_greeks,
    }
    if op not in dispatch:
        raise ValueError(f"Unsupported math op '{op}'. Expected one of: {', '.join(dispatch)}")
    return {"op": op, "jsonLogic_version": "pdil_v30.next.2026-11-25", "result": dispatch[op](params)}


def emit_prov_trace(
    action: str,
    payload: dict[str, Any],
    json_logic_version: str = "pdil_v30.next.2026-11-25",
) -> dict[str, Any]:
    """Emit a W3C PROV-O JSON-LD @graph trace with SHA-256 content digest."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    act_id = f"urn:adam:activity:{digest[:12]}"
    ent_id = f"urn:adam:entity:{digest[:12]}"
    return {
        "@context": {
            "prov": "http://www.w3.org/ns/prov#",
            "adam": "https://adamvangrover.github.io/adam/ns#",
        },
        "@graph": [
            {
                "@id": act_id,
                "@type": "prov:Activity",
                "adam:action": action,
                "adam:jsonLogic_version": json_logic_version,
            },
            {
                "@id": ent_id,
                "@type": "prov:Entity",
                "prov:wasGeneratedBy": act_id,
                "prov:generatedAtTime": datetime.now(UTC).isoformat(),
                "adam:sha256": digest,
                "prov:value": payload,
            },
        ],
    }


TOOLS = {
    "get_cartridge": get_cartridge,
    "list_skins": list_skins,
    "get_site_map": get_site_map,
    "run_deterministic_math": run_deterministic_math,
    "emit_prov_trace": emit_prov_trace,
}


TOOL_SCHEMAS = [
    {
        "name": "get_cartridge",
        "description": "Load a shared CartridgeConfig JSON by id (default: finance-macro).",
        "inputSchema": {
            "type": "object",
            "properties": {"cartridge_id": {"type": "string", "default": "finance-macro"}},
        },
    },
    {
        "name": "list_skins",
        "description": "List all 5 shared ADAM OS semantic skins.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_site_map",
        "description": "Read published site_map.json (or graceful fallback).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_deterministic_math",
        "description": "Execute deterministic PDIL math (credit_waterfall, barbell_carry, bsm_greeks).",
        "inputSchema": {
            "type": "object",
            "required": ["op", "params"],
            "properties": {
                "op": {"type": "string", "enum": ["credit_waterfall", "barbell_carry", "bsm_greeks"]},
                "params": {"type": "object"},
            },
        },
    },
    {
        "name": "emit_prov_trace",
        "description": "Emit a W3C PROV-O JSON-LD trace with SHA-256 content digest.",
        "inputSchema": {
            "type": "object",
            "required": ["action", "payload"],
            "properties": {
                "action": {"type": "string"},
                "payload": {"type": "object"},
                "json_logic_version": {"type": "string"},
            },
        },
    },
]


def _check_kill_latch(repo_root: Path = REPO_ROOT) -> tuple[bool, Path]:
    import os
    env_path = os.environ.get("ADAM_HALT_FILE")
    latch = Path(env_path) if env_path else repo_root / ".adam_halt"
    return latch.exists(), latch


def _handle_jsonrpc(req: dict[str, Any]) -> dict[str, Any] | None:
    method = req.get("method")
    params = req.get("params") or {}
    req_id = req.get("id")

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "adam-cartridge-tools", "version": "30.next"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SCHEMAS}}
    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        if tool_name not in TOOLS:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"}}
        try:
            out = TOOLS[tool_name](**arguments)
            structured = out if isinstance(out, dict) else {"items": out}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out)}],
                    "structuredContent": structured,
                },
            }
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
    if method in TOOLS:
        try:
            return {"jsonrpc": "2.0", "id": req_id, "result": TOOLS[method](**params)}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}


def main(argv: list[str] | None = None) -> int:
    halted, latch = _check_kill_latch(REPO_ROOT)
    if halted:
        print(json.dumps({"status": "HOLD", "reason": f"Kill latch active at {latch}"}), file=sys.stderr)
        return 2

    parser = argparse.ArgumentParser(description="ADAM OS Cartridge MCP Tools")
    parser.add_argument("--self-check", action="store_true", help="Verify all 5 MCP tools execute cleanly")
    parser.add_argument("--stdio", action="store_true", help="Run MCP JSON-RPC line loop over stdin/stdout")
    args = parser.parse_args(argv)

    if args.self_check:
        cart = get_cartridge("finance-macro")
        skins = list_skins()
        smap = get_site_map()
        wf = run_deterministic_math("credit_waterfall", cart["parametricModels"]["creditWaterfall"])
        prov = emit_prov_trace("self-check", wf)
        print(json.dumps({"ok": True, "cartridge": cart["meta"]["id"], "skins": len(skins), "site_map_fallback": smap.get("fallback", False), "dscr": wf["result"]["dscr"], "sha256": prov["@graph"][1]["adam:sha256"]}))
        return 0

    if args.stdio:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            halted, latch = _check_kill_latch(REPO_ROOT)
            if halted:
                print(json.dumps({"status": "HOLD", "reason": f"Kill latch active at {latch}"}), file=sys.stderr)
                return 2
            resp = _handle_jsonrpc(json.loads(line))
            if resp is not None:
                print(json.dumps(resp), flush=True)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
