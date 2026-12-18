"""Streamlit Cartridge Explorer — renders shared PR-1 CartridgeConfig with deterministic math."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_tools() -> Any:
    path = REPO_ROOT / "adam-os" / "mcp" / "cartridge_tools.py"
    spec = importlib.util.spec_from_file_location("adam_os_cartridge_tools", str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _normalize_credit_waterfall(cart: dict[str, Any]) -> dict[str, float]:
    """Map either dscrWaterfall (v1 schema) or creditWaterfall keys into MCP math params."""
    pm = cart.get("parametricModels", {})
    if "creditWaterfall" in pm:
        return dict(pm["creditWaterfall"])
    dw = pm.get("dscrWaterfall", {})
    sofr = 4.25
    senior_apr = float(dw.get("seniorAprPct", 8.75))
    return {
        "ebitda": float(dw.get("ebitdaMm", 185.0)),
        "capex": float(dw.get("capexMm", 24.0)),
        "seniorDebt": float(dw.get("seniorDebtMm", 520.0)),
        "mezzDebt": float(dw.get("mezzDebtMm", 160.0)),
        "sofrPct": sofr,
        "seniorSpreadBps": max(0.0, round((senior_apr - sofr) * 100.0, 2)),
        "mezzCouponPct": float(dw.get("mezzAprPct", 13.5)),
        "amortPct": float(dw.get("seniorAmortPct", 5.0)),
    }


def render_app() -> None:
    import streamlit as st

    tools = _load_tools()
    st.set_page_config(page_title="ADAM OS Cartridge Explorer", layout="wide")
    st.title("ADAM OS // Shared Cartridge Explorer")

    cart = tools.get_cartridge("finance-macro")
    meta = cart.get("meta", {})
    title = meta.get("title") or meta.get("name") or cart.get("id", "finance-macro")
    jl_ver = meta.get("jsonLogicVersion") or meta.get("jsonLogic_version", "pdil_v30.next.2026-11-25")
    st.caption(f"{title} · PDIL `{jl_ver}`")

    cols = st.columns(len(cart.get("kpis", [])[:6]) or 1)
    for col, kpi in zip(cols, cart.get("kpis", [])[:6]):
        tag = kpi.get("epistemic") or kpi.get("epistemicTag", "LIVE_OBSERVED")
        col.metric(f"{kpi['label']} [{tag}]", kpi["value"], kpi.get("delta", ""))

    st.subheader("Deterministic PDIL Credit Waterfall")
    base_cw = _normalize_credit_waterfall(cart)
    c1, c2, c3 = st.columns(3)
    rate_shock = c1.slider("Rate Shock (bps)", -200, 500, 0, 25)
    spread_shock = c2.slider("Spread Shock (bps)", -100, 600, 0, 25)
    haircut = c3.slider("EBITDA Haircut (%)", 0, 50, 0, 5)

    wf = tools.run_deterministic_math(
        "credit_waterfall",
        {**base_cw, "rateShockBps": rate_shock, "spreadShockBps": spread_shock, "ebitdaHaircutPct": haircut},
    )["result"]
    st.write({"dscr": wf["dscr"], "breach": wf["breach"], "cfads": wf["cfads"], "totalDebtService": wf["totalDebtService"]})
    st.dataframe(wf["waterfall"], use_container_width=True)

    st.subheader("Scenarios")
    st.dataframe(cart.get("scenarios", []), use_container_width=True)


if __name__ == "__main__":
    render_app()
