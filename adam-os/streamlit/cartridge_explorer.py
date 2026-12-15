#!/usr/bin/env python3
"""ADAM OS Streamlit Cartridge Explorer — 3rd runtime hydrating assets/cartridges/finance-macro.json.

Run via:
  adam streamlit --app explorer
  streamlit run adam-os/streamlit/cartridge_explorer.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MCP_PATH = REPO_ROOT / "adam-os" / "mcp" / "cartridge_tools.py"


def _load_mcp():
    spec = importlib.util.spec_from_file_location("adam_cartridge_tools", MCP_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules["adam_cartridge_tools"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_explorer_state(
    cartridge_name: str = "finance-macro",
    scenario_id: str | None = None,
    ebitda_haircut_pct: float = 0.0,
    rate_shock_bps: float = 0.0,
) -> dict[str, Any]:
    """Pure deterministic state loader (testable without Streamlit server)."""
    mcp = _load_mcp()
    cart = mcp.get_cartridge(cartridge_name)
    scenarios = cart.get("scenarios", [])
    selected = next((s for s in scenarios if s.get("id") == scenario_id), scenarios[0] if scenarios else {})

    params = {
        "ebitda": 180.0,
        "capex": 30.0,
        "seniorDebt": 500.0,
        "mezzDebt": 150.0,
        "sofrPct": 4.35,
        "seniorSpreadBps": 425.0,
        "mezzCouponPct": 11.5,
        "amortPct": 5.0,
        "ebitdaHaircutPct": ebitda_haircut_pct,
        "rateShockBps": rate_shock_bps,
    }
    waterfall = mcp.run_deterministic_math("creditWaterfall", params)
    prov = mcp.emit_prov_trace({
        "activity": "streamlit-cartridge-explorer",
        "agent": "adam-os-streamlit",
        "inputs": {"cartridge": cartridge_name, "scenario": selected.get("id"), **params},
        "outputs": waterfall,
        "epistemicTag": "STRESS_SIM_TAIL" if (ebitda_haircut_pct or rate_shock_bps) else "LIVE_OBSERVED",
        "jsonLogicVersion": cart.get("meta", {}).get("jsonLogicVersion"),
    })
    return {"cartridge": cart, "scenario": selected, "waterfall": waterfall, "prov": prov}


def render_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="ADAM OS Cartridge Explorer", layout="wide")
    mcp = _load_mcp()
    cart = mcp.get_cartridge("finance-macro")
    meta = cart.get("meta", {})

    st.title(f"ADAM OS Cartridge Explorer — {meta.get('title', cart.get('id'))}")
    st.caption(
        f"Runtime Date: {meta.get('runtimeDate', 'N/A')} · "
        f"JSONLogic: `{meta.get('jsonLogicVersion', 'N/A')}` · "
        f"Schema: `{cart.get('schemaVersion', 'N/A')}`"
    )

    # KPI Grid with LIVE / SIM badges
    st.subheader("Key Performance Indicators")
    kpis = cart.get("kpis", [])
    cols = st.columns(min(len(kpis), 3) or 1)
    for idx, kpi in enumerate(kpis):
        ep = kpi.get("epistemic", "LIVE_OBSERVED")
        badge = "🟢 LIVE" if ep == "LIVE_OBSERVED" else "🟠 SIM"
        with cols[idx % len(cols)]:
            st.metric(
                label=f"{kpi.get('label', kpi.get('id'))} [{badge}]",
                value=str(kpi.get("value", "")),
                delta=str(kpi.get("delta", "")),
                help=f"Epistemic: {ep} | Source: {kpi.get('source', '')}",
            )

    # Scenario Selector + Deterministic Waterfall
    st.divider()
    st.subheader("Scenario & Deterministic Credit Waterfall (PDIL)")
    scenarios = cart.get("scenarios", [])
    labels = [f"{s.get('label', s.get('id'))} [{s.get('epistemic', 'STRESS_SIM_TAIL')}]" for s in scenarios]
    choice = st.selectbox("Select Cartridge Scenario", range(len(scenarios)), format_func=lambda i: labels[i]) if scenarios else 0
    selected = scenarios[choice] if scenarios else {}

    c1, c2 = st.columns(2)
    haircut = c1.slider("EBITDA Haircut (%)", 0.0, 50.0, 15.0, 1.0)
    shock = c2.slider("Rate Shock (bps)", -100.0, 400.0, 150.0, 25.0)

    state = load_explorer_state(
        cartridge_name="finance-macro",
        scenario_id=selected.get("id"),
        ebitda_haircut_pct=haircut,
        rate_shock_bps=shock,
    )
    wf = state["waterfall"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stressed EBITDA ($M)", f"{wf['stressedEbitda']:.2f}")
    m2.metric("Senior APR (%)", f"{wf['seniorAprPct']:.2f}%")
    m3.metric("Total DSCR", f"{wf['dscr']:.2f}x", delta="BREACH" if wf["breach"] else "PASS")
    m4.metric("Leverage", f"{wf['leverage']:.2f}x")

    st.table(wf["waterfall"])

    with st.expander("W3C PROV-O JSON-LD Trace"):
        st.code(json.dumps(state["prov"], indent=2), language="json")


if __name__ == "__main__":
    render_app()
