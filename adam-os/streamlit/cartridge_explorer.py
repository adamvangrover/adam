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


def render_app() -> None:
    import streamlit as st

    tools = _load_tools()
    st.set_page_config(page_title="ADAM OS Cartridge Explorer", layout="wide")
    st.title("ADAM OS // Shared Cartridge Explorer")

    cart = tools.get_cartridge("finance-macro")
    st.caption(f"{cart['meta']['name']} · PDIL `{cart['meta'].get('jsonLogic_version', 'pdil_v30.next.2026-11-25')}`")

    cols = st.columns(len(cart.get("kpis", [])[:6]) or 1)
    for col, kpi in zip(cols, cart.get("kpis", [])[:6]):
        col.metric(f"{kpi['label']} [{kpi['epistemicTag']}]", kpi["value"], kpi.get("delta", ""))

    st.subheader("Deterministic PDIL Credit Waterfall")
    base_cw = cart["parametricModels"]["creditWaterfall"]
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
