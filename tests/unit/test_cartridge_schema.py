"""Contract Tests: cartridge schema validation, epistemic tag enum, skin assets, JS math & PROV-O."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import jsonschema
import pytest

REPO = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO / "assets" / "cartridges" / "schema.json"
CARTRIDGE_PATH = REPO / "assets" / "cartridges" / "finance-macro.json"
SKINS_DIR = REPO / "assets" / "skins"
JS_DIR = REPO / "assets" / "js"

VALID_EPISTEMIC_TAGS = {"LIVE_OBSERVED", "STRESS_SIM_TAIL", "FEED_REQ", "API_HYDRATE"}
REQUIRED_SKINS = (
    "obsidian-quant",
    "cyber-retro-95",
    "swiss-editorial",
    "phosphor-terminal",
    "spatial-glass",
)


def _find_node() -> str | None:
    node = shutil.which("node")
    if node:
        return node
    nvm_dir = Path.home() / ".nvm" / "versions" / "node"
    if nvm_dir.is_dir():
        candidates = sorted(nvm_dir.glob("*/bin/node"), reverse=True)
        if candidates:
            return str(candidates[0])
    return None


def _walk_epistemic_tags(obj, path="root"):
    if isinstance(obj, dict):
        for key in ("epistemic", "epistemicTag"):
            if key in obj:
                yield f"{path}.{key}", obj[key]
        for k, v in obj.items():
            yield from _walk_epistemic_tags(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            yield from _walk_epistemic_tags(item, f"{path}[{idx}]")


def test_finance_macro_cartridge_validates_against_schema():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    cartridge = json.loads(CARTRIDGE_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=cartridge, schema=schema)
    assert len(cartridge["kpis"]) == 6
    assert len(cartridge["scenarios"]) == 6
    assert cartridge["meta"]["runtimeDate"] == "2026-12-11"


def test_every_epistemic_tag_in_cartridge_is_valid_enum():
    cartridge = json.loads(CARTRIDGE_PATH.read_text(encoding="utf-8"))
    tags = list(_walk_epistemic_tags(cartridge))
    assert len(tags) >= 25, "Expected every section/datum to carry an epistemic tag"
    invalid = [(p, t) for p, t in tags if t not in VALID_EPISTEMIC_TAGS]
    assert invalid == [], f"Invalid epistemic tags: {invalid}"
    seen = {t for _, t in tags}
    assert seen == VALID_EPISTEMIC_TAGS, f"Expected all 4 epistemic tags represented, got {seen}"


def test_schema_rejects_invalid_epistemic_tag_and_wrong_kpi_count():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    cartridge = json.loads(CARTRIDGE_PATH.read_text(encoding="utf-8"))

    bad_tag = json.loads(json.dumps(cartridge))
    bad_tag["kpis"][0]["epistemic"] = "HALLUCINATED_GUESS"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_tag, schema=schema)

    bad_kpis = json.loads(json.dumps(cartridge))
    bad_kpis["kpis"] = bad_kpis["kpis"][:5]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_kpis, schema=schema)


def test_skin_assets_define_five_skins_and_reduced_motion():
    tokens_css = (SKINS_DIR / "tokens.css").read_text(encoding="utf-8")
    skins_css = (SKINS_DIR / "skins.css").read_text(encoding="utf-8")
    engine_js = (SKINS_DIR / "skin-engine.js").read_text(encoding="utf-8")

    assert "prefers-reduced-motion: reduce" in tokens_css or "prefers-reduced-motion: reduce" in skins_css
    for skin in REQUIRED_SKINS:
        assert f'[data-skin="{skin}"]' in skins_css
        assert f'"{skin}"' in engine_js
    assert "AdamSkins" in engine_js
    assert "data-skin-switcher" in engine_js


def test_deterministic_math_and_prov_js_modules_execute():
    math_path = JS_DIR / "deterministic-math.js"
    prov_path = JS_DIR / "prov.js"
    assert math_path.is_file() and prov_path.is_file()

    node = _find_node()
    if not node:
        pytest.skip("node not available")

    script = f"""
    const M = require({json.dumps(str(math_path))});
    const P = require({json.dumps(str(prov_path))});
    const wf = M.creditWaterfall({{
      ebitda: 185, capex: 28, seniorDebt: 820, mezzDebt: 210,
      sofrPct: 3.92, seniorSpreadBps: 425, mezzCouponPct: 11.75, amortPct: 5
    }});
    if (!(wf.dscr > 0 && wf.waterfall.length === 4)) process.exit(11);
    const b65 = M.barbellCarry({{
      notionalUsdM: 250, frontWeight: 0.65, longWeight: 0.35,
      frontYieldPct: 4.08, longYieldPct: 4.86, frontDuration: 0.25, longDuration: 7.65
    }});
    const b75 = M.barbellCarry({{
      notionalUsdM: 250, frontWeight: 0.75, longWeight: 0.25,
      frontYieldPct: 4.08, longYieldPct: 4.86, frontDuration: 0.25, longDuration: 7.65
    }});
    if (!(b65.durationYears > b75.durationYears)) process.exit(12);
    const g = M.bsmGreeks({{ spot: 7248.4, strike: 7200, rate: 0.0392, vol: 0.2485, tenorYears: 0.25 }});
    if (!(g.delta > 0.5 && g.delta < 0.7 && g.gamma > 0 && g.vega > 0 && g.theta < 0)) process.exit(13);
    const fan1 = M.monteCarloFan({{ start: 100, drift: 0.05, vol: 0.2, steps: 6, paths: 100, seed: 7 }});
    const fan2 = M.monteCarloFan({{ start: 100, drift: 0.05, vol: 0.2, steps: 6, paths: 100, seed: 7 }});
    if (JSON.stringify(fan1) !== JSON.stringify(fan2)) process.exit(14);
    const trace = P.emitTrace({{
      activity: "credit-waterfall", agent: "test", inputs: {{ a: 1 }}, outputs: wf,
      epistemicTag: "STRESS_SIM_TAIL", jsonLogicVersion: "pdil_v30.next.2026-11-25", deterministic: true
    }});
    if (!P.verifyTrace(trace)) process.exit(15);
    console.log(JSON.stringify({{ dscr: wf.dscr, b65: b65.blendedYieldPct, delta: g.delta, sha: trace["adam:traceSha256"].slice(0, 12) }}));
    """
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout.strip())
    assert data["dscr"] > 0
    assert len(data["sha"]) == 12
