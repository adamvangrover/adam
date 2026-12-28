import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
LINKS = sorted((ROOT / ".agents" / "skills").iterdir())
MAX_DESC_CHARS = 220
MAX_TOTAL_DESC_CHARS = 8000


def _frontmatter(folder):
    text = (folder / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{folder.name} has no frontmatter"
    return yaml.safe_load(text.split("---\n", 2)[1])


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_every_skill_is_linked_for_every_agent():
    tracked = subprocess.run(["git", "ls-files", "*SKILL.md"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    skills = {(ROOT / path).parent.resolve() for path in tracked if not path.startswith("archive/")}
    for client in (".agents", ".claude", ".devin"):
        assert {link.resolve() for link in (ROOT / client / "skills").iterdir()} == skills, client


@pytest.mark.parametrize("link", LINKS, ids=lambda link: link.name)
def test_skill_follows_the_agent_skills_format(link):
    meta = _frontmatter(link)
    assert meta["name"] == link.name and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", link.name) and len(link.name) <= 64
    desc = meta["description"].strip()
    assert 0 < len(desc) <= MAX_DESC_CHARS, f"{link.name} description is {len(desc)} chars (limit {MAX_DESC_CHARS})"
    assert isinstance(meta.get("allowed-tools", ""), str)


def test_skill_description_total_budget():
    total = sum(len(_frontmatter(link)["description"].strip()) for link in LINKS)
    assert total <= MAX_TOTAL_DESC_CHARS, f"Total skill descriptions {total} chars exceeds {MAX_TOTAL_DESC_CHARS}"


def test_every_prompt_skill_exists():
    prompts = yaml.safe_load((ROOT / "prompt_library/top50_adam_prompts.yaml").read_text(encoding="utf-8"))["prompts"]
    assert {name for prompt in prompts for name in prompt["skill_bindings"]} <= {link.name for link in LINKS}


def test_shadow_pd_calculator_requires_explicit_drift_for_basis_signal():
    mod = _load_module("skills/credit-risk-briefing/shadow_pd_calculator.py", "shadow_pd_calculator")
    cruncher = mod.ShadowPDCruncher(recovery_rate=0.40)

    abstain = cruncher.generate_arbitrage_signal(
        cash=500, undrawn_rcf=100, monthly_burn=5,
        equity_val=125, total_debt=500, equity_vol=0.75, cds_spread_bps=1000,
    )
    assert abstain.shadow_pd_1y_real_world is None
    assert abstain.cds_basis_signal.startswith("ABSTAIN")

    distressed = cruncher.generate_arbitrage_signal(
        cash=500, undrawn_rcf=100, monthly_burn=5,
        equity_val=125, total_debt=500, equity_vol=0.75, cds_spread_bps=1000,
        asset_drift=-0.20,
    )
    assert distressed.shadow_pd_1y_real_world is not None
    assert distressed.shadow_pd_1y_real_world > distressed.implied_pd_1y_risk_neutral
    assert distressed.cds_basis_signal.startswith("BUY CDS")


def test_credit_stress_harness_vasicek_tail_and_post_amort_waterfall():
    mod = _load_module("skills/market-mayhem-newsletter/scripts/credit_stress_harness.py", "credit_stress_harness")
    cs = mod.CapitalStructureInput(
        entity_name="TestCo", ticker="TST", total_debt_m=1000.0,
        senior_floating_pct=0.70, senior_floating_spread_bps=450.0,
        senior_fixed_pct=0.30, senior_fixed_coupon_pct=8.5,
        base_sofr_pct=0.045, sofr_90d_avg_pct=0.043,
        ebitda_m=150.0, maintenance_capex_m=20.0, mandatory_amort_pct=0.05,
        liquidation_ebitda_multiple=5.0, stressed_liquidation_multiple=4.0,
        hazard_rates=[0.05, 0.08, 0.10],
    )
    eng = mod.CreditStressEngine(cs)
    orig_wf = eng.compute_valuation_waterfall_and_lgd(4.0, post_year1_amort=False)
    amort_wf = eng.compute_valuation_waterfall_and_lgd(4.0, post_year1_amort=True)
    assert amort_wf["senior_secured"]["claim_m"] < orig_wf["senior_secured"]["claim_m"]
    assert amort_wf["senior_secured"]["recovery_pct"] > orig_wf["senior_secured"]["recovery_pct"]

    pd_out = eng.compute_pd_and_qmc_tail()
    assert pd_out["tail_model"] == "vasicek_single_factor_99pct"
    assert pd_out["vasicek_99th_percentile_3y_pd_pct"] > pd_out["cumulative_3y_pd_pct"]
    assert pd_out["basel_iii_std_risk_weight_pct"] == 100.0


def test_catala_lmt_verifier_deducts_uptier_priming_from_recoveries():
    mod = _load_module("skills/graph-credit-contagion/scripts/catala_z3_lmt_verifier.py", "catala_z3_lmt_verifier")
    spec = mod.CatalaLMTContractSpec(
        obligor_id="UPTIER-01", distributable_ev_m=400.0,
        ead_1st_lien_m=400.0, ead_2nd_lien_m=100.0, ead_unsecured_m=100.0,
        unrestricted_sub_basket_m=50.0, has_jcrew_ip_blocker=True,
        has_serta_sacred_right_pro_rata=False,
    )
    baseline = mod.evaluate_lmt_and_apr_gate(spec, 0.0, 0.0, 4.5)
    primed = mod.evaluate_lmt_and_apr_gate(spec, 0.0, 150.0, 4.5)
    assert baseline["rec_1l"] == 1.0
    assert primed["uptier_superpriority_priming_m"] == 150.0
    assert primed["rec_1l"] == 0.625
    assert "LMT_BREACH_NON_PRORATA_UPTIER_SUBORDINATION" in primed["violations"]
    assert primed["layer_0"] == 0
