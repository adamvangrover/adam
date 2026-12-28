import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repo_scan_gate import scan_python_module
from neuro_symbolic_ports import (
    CatalaCovenantRule,
    cbf_safety_filter_order_size,
    compute_vectorized_cads_waterfall,
    evaluate_and_seal_prov_o,
    verify_covenant_and_lmt_safety,
)


class TestNeuroSymbolicPorts(unittest.TestCase):
    def test_repo_scanner_passes_clean_port(self) -> None:
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "neuro_symbolic_ports.py"
        verdict = scan_python_module(script_path)
        self.assertEqual(verdict.layer_0_safe, 1)
        self.assertEqual(len(verdict.violations), 0)

    def test_repo_scanner_resolves_imported_names(self) -> None:
        for source in ("from pickle import loads\nloads(b'')", "import pickle as p\np.loads(b'')",
                       "from xml.etree import ElementTree as ET\nET.parse('x')", "import builtins\nbuiltins.eval('1')"):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "candidate.py"
                path.write_text(source)
                self.assertEqual(scan_python_module(path).layer_0_safe, 0, source)

    def test_cads_waterfall_caps_20pct_synergies_and_computes_dscr(self) -> None:
        res = compute_vectorized_cads_waterfall(
            reported_ebitda=np.array([100.0]),
            synergy_addbacks=np.array([50.0]),
            noncancelable_compute_lease_payments=np.array([30.0]),
            maint_capex=np.array([15.0]),
            cash_interest=np.array([40.0]),
            principal_amort=np.array([50.0]),
        )
        self.assertTrue(np.isclose(res["ebitdar"][0], 150.0))
        self.assertLess(res["dscr"][0], 1.05)

    def test_cbf_clamps_inventory_on_vpin_toxicity_breach(self) -> None:
        l0_safe, qty = cbf_safety_filter_order_size(nominal_order_qty=1000.0, vpin_toxicity=0.85)
        self.assertEqual(l0_safe, 0)
        self.assertEqual(qty, 0.0)

    def test_multiplicative_gate_blocks_high_reward_when_lmt_or_dscr_fails(self) -> None:
        rule = CatalaCovenantRule(has_jcrew_ip_blocker=False)
        l0_cov, breaches = verify_covenant_and_lmt_safety(
            rule, stressed_dscr_p5=1.01, lease_capitalized_leverage=3.8,
            proposed_unrestricted_sub_ip_transfer=100.0, proposed_non_prorata_uptier=0.0,
        )
        self.assertEqual(l0_cov, 0)
        self.assertIn("LMT_TRAP_UNRESTRICTED_SUB_IP_DROPDOWN", breaches)
        envelope = evaluate_and_seal_prov_o(
            payload={"deal": "TMT_BORROWER_A", "expected_alpha_bps": 310},
            layer_0_checks=[l0_cov],
            grounding_score=5.0, reasoning_score=5.0, learning_score=5.0,
        )
        self.assertEqual(envelope["final_assured_score"], 0.0)
        self.assertEqual(envelope["route"], "BLOCK_AND_LOG")


if __name__ == "__main__":
    unittest.main()
