import base64
import json
from datetime import datetime, timedelta, timezone

import pytest
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.adam.core.tools import evidence, trade_policy
from src.adam.core.tools.common import ToolInputError, canonical_sha256
from src.adam.core.tools.covenants import covenant_headroom
from src.adam.core.tools.filings import parse_line_item
from src.adam.core.tools.waterfalls import apr_waterfall, carry_waterfall, management_fees

NOW = datetime(2026, 12, 28, 15, 0, tzinfo=timezone.utc)


# --- filings: values are Micron's FY2026 10-K ---

def test_filing_parser_reads_real_micron_10k():
    ebitda = parse_line_item("mu", "10-K", "EBITDA")
    assert ebitda["value"] == 99_340_000_000 + 9_503_000_000
    assert ebitda["epistemic_class"] == "CALCULATED"
    assert (ebitda["period_end"], ebitda["accession_number"]) == ("2026-09-03", "0000723125-26-000023")
    assert parse_line_item("723125", "10-K", "us-gaap:Assets")["value"] == 195_888_000_000
    assert parse_line_item("MU", "10-K", "Total Debt")["value"] == 5_179_000_000


def test_total_debt_includes_finance_leases_for_every_issuer():
    msft = parse_line_item("MSFT", "10-K", "Total Debt")
    assert msft["value"] == 40_294_000_000 + 66_594_000_000
    assert msft["optional_not_tagged"] == ["CommercialPaper", "ShortTermBorrowings"]
    assert parse_line_item("MU", "10-K", "Finance Leases")["value"] == 2_387_000_000


@pytest.mark.parametrize("args", [("ZZZZ", "10-K", "EBITDA"), ("MU", "8-K", "EBITDA"), ("MU", "10-K", "Not A Tag"),
                                  ("../MU", "10-K", "EBITDA")])
def test_filing_parser_never_invents_a_value(args):
    result = parse_line_item(*args)
    assert (result["value"], result["status"]) == (None, "UNAVAILABLE")
    assert result["reason"]


def _facts(tmp_path, gaap):
    (tmp_path / "TST_0000000001.json").write_text(json.dumps({"facts": {"us-gaap": gaap}}))
    return tmp_path


def _row(val, accn="new", end="2026-06-30", start=None, filed="2026-08-01"):
    return {"val": val, "accn": accn, "end": end, "filed": filed, "form": "10-Q", **({"start": start} if start else {})}


def _usd(*rows):
    return {"units": {"USD": list(rows)}}


def test_filing_parser_ignores_older_filings_and_year_to_date_values(tmp_path):
    facts = _facts(tmp_path, {
        "Assets": _usd(_row(1), _row(9, accn="old", end="2026-03-31", filed="2026-05-01")),
        "OperatingIncomeLoss": _usd(_row(10, start="2026-04-01"), _row(25, start="2026-01-01")),
        "DepreciationDepletionAndAmortization": _usd(_row(7, start="2026-01-01")),
        "LongTermDebt": _usd(_row(5, accn="old", end="2026-03-31")),
    })
    assert parse_line_item("TST", "10-Q", "operating income", facts_dir=facts)["value"] == 10
    assert parse_line_item("TST", "10-Q", "EBITDA", facts_dir=facts)["value"] is None
    assert parse_line_item("TST", "10-Q", "LongTermDebt", facts_dir=facts)["value"] is None


def test_total_debt_reads_split_leases_and_refuses_an_ambiguous_current_balance(tmp_path):
    split = _facts(tmp_path, {tag: _usd(_row(value)) for tag, value in {
        "Assets": 99, "LongTermDebtNoncurrent": 10, "LongTermDebtCurrent": 2, "FinanceLeaseLiabilityCurrent": 1,
        "FinanceLeaseLiabilityNoncurrent": 4}.items()})
    assert parse_line_item("TST", "10-Q", "Total Debt", facts_dir=split)["value"] == 17
    unclear = _facts(tmp_path, {tag: _usd(_row(value)) for tag, value in {
        "Assets": 99, "LongTermDebtNoncurrent": 10, "DebtCurrent": 3, "FinanceLeaseLiability": 5}.items()})
    assert parse_line_item("TST", "10-Q", "Total Debt", facts_dir=unclear)["value"] is None


# --- covenants ---

RULESET = {"ruleset_id": "deal", "jsonLogic_version": "covenants.deal.v1", "hitl_cushion_pct": 0.05,
           "addback_cap": {"pct": 0.25, "basis": "before_addbacks"}, "cash_netting_cap": 50,
           "rules": {"max": {"<=": [{"var": "net_leverage"}, 5.0]}, "min": {">=": [{"var": "fccr"}, 2.0]}}}


def _covenants(tmp_path, **changes):
    (tmp_path / "deal.json").write_text(json.dumps({**RULESET, **changes}))
    return tmp_path


def test_covenant_cushion_applies_addback_and_cash_caps(tmp_path):
    result = covenant_headroom(100, 550, 20, "deal", addbacks=60, cash=80, covenants_dir=_covenants(tmp_path))
    assert result["adjusted_ebitda"] == 125
    leverage = result["tests"][0]
    assert (leverage["actual"], leverage["breach_ebitda"], leverage["ebitda_cushion_pct"]) == (4.0, 100, 0.2)
    assert (result["status"], result["ebitda_cushion_pct"], result["hitl_required"]) == ("PASS", 0.2, False)


@pytest.mark.parametrize("debt, status", [(475, "PASS"), (475.0000001, "HOLD"), (500, "HOLD"), (500.01, "FAIL")])
def test_covenant_thin_cushion_holds_and_breach_fails(tmp_path, debt, status):
    result = covenant_headroom(100, debt, 20, "deal", covenants_dir=_covenants(tmp_path))
    assert (result["status"], result["hitl_required"]) == (status, status != "PASS")


def test_covenant_missing_ruleset_input_or_version_never_passes(tmp_path):
    root = _covenants(tmp_path)
    assert covenant_headroom(100, 100, 20, "other", covenants_dir=root)["status"] == "HOLD"
    assert covenant_headroom(100, 100, 20, "../deal", covenants_dir=root)["status"] == "HOLD"
    assert covenant_headroom(-5, 100, 20, "deal", covenants_dir=root)["status"] == "FAIL"
    assert covenant_headroom(100, 100, 20, "deal", covenants_dir=_covenants(tmp_path, jsonLogic_version=None))["status"] == "HOLD"
    needs_dscr = {"min": {">=": [{"var": "dscr"}, 1.0]}}
    assert covenant_headroom(100, 100, 20, "deal", covenants_dir=_covenants(tmp_path, rules=needs_dscr))["status"] == "HOLD"
    with pytest.raises(ToolInputError):
        covenant_headroom(float("nan"), 100, 20, "deal", covenants_dir=root)


def test_shipped_covenant_example_cannot_pass():
    assert covenant_headroom(100e6, 1e6, 1e6, "example-first-lien-v1", first_lien_debt=1e6)["status"] == "HOLD"


# --- waterfalls ---

def test_apr_waterfall_pays_by_priority_and_pro_rata():
    tranches = [{"name": "notes", "priority": 2, "claim": 400}, {"name": "TLA", "priority": 1, "claim": 500},
                {"name": "TLB", "priority": 1, "claim": 1000}]
    cases = apr_waterfall({"bear": 1400, "bull": 2100}, tranches, admin_claims=20, collateral_leakage_pct=0.05)["cases"]
    bear = {row["tranche"]: row for row in cases["bear"]["tranches"]}
    assert (bear["TLA"]["recovered"], bear["TLB"]["recovered"], bear["notes"]["lgd_pct"]) == (
        pytest.approx(436.666667), pytest.approx(873.333333), 1)
    assert cases["bull"]["residual_to_equity"] == 75
    for case in cases.values():
        paid = sum(row["recovered"] for row in case["tranches"])
        assert paid + case["leakage"] + case["admin_paid"] + case["residual_to_equity"] == pytest.approx(case["enterprise_value"])


def test_carry_waterfall_catch_up_split_and_conservation():
    flows = [{"date": "2025-01-01", "type": "contribution", "amount": 100}, {"date": "2026-01-01", "type": "distribution", "amount": 150}]
    result = carry_waterfall(flows, preferred_return=0.08, carry=0.2)
    assert (result["lp_total"], result["gp_carry_total"], result["gp_clawback_due"]) == (140, 10, 0)
    assert result["schedule"][0]["catch_up"] == 2
    none = carry_waterfall(flows, preferred_return=0.08, carry=0.2, catch_up=0)
    assert none["gp_carry_total"] == pytest.approx(0.2 * 42)
    short = carry_waterfall([flows[0], {**flows[1], "amount": 105}], preferred_return=0.08, carry=0.2)
    assert (short["gp_carry_total"], short["unpaid_capital_and_pref"]) == (0, 3)


def test_carry_waterfall_claws_back_when_later_capital_is_lost():
    flows = [{"date": "2025-01-01", "type": "contribution", "amount": 100}, {"date": "2026-01-01", "type": "distribution", "amount": 150},
             {"date": "2026-01-02", "type": "contribution", "amount": 100}]
    result = carry_waterfall(flows, preferred_return=0.08, carry=0.2)
    assert result["gp_clawback_due"] == result["gp_carry_total"] == 10


def test_management_fee_offsets_and_rejects_overlap():
    period = {"start": "2025-01-01", "end": "2026-01-01", "basis": 1000, "annual_rate": 0.02, "offset": 5}
    assert management_fees([period])["total_fee"] == 15
    with pytest.raises(ToolInputError):
        management_fees([period, period])


# --- evidence ---

def test_evidence_lookup_separates_usable_from_pending():
    assert evidence.lookup("fred.DGS10")["status"] == "FOUND"
    assert evidence.lookup("EVIDENCE-MM-20261125-01")["status"] == "NOT_USABLE"
    assert evidence.lookup("made-up-id")["status"] == "NOT_FOUND"
    assert evidence.lookup("")["status"] == "ERROR"


def test_evidence_file_hash_is_usable_only_for_observed_data():
    from src.adam.core.tools.common import REPO_ROOT, file_sha256

    fixture = REPO_ROOT / "reports/market_mayhem/2026-11-25/market_mayhem_2026_11_25.csv"
    assert evidence.lookup(file_sha256(fixture))["status"] == "NOT_USABLE"
    assert evidence.lookup(file_sha256(REPO_ROOT / "data/observed/2026H2_observed.json"))["status"] == "FOUND"


def test_evidence_lookup_reports_a_corrupt_registry(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state/observations.jsonl").write_text("{broken\n")
    assert evidence.lookup("x", root=tmp_path)["status"] == "ERROR"


# --- order gate ---

class _Gate:
    def __init__(self, tmp_path):
        self.key = Ed25519PrivateKey.generate()
        public = self.key.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)
        self.policy = json.loads(trade_policy.POLICY.read_text())
        self.policy["limits"] = {"max_order_notional_usd": 1000, "max_daily_notional_usd": 1500}
        self.policy["approvers"] = {"op": base64.b64encode(public).decode()}
        self.path, self.ledger = tmp_path / "policy.json", tmp_path / "ledger.jsonl"
        self.path.write_text(json.dumps(self.policy))

    def sign(self, order, **changes):
        env = {"approver": "op", "order_sha256": canonical_sha256(order), "approved_at": NOW.isoformat(),
               "sentinel_clearance": "CLEAR", **changes}
        return {**env, "signature": base64.b64encode(self.key.sign(trade_policy.signing_bytes(env))).decode()}

    def check(self, order, approval):
        return trade_policy.policy_gate_check(order, approval, policy_path=self.path, ledger_path=self.ledger, now=NOW)


@pytest.fixture
def gate(tmp_path, monkeypatch):
    monkeypatch.setenv("ADAM_HALT_FILE", str(tmp_path / "halt"))
    return _Gate(tmp_path)


def _order(key="order-0001", quantity=10, price=80):
    return {"idempotency_key": key, "symbol": "VVR", "side": "BUY", "quantity": quantity, "limit_price": price, "currency": "USD"}


def test_gate_allows_once_then_blocks_reuse(gate):
    order = _order()
    assert gate.check(order, None)["decision"] == "ESCALATE_HITL"
    allowed = gate.check(order, gate.sign(order))
    assert (allowed["decision"], allowed["notional_usd"]) == ("ALLOW", 800)
    assert len(allowed["prov_o_sha256"]) == 64
    assert "already used" in gate.check(order, gate.sign(order))["reason"]


def test_gate_enforces_order_and_daily_limits(gate):
    big = _order(quantity=13)
    assert gate.check(big, gate.sign(big))["reason"] == "order fails within_order_limit"
    first, second = _order(), _order("order-0002")
    assert gate.check(first, gate.sign(first))["decision"] == "ALLOW"
    assert gate.check(second, gate.sign(second))["reason"] == "order fails within_daily_limit"


@pytest.mark.parametrize("changes", [
    {"sentinel_clearance": "BLOCKED"}, {"approver": "someone"}, {"order_sha256": "0" * 64},
    {"approved_at": (NOW - timedelta(hours=1)).isoformat()}, {"approved_at": (NOW + timedelta(minutes=1)).isoformat()},
    {"approved_at": "2026-12-28T15:00:00"},
])
def test_gate_blocks_bad_approvals(gate, changes):
    order = _order()
    assert gate.check(order, gate.sign(order, **changes))["decision"] == "BLOCK_UNAUTHORIZED"
    assert gate.ledger.read_text() == ""


def test_gate_blocks_tampering_malformed_orders_and_halt(gate, tmp_path):
    order = _order()
    forged = {**gate.sign(order, sentinel_clearance="BLOCKED"), "sentinel_clearance": "CLEAR"}
    assert gate.check(order, forged)["reason"] == "approval signature is invalid"
    for bad in ({**order, "extra": 1}, {**order, "quantity": -1}, {**order, "quantity": "NaN"}, {**order, "idempotency_key": "x"}):
        assert gate.check(bad, None)["decision"] == "BLOCK_UNAUTHORIZED"
    gate.ledger.write_text("{broken\n")
    assert gate.check(order, gate.sign(order))["decision"] == "BLOCK_UNAUTHORIZED"
    (tmp_path / "halt").touch()
    assert gate.check(order, None)["reason"] == "kill latch is active"


def test_shipped_policy_blocks_every_order(gate):
    result = trade_policy.policy_gate_check(_order(), None, ledger_path=gate.ledger, now=NOW)
    assert (result["decision"], result["reason"]) == ("BLOCK_UNAUTHORIZED", "policy limit max_order_notional_usd must be a number")


def test_every_prompt_tool_is_served_and_declared():
    import server.mcp_server as mcp_server
    from prompt_library.loader import load_library
    from src.adam.core.adapters.registry import REPO_ROOT

    declared = {tool["name"] for tool in json.loads((REPO_ROOT / "mcp.json").read_text())["tools"]}
    needed = {tool for prompt in load_library().prompts for tool in prompt.pdil_tools}
    assert needed <= declared
    assert all(callable(getattr(mcp_server, name, None)) for name in needed)
