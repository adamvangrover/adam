import json

import pytest

from scripts import fetch_sec_filings
from scripts.benchmark_financial_tools import score
from src.adam.core.tools.filings import parse_line_item


def test_benchmark_has_no_wrong_or_missed_values():
    result = score()
    assert (result["wrong"], result["wrong_examples"], result["missed"]) == ([], [], [])


@pytest.mark.parametrize("facts, expected", [
    ({"DepreciationDepletionAndAmortization": 40, "DepreciationAndAmortization": 50, "AmortizationOfIntangibleAssets": 10}, 150),
    ({"DepreciationDepletionAndAmortization": 40, "DepreciationAndAmortization": 50, "AmortizationOfIntangibleAssets": 9}, None),
    ({"DepreciationDepletionAndAmortization": 40, "DepreciationAndAmortization": 50}, None),
    ({"Depreciation": 40, "AmortizationOfIntangibleAssets": 10}, 150),
    ({"Depreciation": 300_000_000, "AmortizationOfIntangibleAssets": 10}, None),
])
def test_ebitda_needs_one_exact_depreciation_figure(tmp_path, facts, expected):
    row = {"accn": "a-1", "form": "10-K", "filed": "2026-02-01", "start": "2025-01-01", "end": "2025-12-31"}
    gaap = {tag: {"units": {"USD": [{**row, "val": value}]}} for tag, value in {"Assets": 1, "OperatingIncomeLoss": 100, **facts}.items()}
    (tmp_path / "TST_0000000001.json").write_text(json.dumps({"facts": {"us-gaap": gaap}}))
    assert parse_line_item("TST", "10-K", "ebitda", facts_dir=tmp_path)["value"] == expected


def test_company_tag_is_used_only_for_that_company_and_filing(tmp_path):
    row = {"accn": "a-1", "form": "10-K", "filed": "2026-02-01", "start": "2025-01-01", "end": "2025-12-31"}
    gaap = {tag: {"units": {"USD": [{**row, "val": value}]}}
            for tag, value in {"Assets": 1, "OperatingIncomeLoss": 100, "Depreciation": 300_000_000, "AmortizationOfIntangibleAssets": 1}.items()}

    def ebitda(cik, accn):
        company = {"msft:DepreciationAmortizationAndOther": {"units": {"USD": [{**row, "accn": accn, "val": 40}]}}}
        path = tmp_path / f"TST_{cik}.json"
        path.write_text(json.dumps({"facts": {"us-gaap": gaap, "company": company}}))
        value = parse_line_item(cik, "10-K", "ebitda", facts_dir=tmp_path)["value"]
        path.unlink()
        return value

    assert ebitda("0000789019", "a-1") == 140
    assert ebitda("0000789019", "older") is None
    assert ebitda("0000000001", "a-1") is None


def test_company_facts_skip_segments_other_units_and_standard_tags():
    period = "<period><startDate>2025-01-01</startDate><endDate>2025-12-31</endDate></period>"
    instance = f"""<xbrl xmlns="http://www.xbrl.org/2003/instance" xmlns:co="http://www.example.com/2025" xmlns:g="http://fasb.org/us-gaap/2025">
      <context id="all"><entity><identifier scheme="s">1</identifier></entity>{period}</context>
      <context id="part"><entity><identifier scheme="s">1</identifier><segment/></entity>{period}</context>
      <unit id="usd"><measure>iso4217:USD</measure></unit><unit id="eur"><measure>iso4217:EUR</measure></unit>
      <co:Total contextRef="all" unitRef="usd">40</co:Total><co:Total contextRef="all" unitRef="usd">40</co:Total>
      <co:Total contextRef="part" unitRef="usd">7</co:Total><co:Total contextRef="all" unitRef="eur">8</co:Total>
      <g:Total contextRef="all" unitRef="usd">9</g:Total><co:Other contextRef="all" unitRef="usd">5</co:Other></xbrl>"""
    assert fetch_sec_filings.company_facts(instance.encode(), {"co:Total"}, {"accn": "a-1"}) == {
        "co:Total": [{"accn": "a-1", "start": "2025-01-01", "end": "2025-12-31", "val": 40}]}


def test_fetch_handles_a_company_with_no_recent_filings(tmp_path, monkeypatch):
    facts = {"cik": 789019, "entityName": "M", "facts": {"us-gaap": {"Assets": {"units": {"USD": [
        {"accn": "a-1", "form": "10-K", "filed": "2026-02-01", "end": "2025-12-31", "val": 1}]}}}}}
    replies = {fetch_sec_filings.TICKERS: {"0": {"ticker": "MSFT", "cik_str": 789019}},
               fetch_sec_filings.FACTS.format(cik="0000789019"): facts}
    out = tmp_path / "data" / "filings" / "companyfacts"
    monkeypatch.setattr(fetch_sec_filings, "OUT", out)
    monkeypatch.setattr(fetch_sec_filings, "_get", lambda url, agent: json.dumps(replies[url]).encode())
    monkeypatch.setenv("SEC_USER_AGENT", "test")
    monkeypatch.setattr("sys.argv", ["fetch", "MSFT", "--since", "2027-01-01"])
    assert fetch_sec_filings.main() == 0
    assert json.loads((out / "MSFT_0000789019.json").read_text())["facts"] == {"us-gaap": {}, "company": {}}
