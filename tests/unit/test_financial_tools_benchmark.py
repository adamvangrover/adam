import json

import pytest

from scripts.benchmark_financial_tools import score
from src.adam.core.tools.filings import parse_line_item

KNOWN_MISSES = {"MSFT 10-K ebitda", "MSFT 10-Q ebitda", "ORCL 10-Q total debt"}


def test_benchmark_has_no_wrong_values_or_new_misses():
    result = score()
    assert (result["wrong"], result["wrong_examples"]) == ([], [])
    assert {line.split(":")[0] for line in result["missed"]} <= KNOWN_MISSES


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
