import json
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from scripts import cost_ledger as cli
from src.adam.core import costs

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
UNIT = "usd_per_hour"


def _price(usd, day=0, source="a", label="observed"):
    return costs.Price(at=T0 + timedelta(days=day), item="vm", unit=UNIT, usd=usd, label=label, source=source, reference="r")


def _estimate(i, usd, day=0.0, factor=1.0):
    line = costs.PricedLine(item="vm", unit=UNIT, quantity=usd, usd=usd, usd_low=usd, usd_high=usd * 2, source="a")
    return costs.Estimate(at=T0 + timedelta(days=day), estimate_id=f"e{i}", category="compute", workload="w", lines=[line],
                          calibration_factor=factor)


def _actual(i, usd, day=0.5, label="observed", quantity=None):
    lines = [] if quantity is None else [costs.Line(item="vm", unit=UNIT, quantity=quantity)]
    return costs.Actual(at=T0 + timedelta(days=day), actual_id=f"a{i}-{label}", estimate_id=f"e{i}", category="compute", usd=usd,
                        label=label, reference="inv", lines=lines)


@pytest.fixture
def ledger(tmp_path):
    return costs.CostLedger(tmp_path / "ledger.jsonl")


def test_price_history_is_kept_and_same_day_repeats_are_skipped(ledger):
    assert len(ledger.append([_price(3), _price(3), _price(4, day=1), _price(4, day=2)])) == 3
    assert [r.usd for r in ledger.records()] == [3, 4, 4]
    assert costs.current_prices(ledger.records(), T0)["vm", UNIT]["a"].usd == 3
    with pytest.raises(costs.CostLedgerError, match="later"):
        ledger.append([_price(9, day=1)])


def test_tampering_is_detected(ledger):
    ledger.append([_price(3), _price(4, day=1)])
    ledger.path.write_text(ledger.path.read_text().replace('"usd": 3.0', '"usd": 1.0'))
    with pytest.raises(costs.CostLedgerError, match="hash chain"):
        ledger.records()


def test_a_rejected_batch_writes_nothing(ledger):
    with pytest.raises(costs.CostLedgerError, match="no such estimate"):
        ledger.append([_price(3), _actual(1, 5)])
    assert ledger.records() == []


def test_priority_picks_the_price_and_range_shows_disagreement(ledger):
    ledger.append([_price(3, source="registry"), _price(5, source="provider")])
    line = costs.price_lines([costs.Line(item="vm", unit=UNIT, quantity=2)], ledger.records(), ["provider", "registry"], T0)[0]
    assert (line.usd, line.usd_low, line.usd_high, line.source) == (10, 6, 10, "provider")
    with pytest.raises(costs.CostLedgerError, match="no price"):
        costs.price_lines([costs.Line(item="other", unit=UNIT, quantity=1)], ledger.records(), [], T0)


def test_token_lines_do_not_double_count_cached_input():
    lines = {line.unit: line.quantity for line in costs.token_lines("m", 1_000_000, 400_000, 200_000)}
    assert list(lines.values()) == [0.6, 0.4, 0.2]
    with pytest.raises(costs.CostLedgerError):
        costs.token_lines("m", 10, 20, 0)


def test_billed_amount_replaces_metered_and_variance_adds_up(ledger):
    ledger.append([_estimate(1, 10), _actual(1, 12, label="metered", quantity=11), _actual(1, 15)])
    result = costs.score(ledger.records(), "compute", 5)
    assert (result["scored"], result["billed"], result["within_range"]) == (1, 1, 1)
    assert result["mean_abs_error_pct"] == pytest.approx(5 / 15)
    split = costs.variance(_estimate(1, 10), _actual(1, 12, label="metered", quantity=11))
    assert (split["usage_usd"], split["price_usd"], split["total_usd"]) == (1, 1, 2)
    calibrated = costs.variance(_estimate(1, 10, factor=1.5), _actual(1, 16, label="metered", quantity=10))
    assert (calibrated["usage_usd"], calibrated["price_usd"]) == (0, 1)


def test_calibration_is_used_only_after_it_wins_out_of_sample():
    biased = [row for i in range(10) for row in (_estimate(i, 10, day=i), _actual(i, 15, day=i + 0.5))]
    assert costs.score(biased[:18], "compute", 5)["calibration_factor"] == 1.0
    result = costs.score(biased, "compute", 5)
    assert (result["holdout_count"], result["calibration_factor"]) == (5, pytest.approx(1.5))
    assert result["holdout_calibrated_error_pct"] == pytest.approx(0)
    noisy = [row for i in range(12) for row in (_estimate(i, 10, day=i), _actual(i, [15, 10][i >= 5], day=i + 0.5))]
    assert costs.score(noisy, "compute", 5)["calibration_factor"] == 1.0


def test_a_later_invoice_does_not_erase_what_was_known_at_the_time():
    rows = [row for i in range(10) for row in (_estimate(i, 10, day=i), _actual(i, 15, day=i + 0.5, label="metered", quantity=15))]
    invoices = [_actual(i, 15, day=20) for i in range(10)]
    assert costs.score(rows + invoices, "compute", 5)["calibration_factor"] == pytest.approx(1.5)


def test_calibration_cannot_see_actuals_that_arrive_after_the_estimate():
    late = [_estimate(i, 10, day=0) for i in range(10)] + [_actual(i, 15, day=1) for i in range(10)]
    assert costs.score(late, "compute", 5)["holdout_count"] == 0


def test_cli_estimates_imports_a_run_and_reports(tmp_path, capsys):
    path = str(tmp_path / "ledger.jsonl")
    costs.CostLedger(tmp_path / "ledger.jsonl").append(cli.registry_prices(T0))
    assert cli.main(["--ledger", path, "estimate", "--id", "e", "--workload", "w", "--model", "gpt-6.2-astra", "--calls", "10",
                     "--input", "100000", "--output", "10000"]) == 0
    assert "$7.0000 [MODEL EST.]" in capsys.readouterr().out
    run = {"dry_run": False, "usage_source": "provider", "batch_id": "b", "model_alias": "gpt-6.2-astra", "input_tokens": 1_000_000,
           "cached_input_tokens": 0, "output_tokens": 0, "verifier_alias": "claude-opus-5-5", "verifier_input_tokens": 0,
           "verifier_cached_input_tokens": 0, "verifier_output_tokens": 40_000}
    runs = tmp_path / "runs.jsonl"
    runs.write_text(json.dumps(run) + "\n" + json.dumps({**run, "dry_run": True}) + "\n")
    (tmp_path / "summary.json").write_text("{}")
    assert cli.main(["--ledger", path, "import-run", str(runs), "--estimate", "e"]) == 4
    runs.write_text(json.dumps(run) + "\n")
    (tmp_path / "summary.json").unlink()
    assert cli.main(["--ledger", path, "import-run", str(runs), "--estimate", "e"]) == 4
    (tmp_path / "summary.json").write_text("{}")
    assert cli.main(["--ledger", path, "import-run", str(runs), "--estimate", "e"]) == 0
    assert cli.main(["--ledger", path, "report"]) == 0
    assert "| inference | 1 | 0 | 16.7% | +16.7% |" in capsys.readouterr().out


def test_import_run_prices_cached_verifier_input_at_the_cached_rate(tmp_path, capsys):
    ledger = costs.CostLedger(tmp_path / "ledger.jsonl")
    ledger.append(cli.registry_prices(T0))
    run = {"dry_run": False, "usage_source": "provider", "batch_id": "b", "model_alias": "gpt-6.2-astra", "input_tokens": 1_000_000,
           "cached_input_tokens": 0, "output_tokens": 0, "verifier_alias": "claude-opus-5-5", "verifier_input_tokens": 1_000_000,
           "verifier_cached_input_tokens": 1_000_000, "verifier_output_tokens": 0}
    (tmp_path / "runs.jsonl").write_text(json.dumps(run) + "\n")
    assert cli.main(["--ledger", str(ledger.path), "import-run", str(tmp_path / "runs.jsonl")]) == 0
    assert ledger.records()[-1].usd == pytest.approx(5.5)


def test_public_price_parsers_ignore_spot_and_missing_models(capsys):
    config = {"openrouter": {"m": "x/m", "gone": "x/gone"}}
    rows = cli.openrouter_prices(T0, config, {"data": [{"id": "x/m", "pricing": {"prompt": "0.000008", "completion": "0.00004"}}]})
    assert [(r.item, r.usd) for r in rows] == [("m", 8.0), ("m", 40.0)]
    base = {"type": "Consumption", "unitOfMeasure": "1 Hour", "productName": "Linux", "skuName": "X", "retailPrice": 3.67}
    items = [base, {**base, "skuName": "X Spot"}, {**base, "productName": "X Windows"}]
    assert [r.usd for r in cli.azure_prices(T0, "eastus", "X", {"Items": items})] == [3.67]
    assert cli.azure_prices(T0, "eastus", "X", {"Items": [base, base]}) == []


def test_shipped_ledger_is_intact_and_the_report_matches_it():
    records = costs.CostLedger(cli.LEDGER).records()
    assert records
    config = yaml.safe_load(cli.CONFIG.read_text(encoding="utf-8"))
    assert cli.REPORT.read_text(encoding="utf-8") == cli.render(records, config)
