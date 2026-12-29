"""CI/CD Golden Evaluation Suite (260 cases) deployment gate test."""

from __future__ import annotations

from pathlib import Path

from scripts.run_regulatory_golden_eval import DEFAULT_DATASET, run_golden_evaluation


def test_regulatory_golden_suite_meets_99_percent_triad():
    assert DEFAULT_DATASET.is_file(), f"Missing golden dataset: {DEFAULT_DATASET}"
    summary = run_golden_evaluation(DEFAULT_DATASET)
    assert summary.total_cases >= 250
    assert summary.auto_approve_accuracy >= 0.99
    assert summary.citation_faithfulness_rate == 1.0
    assert summary.otel_completeness_rate == 1.0
    assert summary.ece_calibrated <= 0.05
    assert summary.deployment_gate_passed is True, summary.gate_failures
