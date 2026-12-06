"""Observation contract: deterministic ids, value canonicalization, evidence classes, anti-promotion, adapters."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.adam.core.adapters.observation_snapshots import from_observed_snapshot, from_scenario_path
from src.adam.core.observation import (
    EpistemicClass,
    Observation,
    PublicationBasis,
    SourceRef,
    TimeAxes,
    ValueKind,
    epistemic_summary,
    legacy_label_class,
)
from src.adam.core.slice import EPISTEMIC_CLASSES, _laundering_violations

T0 = datetime(2026, 11, 25, tzinfo=timezone.utc)
SHA = "a" * 64
E = EpistemicClass


def _times(**kw):
    base = {"valid_time": T0, "publication_time": T0 + timedelta(hours=20), "publication_basis": "source",
            "retrieval_time": T0 + timedelta(days=1), "recorded_time": T0 + timedelta(days=1)}
    return TimeAxes(**{**base, **kw})


def _obs(**kw):
    source = kw.pop("source", {"source_id": "fred:DGS10", "canonical_uri": "https://fred.stlouisfed.org/x",
                               "artifact_sha256": SHA})
    base = {"instrument_id": "fred:DGS10", "field": "close", "kind": "observed", "unit": "pct",
            "value": Decimal("4.12"), "times": kw.pop("times", _times()), "source": SourceRef(**source)}
    return Observation(**{**base, **kw})


def test_classes_match_the_evidence_gate():
    assert {c.value for c in EpistemicClass} == EPISTEMIC_CLASSES


def test_id_is_deterministic_and_canonicalizes_numbers():
    assert _obs().observation_id == _obs().observation_id
    assert _obs(value=Decimal("100")).observation_id == _obs(value=Decimal("100.000")).observation_id
    assert _obs(value=Decimal("100")).observation_id == _obs(value=Decimal("1E+2")).observation_id
    later = _times(recorded_time=T0 + timedelta(days=9), retrieval_time=T0 + timedelta(days=8))
    assert _obs(times=later).observation_id == _obs().observation_id  # re-ingestion is idempotent
    assert _obs(times=_times(valid_time=T0.astimezone(timezone(timedelta(hours=-5))))).observation_id == \
        _obs().observation_id


@pytest.mark.parametrize("change", [{"field": "open"}, {"unit": "bp"}, {"currency": "EUR"}, {"value": Decimal("4.13")},
                                    {"kind": "quoted"}, {"adjustment_basis": "raw"}, {"instrument_id": "fred:DGS2"}])
def test_id_separates_distinct_values(change):
    assert _obs(**change).observation_id != _obs().observation_id


def test_forecast_id_includes_issue_time_and_canonical_quantiles():
    def fc(issued, q):
        return _obs(kind="forecast", value=None, quantiles=q, source={"source_id": "adam:fc"},
                    times=TimeAxes(valid_time=T0, recorded_time=T0, issued_time=issued, horizon="21d"))
    a = fc(T0 - timedelta(days=21), {"0.9": Decimal("4.5"), "0.1": Decimal("3.9")})
    b = fc(T0 - timedelta(days=21), {"0.10": Decimal("3.90"), "0.90": Decimal("4.50")})
    assert a.observation_id == b.observation_id and [k for k, _ in a.quantiles] == ["0.1", "0.9"]
    assert fc(T0 - timedelta(days=5), b.quantiles).observation_id != a.observation_id
    assert a.epistemic_class is E.MODEL_EST
    with pytest.raises(ValidationError, match="issued_time"):
        _obs(kind="forecast", source={"source_id": "adam:fc"})


@pytest.mark.parametrize("quantiles", [{"0.5": "N/A"}, {"median": "4"}, {"0.5": "4", "0.50": "5"}])
def test_malformed_quantiles_are_validation_errors(quantiles):
    with pytest.raises(ValidationError):
        _obs(kind="forecast", value=None, quantiles=quantiles, source={"source_id": "adam:fc"},
             times=TimeAxes(valid_time=T0, recorded_time=T0, issued_time=T0, horizon="1d"))


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_values_are_rejected(bad):
    with pytest.raises(ValidationError, match="finite"):
        _obs(value=Decimal(bad))


def test_missingness_is_explicit():
    missing = _obs(value=None, missing=True)
    assert missing.epistemic_class is E.PENDING and missing.to_envelope()["payload"]["value"] is None
    with pytest.raises(ValidationError, match="exactly one"):
        _obs(value=None)
    with pytest.raises(ValidationError, match="no value"):
        _obs(missing=True)


@pytest.mark.parametrize("times", [
    {"valid_time": datetime(2026, 11, 25)},
    {"valid_to": T0 - timedelta(days=1)},
    {"publication_time": T0 + timedelta(days=2)},
    {"publication_basis": None},
    {"retrieval_time": T0 + timedelta(days=3)},
])
def test_time_axes_are_aware_and_ordered(times):
    with pytest.raises(ValidationError):
        _times(**times)


def test_observed_needs_full_evidence():
    assert _obs().epistemic_class is E.OBSERVED
    assert _obs(times=_times(publication_basis="upper_bound")).epistemic_class is E.OBSERVED
    assert _obs(times=_times(publication_basis="inferred")).epistemic_class is E.PENDING
    assert _obs(times=_times(publication_time=None, publication_basis=None)).epistemic_class is E.PENDING
    assert _obs(source={"source_id": "x", "canonical_uri": "http://x", "artifact_sha256": SHA}).epistemic_class \
        is E.PENDING
    assert _obs(source={"source_id": "x", "canonical_uri": "https://x"}).epistemic_class is E.PENDING
    mirror_only = {"source_id": "x", "storage_uri": "https://github.com/o/r/releases/download/x", "artifact_sha256": SHA}
    assert _obs(source=mirror_only).epistemic_class is E.PENDING  # ADAM's copy never certifies itself


def test_own_fills_and_manual_quotes_stay_pending_without_a_broker_confirm():
    ledger = {"source_id": "ledger:fills", "internal_ledger_verified": True}
    assert _obs(kind="executed", source=ledger).epistemic_class is E.PENDING
    assert _obs(kind="quoted", source={"source_id": "manual:desk"}).epistemic_class is E.PENDING
    confirm = {"source_id": "broker:ib", "canonical_uri": "https://broker.example/confirm/1", "artifact_sha256": SHA}
    assert _obs(kind="executed", source=confirm).epistemic_class is E.OBSERVED


def test_derived_needs_formula_and_inputs():
    assert _obs(kind="derived", source={"source_id": "adam:calc"}).epistemic_class is E.PENDING
    calc = {"source_id": "adam:calc", "formula": "DGS10 - DGS2", "input_refs": ["obs-a", "obs-b"]}
    assert _obs(kind="derived", source=calc).epistemic_class is E.CALCULATED


@pytest.mark.parametrize("kind", ["synthetic", "estimated", "proxy", "scraped"])
def test_non_market_kinds_never_self_certify(kind):
    full = {"source_id": "x", "canonical_uri": "https://x", "artifact_sha256": SHA, "calibration_id": "cal-1", "seed": 7}
    obs = _obs(kind=kind, source=full)
    assert obs.epistemic_class is E.MODEL_EST
    for claim in ("OBSERVED", "CALCULATED", "SYNTHETIC_CALIBRATED"):
        with pytest.raises(ValidationError, match="exceeds the evidence"):
            _obs(kind=kind, source=full, claimed_epistemic_class=claim)


def test_claims_may_only_downgrade():
    for claim in ("MODEL_EST", "STATIC_FIXTURE", "PENDING", "REJECTED"):
        assert _obs(claimed_epistemic_class=claim).epistemic_class.value == claim
    with pytest.raises(ValidationError, match="exceeds the evidence"):
        _obs(times=_times(publication_basis="inferred"), claimed_epistemic_class="OBSERVED")
    assert _obs(contested=True).epistemic_class is E.PENDING
    assert _obs(contested=True, claimed_epistemic_class="REJECTED").epistemic_class is E.REJECTED


def test_observations_are_immutable():
    with pytest.raises(ValidationError):
        _obs().value = Decimal("1")  # type: ignore[misc]
    fc = _obs(kind="forecast", value=None, quantiles={"0.5": Decimal("4")}, source={"source_id": "adam:fc"},
              times=TimeAxes(valid_time=T0, recorded_time=T0, issued_time=T0, horizon="1d"))
    assert isinstance(fc.quantiles, tuple)
    with pytest.raises(TypeError):
        fc.quantiles[0][1] = Decimal("9")  # type: ignore[index]


def test_envelope_carries_currency_and_lag():
    env = _obs(currency="USD").to_envelope()
    assert env["payload"]["currency"] == "USD" and env["lag_business_days"] is None
    assert _obs().to_envelope(as_of=datetime(2026, 12, 1).date())["lag_business_days"] == 4  # Wed -> next Tue
    shifted = _obs(times=_times(valid_time=T0.astimezone(timezone(timedelta(hours=-5)))))
    assert shifted.to_envelope(as_of=datetime(2026, 12, 1).date())["lag_business_days"] == 4


def test_legacy_labels_never_promote():
    assert legacy_label_class("[VERIFIED]", E.MODEL_EST) is E.MODEL_EST
    assert legacy_label_class("VERIFIED", E.OBSERVED) is E.OBSERVED
    assert legacy_label_class("CONTESTED", E.OBSERVED) is E.PENDING
    assert legacy_label_class("[MODEL EST.]", E.OBSERVED) is E.MODEL_EST
    assert legacy_label_class("MODEL EST.", E.PENDING) is E.PENDING
    assert legacy_label_class("unverified", E.CALCULATED) is E.PENDING
    with pytest.raises(ValueError):
        legacy_label_class("TRUSTED", E.PENDING)


def test_observed_snapshot_adapter():
    rows = from_observed_snapshot("data/observed/2026H2_observed.json")
    assert len(rows) == 10 * 249 and len({r.observation_id for r in rows}) == len(rows)
    spx = [r for r in rows if r.instrument_id == "fred:SP500"]
    assert all(r.epistemic_class is E.OBSERVED for r in spx)
    assert spx[0].times.publication_basis is PublicationBasis.UPPER_BOUND
    assert spx[0].source.storage_uri == "data/observed/2026H2_observed.json"
    brent = [r for r in rows if r.instrument_id == "fred:DCOILBRENTEU"]
    assert brent[-1].epistemic_class is E.PENDING and "carried_forward" in brent[-1].flags
    assert {r.epistemic_class for r in rows} == {E.OBSERVED, E.PENDING}
    firsts = {r.instrument_id: r for r in reversed(rows)}  # first row may be a carried pre-window close
    assert firsts["fred:DGS10"].epistemic_class is E.PENDING and firsts["fred:SP500"].epistemic_class is E.OBSERVED
    assert rows == from_observed_snapshot("data/observed/2026H2_observed.json")


def test_scenario_adapter_is_synthetic_and_never_observed():
    rows = from_scenario_path("data/scenarios/2026H2_path.json")
    assert rows and all(r.kind is ValueKind.SYNTHETIC and r.epistemic_class is E.MODEL_EST for r in rows)
    assert rows[0].source.seed == 20261112
    with pytest.raises(ValueError, match="not an observed snapshot"):
        from_observed_snapshot("data/scenarios/2026H2_path.json")
    with pytest.raises(ValueError, match="not a synthetic scenario"):
        from_scenario_path("data/observed/2026H2_observed.json")


def test_envelopes_pass_the_evidence_gate():
    rows = from_observed_snapshot("data/observed/2026H2_observed.json") + \
        from_scenario_path("data/scenarios/2026H2_path.json")
    envelopes = [r.to_envelope() for r in rows]
    assert _laundering_violations(envelopes, epistemic_summary(rows)) == []
    assert all(e["epistemic_class"] != "OBSERVED" or e["canonical_uri"].startswith("https://") for e in envelopes)
