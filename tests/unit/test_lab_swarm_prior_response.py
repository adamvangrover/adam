"""Path B prior-response experiment: herding on a prior re-votes it into the live run; context-only does not."""
import asyncio

from lab.swarm_priors.prior_response import _prior_votes, experiment, main


def test_prior_votes_by_mode():
    prior = {"bearish": 0.9, "bullish": 0.1}
    assert _prior_votes(prior, 10, "context_only") == []
    assert sum(v.data["sentiment"] == "Bearish" for v in _prior_votes(prior, 10, "herd")) == 9
    assert sum(v.data["sentiment"] == "Bullish" for v in _prior_votes(prior, 10, "fade")) == 9


def test_herding_on_a_bearish_prior_drifts_the_live_run_bearish():
    result = asyncio.run(experiment({"bearish": 0.9, "bullish": 0.1}, weight=20, seeds=3, population=6, cycles=2))
    assert result["drift_vs_context_only"]["context_only"] == 0.0
    assert result["drift_vs_context_only"]["herd"] > 0.2
    assert result["epistemic_tag"] == "[MODEL_EST]"


def test_a_latch_halt_is_a_hold_not_a_measurement(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ADAM_HALT_FILE", str(tmp_path / ".adam_halt"))
    (tmp_path / ".adam_halt").write_text("halt")
    assert main(["--seeds", "1", "--population", "2", "--cycles", "1"]) == 2
    assert '"HOLD"' in capsys.readouterr().out
