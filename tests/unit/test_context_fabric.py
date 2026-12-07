"""C3 Invariant F: frozen, content-addressed decision context; mutation is detected, never silently accepted."""

import hashlib
import math

import pytest

from src.adam.core.context_fabric import ContextFabric, ContextFabricError, canonicalize, context_digest, run_decision

CONTEXT = {"obligor": "ACME", "ebitda": 120.5, "debt": [400, 100], "covenants": {"max_leverage_x": 4.5}}


def _source():
    return {"obligor": "ACME", "ebitda": 120.5, "debt": [400, 100], "covenants": {"max_leverage_x": 4.5}}


def test_digest_is_canonical_sha256():
    reordered = {"covenants": {"max_leverage_x": 4.5}, "debt": [400, 100], "ebitda": 120.5, "obligor": "ACME"}
    assert context_digest(CONTEXT) == context_digest(reordered)
    assert context_digest(CONTEXT) == hashlib.sha256(canonicalize(CONTEXT)).hexdigest()
    assert context_digest({"a": [1, 2]}) != context_digest({"a": [2, 1]})


@pytest.mark.parametrize("bad", [{"x": math.nan}, {"x": math.inf}, {"x": {1, 2}}, {"x": object()}])
def test_uncanonicalizable_context_fails(bad):
    with pytest.raises(ContextFabricError):
        canonicalize(bad)
    decision = run_decision(ContextFabric(), bad, lambda ctx: "approve")
    assert (decision.status, decision.exit_code, decision.result) == ("FAIL", 4, None)


def test_snapshot_is_content_addressed_and_immutable():
    fabric = ContextFabric()
    digest = fabric.freeze(_source())
    assert digest == fabric.freeze(_source())
    copy = fabric.get(digest)
    copy["debt"].append(999)
    assert fabric.get(digest) == CONTEXT


def test_unchanged_context_passes():
    fabric = ContextFabric()
    decision = run_decision(fabric, _source(), lambda ctx: sum(ctx["debt"]) / ctx["ebitda"])
    assert decision.status == "PASS" and decision.exit_code == 0 and decision.findings == []
    assert decision.result == pytest.approx(500 / 120.5)
    assert decision.context_sha256 == context_digest(CONTEXT)


@pytest.mark.parametrize("mutate", [
    lambda s: s["debt"].append(250),            # nested list
    lambda s: s["covenants"].update(max_leverage_x=6.0),  # nested dict
    lambda s: s.update(ebitda=200.0),           # top-level value
    lambda s: s.pop("covenants"),               # removal
])
def test_source_mutated_during_decision_holds(mutate):
    source = _source()

    def decide(ctx):
        mutate(source)  # another writer changes the live context mid-decision
        return "approve"

    decision = run_decision(ContextFabric(), source, decide)
    assert decision.status == "HOLD" and decision.exit_code == 2
    assert decision.result is None
    assert any(f.startswith("source context digest mismatch") for f in decision.findings)


def test_decision_never_sees_mid_flight_mutation():
    source, seen = _source(), {}

    def decide(ctx):
        source["ebitda"] = 1.0
        seen["ebitda"] = ctx["ebitda"]
        return "approve"

    assert run_decision(ContextFabric(), source, decide).status == "HOLD"
    assert seen["ebitda"] == 120.5  # the decision computed on the frozen snapshot, not the live dict


@pytest.mark.parametrize("write", [
    lambda ctx: ctx["covenants"].__setitem__("max_leverage_x", 9.9),
    lambda ctx: ctx["debt"].append(1),
    lambda ctx: ctx.pop("obligor"),
])
def test_decision_cannot_write_its_view(write):
    def decide(ctx):  # a write-then-restore would hide the change from a post-hoc digest; the view refuses writes
        write(ctx)
        return "approve"

    decision = run_decision(ContextFabric(), _source(), decide)
    assert decision.status == "FAIL" and decision.result is None


def test_unpaired_surrogate_fails_not_raises():
    decision = run_decision(ContextFabric(), {"name": "\ud800"}, lambda ctx: "approve")
    assert decision.status == "FAIL" and decision.result is None


def test_tampered_snapshot_fails():
    fabric = ContextFabric()

    def decide(ctx):
        digest = context_digest(CONTEXT)
        fabric._store[digest] = fabric._store[digest].replace(b"4.5", b"9.5")
        return "approve"

    decision = run_decision(fabric, _source(), decide)
    assert decision.status == "FAIL" and decision.exit_code == 4 and decision.result is None
    assert "failed its digest check" in decision.findings[0]


def test_decision_error_fails_closed():
    decision = run_decision(ContextFabric(), _source(), lambda ctx: ctx["missing"])
    assert decision.status == "FAIL" and decision.result is None


def test_disk_snapshot_tamper_detected(tmp_path):
    digest = ContextFabric(tmp_path).freeze(_source())
    path = tmp_path / f"{digest}.json"
    assert ContextFabric(tmp_path).get(digest) == CONTEXT
    path.write_bytes(path.read_bytes().replace(b"ACME", b"EVIL"))
    with pytest.raises(ContextFabricError, match="digest check"):
        ContextFabric(tmp_path).get(digest)
    with pytest.raises(ContextFabricError, match="not found"):
        ContextFabric().get("0" * 64)


def test_disk_tamper_detected_even_with_memory_copy(tmp_path):
    fabric, source = ContextFabric(tmp_path), _source()

    def decide(ctx):
        path = tmp_path / f"{context_digest(CONTEXT)}.json"
        path.write_bytes(path.read_bytes().replace(b"ACME", b"EVIL"))
        return "approve"

    decision = run_decision(fabric, source, decide)
    assert decision.status == "FAIL" and "digest check" in decision.findings[0]


def test_unreadable_disk_snapshot_fails_not_raises(tmp_path):
    fabric = ContextFabric(tmp_path)

    def decide(ctx):
        path = tmp_path / f"{context_digest(CONTEXT)}.json"
        path.unlink()
        path.mkdir()  # read_bytes() now raises IsADirectoryError (OSError)
        return "approve"

    decision = run_decision(fabric, _source(), decide)
    assert decision.status == "FAIL" and decision.result is None
