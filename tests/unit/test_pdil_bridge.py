import hashlib
import sys
from types import ModuleType

import pytest

from core.zero_trust.pdil_bridge import PDILRustUnavailableError, evaluate_pdil_gate


def test_python_fallback_blocks_vpin_and_hashes_canonical_payload(monkeypatch):
    monkeypatch.setitem(sys.modules, "rust_ext", ModuleType("rust_ext"))

    decision = evaluate_pdil_gate(
        {"k": 1}, jev_conviction=0.9, vpin_toxicity=0.95, stressed_dscr=1.5,
        cedar_forbid_triggered=False, raw_quality_score=4.5,
    )

    assert decision.layer_0_gate == 0
    assert decision.status == "BLOCK_CBF_VPIN_TOXICITY"
    assert decision.canonical_sha256 == hashlib.sha256(b'{"k":1}').hexdigest()
    assert decision.engine == "python"


@pytest.mark.parametrize("required", [True, False])
def test_rust_requirement_fails_closed(monkeypatch, required):
    monkeypatch.setitem(sys.modules, "rust_ext", ModuleType("rust_ext"))
    monkeypatch.setenv("ADAM_PDIL_REQUIRE_RUST", "1" if not required else "0")

    with pytest.raises(PDILRustUnavailableError):
        evaluate_pdil_gate(
            {}, jev_conviction=0.9, vpin_toxicity=0.2, stressed_dscr=1.5,
            cedar_forbid_triggered=False, raw_quality_score=4.5, require_rust=required,
        )


def test_python_fallback_holds_low_conviction(monkeypatch):
    monkeypatch.setitem(sys.modules, "rust_ext", ModuleType("rust_ext"))

    decision = evaluate_pdil_gate(
        {}, jev_conviction=0.8, vpin_toxicity=0.2, stressed_dscr=1.5,
        cedar_forbid_triggered=False, raw_quality_score=4.5,
    )

    assert decision.status == "HOLD_LOW_CONVICTION"


@pytest.mark.parametrize(
    ("inputs", "status"),
    [
        ({"jev_conviction": float("nan")}, "BLOCK_NON_FINITE_INPUT"),
        ({"cedar_forbid_triggered": True}, "BLOCK_CEDAR_FORBID"),
        ({"stressed_dscr": 1.0}, "BLOCK_DSCR_FLOOR_BREACH"),
    ],
)
def test_python_fallback_enforces_remaining_layer0_tripwires(monkeypatch, inputs, status):
    monkeypatch.setitem(sys.modules, "rust_ext", ModuleType("rust_ext"))
    values = {
        "jev_conviction": 0.9, "vpin_toxicity": 0.2, "stressed_dscr": 1.5,
        "cedar_forbid_triggered": False, "raw_quality_score": 4.5,
    }

    decision = evaluate_pdil_gate({}, **(values | inputs))

    assert decision.layer_0_gate == 0
    assert decision.status == status


def test_python_fallback_passes_safe_payload(monkeypatch):
    monkeypatch.setitem(sys.modules, "rust_ext", ModuleType("rust_ext"))

    decision = evaluate_pdil_gate(
        {"k": 1}, jev_conviction=0.9, vpin_toxicity=0.2, stressed_dscr=1.5,
        cedar_forbid_triggered=False, raw_quality_score=4.5,
    )

    assert (decision.layer_0_gate, decision.final_score, decision.status) == (1, 4.5, "PASS")
