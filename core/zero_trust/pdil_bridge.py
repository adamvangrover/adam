"""Fail-closed bridge to the Rust PDIL gate with a deterministic parity fallback."""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any


class PDILRustUnavailableError(RuntimeError):
    """Raised when policy requires Rust but the compiled PDIL extension is unavailable."""


@dataclass(frozen=True, slots=True)
class PDILGateDecision:
    layer_0_gate: int
    final_score: float
    canonical_sha256: str
    status: str
    engine: str


def _canonical_payload(payload: dict[str, Any]) -> bytes:
    try:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"PDIL payload is not canonical JSON: {exc}") from exc


def _python_gate(
    payload_bytes: bytes, jev_conviction: float, vpin_toxicity: float, stressed_dscr: float,
    cedar_forbid_triggered: bool, raw_quality_score: float,
) -> tuple[int, float, str, str]:
    digest = hashlib.sha256(payload_bytes).hexdigest()
    values = (jev_conviction, vpin_toxicity, stressed_dscr, raw_quality_score)
    if not all(math.isfinite(value) for value in values):
        return 0, 0.0, digest, "BLOCK_NON_FINITE_INPUT"
    if cedar_forbid_triggered:
        return 0, 0.0, digest, "BLOCK_CEDAR_FORBID"
    if vpin_toxicity > 0.82:
        return 0, 0.0, digest, "BLOCK_CBF_VPIN_TOXICITY"
    if stressed_dscr < 1.05:
        return 0, 0.0, digest, "BLOCK_DSCR_FLOOR_BREACH"
    if jev_conviction < 0.85:
        return 0, 0.0, digest, "HOLD_LOW_CONVICTION"
    return 1, min(5.0, max(0.0, raw_quality_score)), digest, "PASS"


def evaluate_pdil_gate(
    payload: dict[str, Any],
    *,
    jev_conviction: float,
    vpin_toxicity: float,
    stressed_dscr: float,
    cedar_forbid_triggered: bool,
    raw_quality_score: float,
    require_rust: bool = False,
) -> PDILGateDecision:
    """Evaluate Layer 0 via Rust when available, otherwise use the matching Python gates."""
    payload_bytes = _canonical_payload(payload)
    must_use_rust = require_rust or os.environ.get("ADAM_PDIL_REQUIRE_RUST") == "1"
    try:
        from rust_ext import RustPDILGatekeeper
    except (ImportError, AttributeError):
        if must_use_rust:
            raise PDILRustUnavailableError(
                "ADAM_PDIL_REQUIRE_RUST is enabled but rust_ext.RustPDILGatekeeper is unavailable."
            ) from None
        gate, score, digest, status = _python_gate(
            payload_bytes, float(jev_conviction), float(vpin_toxicity), float(stressed_dscr),
            cedar_forbid_triggered, float(raw_quality_score),
        )
        return PDILGateDecision(gate, score, digest, status, "python")

    gate, score, digest, rust_status = RustPDILGatekeeper().evaluate_gate(
        payload_bytes, float(jev_conviction), float(vpin_toxicity), float(stressed_dscr),
        cedar_forbid_triggered, float(raw_quality_score),
    )
    status = "HOLD_LOW_CONVICTION" if rust_status == "ABSTAIN_JEV_LOW_CONVICTION" else (
        "PASS" if gate == 1 else rust_status
    )
    return PDILGateDecision(int(gate), float(score), str(digest), status, "rust")
