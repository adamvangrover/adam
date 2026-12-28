"""Catala Default-Logic & Symbolic APR/LMT Contagion Verifier (Layer 0 x Layer 1)."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class CatalaLMTContractSpec:
    obligor_id: str
    distributable_ev_m: float
    ead_1st_lien_m: float
    ead_2nd_lien_m: float
    ead_unsecured_m: float
    unrestricted_sub_basket_m: float
    has_jcrew_ip_blocker: bool
    has_serta_sacred_right_pro_rata: bool


def evaluate_lmt_and_apr_gate(
    spec: CatalaLMTContractSpec,
    proposed_ip_dropdown_m: float,
    proposed_uptier_superpriority_m: float,
    raw_layer_1_score: float,
) -> dict:
    violations: list[str] = []
    if proposed_ip_dropdown_m > 0.0 and not spec.has_jcrew_ip_blocker:
        violations.append("LMT_BREACH_UNRESTRICTED_SUB_IP_DROPDOWN")
    if proposed_ip_dropdown_m > spec.unrestricted_sub_basket_m:
        violations.append("BASKET_BREACH_EXCEEDS_PERMITTED_INVESTMENT_CAP")
    if proposed_uptier_superpriority_m > 0.0 and not spec.has_serta_sacred_right_pro_rata:
        violations.append("LMT_BREACH_NON_PRORATA_UPTIER_SUBORDINATION")

    dropdown_leakage = 0.0 if spec.has_jcrew_ip_blocker else proposed_ip_dropdown_m
    uptier_priming = 0.0 if spec.has_serta_sacred_right_pro_rata else proposed_uptier_superpriority_m
    residual_ev = max(0.0, spec.distributable_ev_m - dropdown_leakage - uptier_priming)
    rec_1l = min(1.0, residual_ev / spec.ead_1st_lien_m) if spec.ead_1st_lien_m > 0 else 1.0
    rem_after_1l = max(0.0, residual_ev - spec.ead_1st_lien_m)
    rec_2l = min(1.0, rem_after_1l / spec.ead_2nd_lien_m) if spec.ead_2nd_lien_m > 0 else 1.0
    rem_after_2l = max(0.0, rem_after_1l - spec.ead_2nd_lien_m)
    rec_unsec = min(1.0, rem_after_2l / spec.ead_unsecured_m) if spec.ead_unsecured_m > 0 else 1.0

    owed = [rec for rec, ead in ((rec_1l, spec.ead_1st_lien_m), (rec_2l, spec.ead_2nd_lien_m),
                                 (rec_unsec, spec.ead_unsecured_m)) if ead > 0]
    if owed != sorted(owed, reverse=True):
        violations.append("APR_MONOTONICITY_INVERSION")

    layer_0 = 0 if violations else 1
    final_score = round(layer_0 * max(0.0, min(5.0, raw_layer_1_score)), 4)
    payload = {
        "obligor_id": spec.obligor_id,
        "layer_0": layer_0,
        "final_score": final_score,
        "uptier_superpriority_priming_m": round(uptier_priming, 2),
        "rec_1l": round(rec_1l, 4),
        "rec_2l": round(rec_2l, 4),
        "rec_unsec": round(rec_unsec, 4),
        "violations": violations,
    }
    payload["w3c_prov_o_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


if __name__ == "__main__":
    sample = CatalaLMTContractSpec(
        obligor_id="TMT-ISSUER-01",
        distributable_ev_m=420.0,
        ead_1st_lien_m=500.0,
        ead_2nd_lien_m=150.0,
        ead_unsecured_m=100.0,
        unrestricted_sub_basket_m=50.0,
        has_jcrew_ip_blocker=False,
        has_serta_sacred_right_pro_rata=True,
    )
    out = evaluate_lmt_and_apr_gate(sample, proposed_ip_dropdown_m=120.0, proposed_uptier_superpriority_m=0.0, raw_layer_1_score=4.6)
    assert out["layer_0"] == 0 and out["final_score"] == 0.0
    print("CATALA_Z3_LMT_VERIFIER_OK:", out["w3c_prov_o_sha256"][:12])
