"""Unit tests for L0-SIG-07 Ed25519 manifest signing, binding digest, and Tier 2 attestation."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Tuple

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from evals.runner import eval_assurance_gate as gate
from scripts import apply_loop_bundle as alb


def _gen_ed25519_keypair() -> Tuple[bytes, bytes]:
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


def _make_signed_workspace(tmp_path: Path) -> dict:
    priv_pem, pub_pem = _gen_ed25519_keypair()
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    pubkey = tmp_path / "config" / "seal_pubkey.pem"
    pubkey.write_bytes(pub_pem)
    rubric_src = Path(__file__).resolve().parents[2] / "config" / "assurance_rubric.json"
    rubric = tmp_path / "config" / "assurance_rubric.json"
    rubric.write_bytes(rubric_src.read_bytes())

    ev_dir = tmp_path / "artifacts" / "evidence" / "RUN-TEST"
    ev_dir.mkdir(parents=True, exist_ok=True)
    artifact = ev_dir / "record.jsonl"
    artifact.write_text('{"symbol":"SPX","value":6000}\n', encoding="utf-8")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()

    manifest = ev_dir / "manifest.sha256"
    manifest.write_text(f"{digest}  artifacts/evidence/RUN-TEST/record.jsonl\n", encoding="utf-8")

    sig_path, binding_hex, sig_b64 = gate.sign_manifest_payload(
        manifest,
        priv_pem,
        schema_version=gate.DEFAULT_SCHEMA_VERSION,
        ruleset_version=gate.DEFAULT_RULESET_VERSION,
        root=tmp_path,
    )
    return {
        "root": tmp_path,
        "priv_pem": priv_pem,
        "pub_pem": pub_pem,
        "pubkey": pubkey,
        "rubric": rubric,
        "artifact": artifact,
        "manifest": manifest,
        "sig": sig_path,
        "binding_hex": binding_hex,
        "sig_b64": sig_b64,
    }


def test_valid_ed25519_signature_passes(tmp_path: Path):
    ws = _make_signed_workspace(tmp_path)
    got_digest = gate.verify_manifest_signature(
        ws["manifest"],
        sig_path=ws["sig"],
        pubkey_path=ws["pubkey"],
        root=ws["root"],
    )
    assert got_digest == ws["binding_hex"]

    _, info = gate.run_assurance_gate(
        ledger_path=tmp_path / "ledger.json",
        rubric_path=ws["rubric"],
        manifest_path=ws["manifest"],
        pubkey_path=ws["pubkey"],
        require_signature=True,
        root=ws["root"],
    )
    assert info["verified_files"] == 1
    assert info["verified_binding_digest"] == ws["binding_hex"]


def test_tampered_manifest_fails_closed_before_digest_check(tmp_path: Path, monkeypatch):
    ws = _make_signed_workspace(tmp_path)
    # Tamper with manifest bytes after signing
    ws["manifest"].write_text(
        ws["manifest"].read_text(encoding="utf-8").replace("record.jsonl", "tampered.jsonl"),
        encoding="utf-8",
    )

    calls = []
    orig_sig = gate.verify_manifest_signature
    orig_dig = gate.verify_manifest_digests

    def spy_sig(*args, **kwargs):
        calls.append("sig")
        return orig_sig(*args, **kwargs)

    def spy_dig(*args, **kwargs):
        calls.append("digests")
        return orig_dig(*args, **kwargs)

    monkeypatch.setattr(gate, "verify_manifest_signature", spy_sig)
    monkeypatch.setattr(gate, "verify_manifest_digests", spy_dig)

    with pytest.raises(gate.AssuranceGateError, match="L0-SIG-07"):
        gate.run_assurance_gate(
            ledger_path=tmp_path / "ledger.json",
            rubric_path=ws["rubric"],
            manifest_path=ws["manifest"],
            pubkey_path=ws["pubkey"],
            require_signature=True,
            root=ws["root"],
        )
    # Signature check MUST fail before verify_manifest_digests is ever reached
    assert calls == ["sig"]


def test_wrong_key_fails_closed(tmp_path: Path):
    ws = _make_signed_workspace(tmp_path)
    _, wrong_pub = _gen_ed25519_keypair()
    wrong_pub_path = tmp_path / "config" / "wrong_pubkey.pem"
    wrong_pub_path.write_bytes(wrong_pub)

    with pytest.raises(gate.AssuranceGateError, match="L0-SIG-07"):
        gate.verify_manifest_signature(
            ws["manifest"],
            sig_path=ws["sig"],
            pubkey_path=wrong_pub_path,
            root=ws["root"],
        )


def test_missing_signature_fails_closed(tmp_path: Path):
    ws = _make_signed_workspace(tmp_path)
    ws["sig"].unlink()

    with pytest.raises(gate.AssuranceGateError, match="missing manifest signature"):
        gate.verify_manifest_signature(
            ws["manifest"],
            pubkey_path=ws["pubkey"],
            root=ws["root"],
        )


def test_schema_and_ruleset_version_mismatch_fail_closed(tmp_path: Path):
    ws = _make_signed_workspace(tmp_path)

    with pytest.raises(gate.AssuranceGateError, match="L0-SIG-07"):
        gate.verify_manifest_signature(
            ws["manifest"],
            sig_path=ws["sig"],
            pubkey_path=ws["pubkey"],
            schema_version="afos-bitemporal-v2.0",
            ruleset_version=gate.DEFAULT_RULESET_VERSION,
            root=ws["root"],
        )

    with pytest.raises(gate.AssuranceGateError, match="L0-SIG-07"):
        gate.verify_manifest_signature(
            ws["manifest"],
            sig_path=ws["sig"],
            pubkey_path=ws["pubkey"],
            schema_version=gate.DEFAULT_SCHEMA_VERSION,
            ruleset_version="pdil_v30.next.2099-01-01",
            root=ws["root"],
        )


def test_sigstore_missing_bundle_fails_closed(tmp_path: Path):
    ws = _make_signed_workspace(tmp_path)
    with pytest.raises(gate.AssuranceGateError, match="--sigstore"):
        gate.verify_manifest_signature(
            ws["manifest"],
            sigstore=True,
            root=ws["root"],
        )


def test_tier2_approval_ledger_validation(tmp_path: Path):
    ws = _make_signed_workspace(tmp_path)
    rubric = gate.load_rubric(ws["rubric"], root=ws["root"])
    approval_sig = base64.b64encode(
        gate.sign_digest_ed25519(bytes.fromhex(ws["binding_hex"]), ws["priv_pem"])
    ).decode("ascii")

    valid_entry = {
        "run_id": "TIER2-TEST",
        "retrieval_time": "2026-12-22T23:30:00Z",
        "layer0_status": "PASS_TIER2_SIGNED",
        "layer1_rubric_canonical_1_to_5": {
            "scale": "1.0-5.0",
            "grounding_evidence_45": 4.5,
            "reasoning_downside_35": 4.5,
            "learning_reusability_20": 4.5,
            "provisional_weighted_score": 4.5,
        },
        "catalyst_transitions": [],
        "tier2_approval": {
            "approved_by": "adamvangrover",
            "approval_sig": approval_sig,
            "ts_utc": "2026-12-22T23:30:00Z",
            "manifest_digest": ws["binding_hex"],
            "schema_version": gate.DEFAULT_SCHEMA_VERSION,
            "ruleset_version": gate.DEFAULT_RULESET_VERSION,
        },
        "tier2_human_approval_required": False,
        "capital_mutation_authorized": False,
    }
    assert gate.validate_ledger_entry(valid_entry, rubric, pubkey_path=ws["pubkey"], root=ws["root"]) == 4.5

    # Tampered manifest_digest fails closed
    tampered = json.loads(json.dumps(valid_entry))
    tampered["tier2_approval"]["manifest_digest"] = "0" * 64
    with pytest.raises(gate.AssuranceGateError, match="L0-SIG-07"):
        gate.validate_ledger_entry(tampered, rubric, pubkey_path=ws["pubkey"], root=ws["root"])

    # Missing tier2_approval when tier2_human_approval_required is False fails closed
    unsigned = json.loads(json.dumps(valid_entry))
    del unsigned["tier2_approval"]
    with pytest.raises(gate.AssuranceGateError, match="L0-SIG-07"):
        gate.validate_ledger_entry(unsigned, rubric, pubkey_path=ws["pubkey"], root=ws["root"])


def test_apply_loop_bundle_signs_and_verifies_manifest(tmp_path: Path):
    priv_pem, pub_pem = _gen_ed25519_keypair()
    pubkey = tmp_path / "seal_pubkey.pem"
    pubkey.write_bytes(pub_pem)

    header = {
        "record_type": "header",
        "schema_version": "afos-bitemporal-v1.0",
        "snapshot_id": "20261222-test-sig",
        "revision": 1,
        "mode": "CAPTURE_PASS1",
        "ts_recv": "2026-12-22T20:00:00Z",
        "pass_stage": "PASS1_RAW",
    }
    feed = {
        "record_type": "feed",
        "symbol": "SPX",
        "asset_class": "equity",
        "value": 6050.25,
        "ts_event": "2026-12-22",
        "ts_recv": "2026-12-22T20:00:00Z",
        "source": "stooq",
        "settlement": "PASS2_FINAL",
    }
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(
        json.dumps({"records": [header, feed], "patches": []}),
        encoding="utf-8",
    )

    res = alb.apply_loop_bundle(
        bundle_path,
        snapshots_root=tmp_path / "snapshots",
        root=tmp_path,
        mode="PUBLISH_SEAL",
        seal=True,
        seal_key=priv_pem.decode("utf-8"),
        pubkey_path=pubkey,
        require_signature=True,
    )
    assert res["sig_path"] is not None and res["sig_path"].is_file()
    assert res["binding_digest"] is not None
    assert res["verified_files"] == 1


def test_committed_tier2_attestation_verifies_against_pinned_pubkey():
    repo = gate.REPO_ROOT
    manifest = repo / "artifacts" / "evidence" / "ADAM-TIER2-MANIFEST-SIGNING-20261222" / "manifest.sha256"
    prov = repo / "artifacts" / "evidence" / "ADAM-TIER2-MANIFEST-SIGNING-20261222" / "prov_audit.jsonld"
    rc = gate.main([
        "--manifest", str(manifest.relative_to(repo)),
        "--prov", str(prov.relative_to(repo)),
        "--require-signature",
    ])
    assert rc == 0
