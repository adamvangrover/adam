"""Unit tests: trusted manifest, calibration-weighted consensus, bounded fan-out, PROV-O record."""
import asyncio
import json

import pytest

from src.adam.core.consensus import calibrated_consensus, load_registry
from src.adam.core.fanout import bounded_fanout
from src.adam.core.verify import (MANIFEST, PDIL_RULESETS, REPO_ROOT, load_manifest, manifest_findings,
                                  pdil_findings, prov_record)


def test_committed_manifest_matches_tree():
    assert manifest_findings(load_manifest()) == []
    assert pdil_findings(load_manifest(), REPO_ROOT / PDIL_RULESETS[0]) == []


def test_missing_manifest_fails_closed(tmp_path):
    assert load_manifest(tmp_path / "absent.json") is None
    assert manifest_findings(None) == ["trusted manifest missing or unreadable"]


def test_unpinned_pdil_version_fails(tmp_path):
    pdil = tmp_path / "pdil.json"
    pdil.write_text(json.dumps({"jsonLogic_version": "rogue.v9", "rules": {}}))
    assert pdil_findings(load_manifest(MANIFEST), pdil) == ["PDIL ruleset version not pinned: 'rogue.v9'"]


def test_unpinned_protected_asset_fails():
    manifest = load_manifest()
    manifest["assets"].pop("core/engine/harness/h_ver.py")
    assert "protected asset not pinned: core/engine/harness/h_ver.py" in manifest_findings(manifest)


def test_prov_record_has_prov_o_context():
    record = prov_record({"kit": "k", "layer0_status": "HOLD", "exit_code": 2})
    assert record["@context"]["prov"] == "http://www.w3.org/ns/prov#"
    assert record["adam:layer0_status"] == "HOLD"


def test_consensus_without_calibrated_votes_holds():
    result = calibrated_consensus([], load_registry())
    assert (result["status"], result["decision"], result["total_weight"]) == ("HOLD", None, 0)


def test_fanout_rejects_unbounded_settings():
    with pytest.raises(ValueError):
        asyncio.run(bounded_fanout([], concurrency=0, timeout_s=1, retries=0))


def test_manifest_cannot_add_paths_outside_protected_set():
    manifest = load_manifest()
    manifest["assets"]["../../etc/passwd"] = "00" * 32
    assert manifest_findings(manifest) == ["unexpected manifest asset: ../../etc/passwd"]


def test_stale_pdil_pin_fails_standalone_verify():
    manifest = load_manifest()
    next(iter(manifest["pdil_rulesets"].values()))["sha256"] = "00" * 32
    assert manifest_findings(manifest) == [f"pinned PDIL ruleset digest mismatch: {PDIL_RULESETS[0]}"]


def test_miskeyed_pdil_pin_fails_standalone_verify():
    manifest = load_manifest()
    manifest["pdil_rulesets"] = {"wrong.version": next(iter(manifest["pdil_rulesets"].values()))}
    assert manifest_findings(manifest) == ["PDIL ruleset version not pinned: 'pdil_v30.next.2026-11-25'"]


def test_manifest_approval_block_and_status():
    from src.adam.core.verify import approval_status, build_manifest
    assert approval_status(build_manifest()).startswith("UNSIGNED")
    signed = build_manifest(approval={"approved_by": "reviewer", "approved_at": "t", "base_ref": "origin/x@1"})
    assert approval_status(signed) == "signed by reviewer at t against origin/x@1"
    assert manifest_findings(signed) == []
    assert approval_status({**signed, "approval": "ok"}).startswith("MALFORMED")
    assert approval_status({**signed, "approval": {"approved_by": "r"}}).startswith("INCOMPLETE")


def test_approved_by_requires_base_ref():
    from src.adam.core.cli import main
    assert main(["verify", "--write-manifest", "--approved-by", "r"]) == 4
