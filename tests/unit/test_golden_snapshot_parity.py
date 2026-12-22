"""Unit tests for adam-golden-snapshot v1.0.0: SHA-256 parity, schema, Pass-2 firewall, and assurance seal."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evals.runner.eval_assurance_gate import AssuranceGateError, ManifestError
from scripts.apply_loop_bundle import (
    FINAL_SETTLEMENT_TAGS,
    QUARANTINED_SETTLEMENT_TAGS,
    SCHEMA_PATH,
    SCHEMA_VERSION,
    Pass2FirewallError,
    SchemaValidationError,
    apply_loop_bundle,
    canonicalize_ndjson,
    enforce_pass2_firewall,
    load_schema,
    sha256_canonical,
    validate_ndjson_records,
    validate_record,
    verify_publish_seal,
)
from scripts.capture_golden_snapshot import (
    _parse_rss_pub_date,
    build_fixture_records,
    capture_golden_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_HTML = REPO_ROOT / "showcase" / "adam_golden_snapshot_showcase.html"
SKILL_MD = REPO_ROOT / "skills" / "adam-golden-snapshot" / "SKILL.md"


# Fixed canonicalization test vectors:
# Browser rule: raw.replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim() -> UTF-8 -> SHA-256 (no trailing newline)
VECTOR_1_CANONICAL = (
    '{"record_type":"header","schema_version":"afos-bitemporal-v1.0","snapshot_id":"gs-vec-01",'
    '"revision":1,"mode":"CAPTURE_PASS1","ts_recv":"2026-12-22T21:00:00Z"}\n'
    '{"symbol":"SPY","asset_class":"equity","value":598.42,"ts_event":"2026-12-22T21:00:00Z",'
    '"ts_recv":"2026-12-22T21:00:00Z","settlement":"FINAL","source":"STOOQ:SPY.US"}'
)
VECTOR_1_EXPECTED_SHA256 = "c99840b769f0e48fdba3f117ec9d8dadd3d441b81c9f184c3cd0b9b268494706"

VECTOR_2_UNICODE_CANONICAL = (
    '{"record_type":"header","schema_version":"afos-bitemporal-v1.0","snapshot_id":"gs-vec-02",'
    '"revision":2,"mode":"PUBLISH_SEAL","ts_recv":"2026-12-22T22:00:00Z"}\n'
    '{"symbol":"CATALYST:ECB","asset_class":"catalyst","value":"ECB holds € deposit rate — Q4",'
    '"ts_event":"2026-12-22","ts_recv":"2026-12-22T22:00:00Z","settlement":"PASS2_FINAL","source":"RSS:ECB"}'
)
VECTOR_2_EXPECTED_SHA256 = "8f98a0cc284827d1209900cb6127ae9f8bdc0b3bbac9734118006b22fbb36644"


def test_sha256_fixed_vectors_and_crlf_trim_parity():
    """Python canonicalization matches the documented browser LF-normalized trimmed SHA-256."""
    assert sha256_canonical(VECTOR_1_CANONICAL) == VECTOR_1_EXPECTED_SHA256
    assert sha256_canonical(VECTOR_2_UNICODE_CANONICAL) == VECTOR_2_EXPECTED_SHA256

    # CRLF + CR + leading/trailing whitespace + trailing newline must hash identically
    noisy_v1 = "\n  \r\n" + VECTOR_1_CANONICAL.replace("\n", "\r\n") + "\r\n\n  "
    assert canonicalize_ndjson(noisy_v1) == VECTOR_1_CANONICAL
    assert sha256_canonical(noisy_v1) == VECTOR_1_EXPECTED_SHA256

    # Raw hashlib check on exact UTF-8 trimmed string without trailing newline
    assert hashlib.sha256(VECTOR_1_CANONICAL.strip().encode("utf-8")).hexdigest() == VECTOR_1_EXPECTED_SHA256
    assert hashlib.sha256(VECTOR_2_UNICODE_CANONICAL.strip().encode("utf-8")).hexdigest() == VECTOR_2_EXPECTED_SHA256


def test_schema_single_source_of_truth_and_all_asset_classes():
    """Schema file defines all 7 asset classes, quarantined tags, and validates fixture records."""
    schema = load_schema(SCHEMA_PATH)
    assert schema["x-schema-version"] == SCHEMA_VERSION
    assert set(schema["definitions"]["assetClass"]["enum"]) == {
        "equity",
        "rates",
        "credit",
        "fx",
        "commodities",
        "crypto",
        "catalyst",
    }
    assert QUARANTINED_SETTLEMENT_TAGS == frozenset(
        {
            "INTRADAY_PENDING_H15",
            "LAG_FRED_H15",
            "LAG_FRED_T3",
            "SETTLED_T1",
            "STALE_T1",
            "STALE_T2",
        }
    )
    assert FINAL_SETTLEMENT_TAGS == frozenset({"PASS2_FINAL", "FINAL"})

    records = build_fixture_records("gs-schema-test")
    header, feeds = validate_ndjson_records(records)
    assert header["schema_version"] == SCHEMA_VERSION
    assert {r["asset_class"] for r in feeds} == {
        "equity",
        "rates",
        "credit",
        "fx",
        "commodities",
        "crypto",
        "catalyst",
    }


@pytest.mark.parametrize(
    "bad_record",
    [
        # Missing required key 'source'
        {
            "symbol": "SPY",
            "asset_class": "equity",
            "value": 598.42,
            "ts_event": "2026-12-22",
            "ts_recv": "2026-12-22T21:00:00Z",
            "settlement": "FINAL",
        },
        # Invalid asset_class
        {
            "symbol": "SPY",
            "asset_class": "real_estate",
            "value": 598.42,
            "ts_event": "2026-12-22",
            "ts_recv": "2026-12-22T21:00:00Z",
            "settlement": "FINAL",
            "source": "STOOQ:SPY.US",
        },
        # Invalid settlement tag
        {
            "symbol": "SPY",
            "asset_class": "equity",
            "value": 598.42,
            "ts_event": "2026-12-22",
            "ts_recv": "2026-12-22T21:00:00Z",
            "settlement": "UNVERIFIED_GUESS",
            "source": "STOOQ:SPY.US",
        },
        # Wrong schema_version on header
        {
            "record_type": "header",
            "schema_version": "afos-bitemporal-v0.9",
            "snapshot_id": "gs-bad",
            "revision": 1,
            "mode": "CAPTURE_PASS1",
            "ts_recv": "2026-12-22T21:00:00Z",
        },
    ],
)
def test_schema_validation_rejects_invalid_records(bad_record):
    with pytest.raises(SchemaValidationError):
        validate_record(bad_record)


def test_pass2_firewall_rejects_pass1_and_existing_revision_overwrites(tmp_path: Path):
    """Pass-2 firewall hard-rejects writes to v1/ or any existing revision directory."""
    final_feed = [
        {
            "symbol": "SPY",
            "asset_class": "equity",
            "value": 599.0,
            "ts_event": "2026-12-22",
            "ts_recv": "2026-12-22T22:00:00Z",
            "settlement": "PASS2_FINAL",
            "source": "STOOQ:SPY.US",
        }
    ]
    with pytest.raises(Pass2FirewallError, match="Pass-1"):
        enforce_pass2_firewall(tmp_path / "snapshots" / "gs-fw" / "v1", final_feed)

    v2_dir = tmp_path / "snapshots" / "gs-fw" / "v2"
    v2_dir.mkdir(parents=True)
    (v2_dir / "snapshot.jsonl").write_text("existing", encoding="utf-8")
    with pytest.raises(Pass2FirewallError, match="existing immutable revision"):
        enforce_pass2_firewall(v2_dir, final_feed)


@pytest.mark.parametrize("quarantined_tag", sorted(QUARANTINED_SETTLEMENT_TAGS))
def test_pass2_firewall_rejects_sealing_every_quarantined_tag(tmp_path: Path, quarantined_tag: str):
    """PUBLISH_SEAL refuses to seal if ANY quarantined settlement tag remains."""
    feeds = [
        {
            "symbol": "DGS10",
            "asset_class": "rates",
            "value": 4.52,
            "ts_event": "2026-12-21",
            "ts_recv": "2026-12-22T21:00:00Z",
            "settlement": quarantined_tag,
            "source": "FRED:DGS10",
        }
    ]
    with pytest.raises(Pass2FirewallError, match=quarantined_tag):
        enforce_pass2_firewall(
            tmp_path / "snapshots" / "gs-q" / "v2",
            feeds,
            mode="PUBLISH_SEAL",
            require_all_final=True,
        )


def test_end_to_end_capture_reconcile_seal_and_assurance_gate(tmp_path: Path):
    """Dry-run CAPTURE_PASS1 -> OPERATOR_LOOP bundle -> RECONCILE_PASS2/PUBLISH_SEAL via eval_assurance_gate."""
    snapshots_root = tmp_path / "snapshots"
    cap = capture_golden_snapshot(
        "gs-e2e-001",
        snapshots_root=snapshots_root,
        root=tmp_path,
        live=False,
    )
    v1_snapshot = cap["snapshot_path"]
    v1_manifest = cap["manifest_path"]
    v1_bytes_before = v1_snapshot.read_bytes()
    assert cap["revision"] == 1
    assert cap["sha256"] == sha256_canonical(v1_snapshot.read_text(encoding="utf-8"))

    # Re-capturing v1 must be rejected as immutable
    with pytest.raises(Pass2FirewallError):
        capture_golden_snapshot("gs-e2e-001", snapshots_root=snapshots_root, root=tmp_path, live=False)

    # Build an exported loop bundle promoting all quarantined records to PASS2_FINAL
    v1_lines = [json.loads(ln) for ln in v1_snapshot.read_text(encoding="utf-8").splitlines()]
    patches = []
    for rec in v1_lines[1:]:
        if rec["settlement"] in QUARANTINED_SETTLEMENT_TAGS:
            patches.append(
                {
                    **rec,
                    "ts_recv": "2026-12-22T22:30:00Z",
                    "settlement": "PASS2_FINAL",
                    "operator_tag": "DATA_FIX",
                    "notes": "Reconciled after H.15 / T+1 settlement",
                }
            )
    bundle_path = tmp_path / "adam-loop-bundle-v2.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "snapshot_id": "gs-e2e-001",
                "base_revision": 1,
                "target_revision": 2,
                "base_sha256": cap["sha256"],
                "ndjson": v1_snapshot.read_text(encoding="utf-8"),
                "patches": patches,
                "operator_feedback": [],
            }
        ),
        encoding="utf-8",
    )

    sealed = apply_loop_bundle(
        bundle_path,
        snapshots_root=snapshots_root,
        root=tmp_path,
        mode="PUBLISH_SEAL",
        seal=True,
    )
    assert sealed["revision"] == 2
    assert sealed["verified_files"] == 1
    assert sealed["patch_block"].startswith("```jsonl\n")
    assert sealed["patch_block"].endswith("\n```")
    # Pass-1 raw archive remained completely untouched
    assert v1_snapshot.read_bytes() == v1_bytes_before
    # On-disk v2 bytes match canonical SHA-256
    v2_text = sealed["snapshot_path"].read_text(encoding="utf-8")
    assert not v2_text.endswith("\n")
    assert sealed["sha256"] == sha256_canonical(v2_text)

    # Assurance gate catches tampering on v2 snapshot
    sealed["snapshot_path"].write_text(v2_text + "\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="digest mismatch"):
        verify_publish_seal(sealed["manifest_path"], sealed["snapshot_path"], root=tmp_path)

    # Assurance gate catches forbidden [Simulated tag
    v1_snapshot.write_text(v1_snapshot.read_text(encoding="utf-8") + " [Simulated]", encoding="utf-8")
    with pytest.raises(AssuranceGateError, match="L0-SIM-01"):
        verify_publish_seal(v1_manifest, v1_snapshot, root=tmp_path)


def test_showcase_html_and_skill_contract_markers():
    """Verify standalone UI and SKILL.md expose all required contract hooks."""
    html = SHOWCASE_HTML.read_text(encoding="utf-8")
    for needle in (
        "loadJsonlPayload",
        "mergePatchLines",
        "06 // LLM HARNESS",
        "THESIS",
        "DATA_FIX",
        "SIGNAL_CONFIRM",
        "Copy Prompt Bundle",
        "Export Loop Bundle",
        "adam-loop-bundle-v",
        "Ingest LLM Patch",
        'crypto.subtle.digest("SHA-256"',
    ):
        assert needle in html, f"Missing required UI hook/marker: {needle}"

    skill = SKILL_MD.read_text(encoding="utf-8")
    for needle in (
        "name: adam-golden-snapshot",
        "CAPTURE_PASS1",
        "OPERATOR_LOOP",
        "RECONCILE_PASS2",
        "PUBLISH_SEAL",
        "afos-bitemporal-v1.0",
        "INTRADAY_PENDING_H15",
        "LAG_FRED_H15",
        "LAG_FRED_T3",
        "SETTLED_T1",
        "STALE_T1",
        "STALE_T2",
        "PASS2_FINAL",
    ):
        assert needle in skill, f"Missing required SKILL.md marker: {needle}"


def test_chronological_patch_order_provenance_and_failed_seal_retry(tmp_path: Path):
    """Newer pasted patches win over older feedback, provenance persists, and failed seals do not block retry."""
    snapshots_root = tmp_path / "snapshots"
    cap = capture_golden_snapshot("gs-reg-001", snapshots_root=snapshots_root, root=tmp_path, live=False)
    v1_text = cap["snapshot_path"].read_text(encoding="utf-8")
    v1_lines = [json.loads(ln) for ln in v1_text.splitlines()]
    assert v1_lines[0]["provenance"]["synthetic"] is True
    assert all(rec["source"].startswith("FIXTURE:") for rec in v1_lines[1:])

    reconciled_base = [
        {**rec, "ts_recv": "2026-12-22T22:00:00Z", "settlement": "PASS2_FINAL"}
        for rec in v1_lines[1:]
        if rec["settlement"] in QUARANTINED_SETTLEMENT_TAGS
    ]
    inline_dgs10 = {**reconciled_base[1], "symbol": "DGS10", "value": 4.53, "notes": "earlier inline"}
    newer_dgs10 = {**reconciled_base[1], "symbol": "DGS10", "value": 4.57, "notes": "newer pasted"}

    # 1. A failed seal containing [Simulated must abort pre-write and NOT reserve v2/
    bad_bundle = tmp_path / "bad-bundle.json"
    bad_bundle.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "snapshot_id": "gs-reg-001",
                "base_revision": 1,
                "target_revision": 2,
                "ndjson": v1_text,
                "patches": [*reconciled_base, {**newer_dgs10, "notes": "[Simulated note]"}],
                "operator_feedback": [{"tag": "DATA_FIX", "patch": inline_dgs10}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AssuranceGateError, match="L0-SIM-01"):
        apply_loop_bundle(bad_bundle, snapshots_root=snapshots_root, root=tmp_path, seal=True)
    assert not (snapshots_root / "gs-reg-001" / "v2").exists()

    # 2. Retry on v2 succeeds; newer pasted value (4.57) wins over older inline feedback (4.53)
    good_bundle = tmp_path / "good-bundle.json"
    good_bundle.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "snapshot_id": "gs-reg-001",
                "base_revision": 1,
                "target_revision": 2,
                "ndjson": v1_text,
                "patches": [*reconciled_base, inline_dgs10, newer_dgs10],
                "operator_feedback": [{"tag": "DATA_FIX", "patch": inline_dgs10}],
            }
        ),
        encoding="utf-8",
    )
    sealed = apply_loop_bundle(good_bundle, snapshots_root=snapshots_root, root=tmp_path, seal=True)
    v2_lines = [json.loads(ln) for ln in sealed["snapshot_path"].read_text(encoding="utf-8").splitlines()]
    assert v2_lines[0]["parent_sha256"] == cap["sha256"]
    assert v2_lines[0]["provenance"]["synthetic"] is True
    dgs10 = next(r for r in v2_lines[1:] if r["symbol"] == "DGS10")
    assert dgs10["value"] == 4.57


def test_rss_pubdate_parsing_preserves_publication_timestamp():
    """RSS catalyst ts_event uses item pubDate rather than capture date."""
    import xml.etree.ElementTree as ET

    item = ET.fromstring("<item><title>FOMC</title><pubDate>Wed, 18 Dec 2026 19:00:00 GMT</pubDate></item>")
    assert _parse_rss_pub_date(item, "2026-12-22") == "2026-12-18T19:00:00Z"
