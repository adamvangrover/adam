"""Unit tests for PR-04: Market Mayhem errata scrub, raw SHA-256 twins, and PROV-O."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("scrub_market_mayhem", ROOT / "scripts" / "scrub_market_mayhem.py")
scrub = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scrub)


def test_raw_archive_manifest_and_verify_pass():
    manifest_path = ROOT / "archive" / "raw" / "market-mayhem" / "manifest.sha256.json"
    assert manifest_path.is_file(), "Missing archive/raw/market-mayhem/manifest.sha256.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["files"], "Manifest has no snapshotted Market Mayhem editions"

    errors = scrub.verify_scrub(ROOT)
    assert errors == [], f"Market Mayhem errata verification failed: {errors}"


def test_track_record_preserves_pre_baseline_gap_sentinel(tmp_path):
    tr = tmp_path / "track_record.jsonl"
    tr.write_text(
        json.dumps({"event": {"forecast_id": "MM-TEST-01"}, "pre_baseline_gap": True}) + "\n"
        + json.dumps({"event": {"forecast_id": "MM-TEST-02"}}) + "\n",
        encoding="utf-8",
    )
    summary = scrub.load_track_record_checkpoints(tr)
    assert summary["total_records"] == 2
    assert summary["pre_baseline_gap_count"] == 1
    assert summary["preserve_pre_baseline_gap"] is True
    assert "MM-TEST-01" in summary["checkpoints"]


def test_scrub_is_idempotent_and_preserves_canonical_epistemic_tags():
    updated = scrub.apply_scrub(ROOT)
    assert updated == [], f"apply_scrub should be idempotent, modified: {updated}"

    dispatch = ROOT / "market-mayhem" / "dispatches" / "market_mayhem_vol_iv_no_50_year_end_2026_dispatch.html"
    if dispatch.is_file():
        text = dispatch.read_text(encoding="utf-8")
        assert 'data-editorial-tag="[ERRATA]"' in text
        assert "371 bps" in text  # original historical figure preserved, never silently erased
        assert "365-&gt;355 bps" in text  # transparent errata annotation present
