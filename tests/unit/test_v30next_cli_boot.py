"""Sprint 0 `adam` CLI slice, kill latch and scripts/boot_sec_check.sh exit codes (0 PASS / 2 HOLD / 4 FAIL)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.adam.core.cli import DEFAULT_KIT, main

ROOT = Path(__file__).resolve().parents[2]


def _kit(tmp_path: Path) -> Path:
    kit = tmp_path / "kit"
    shutil.copytree(DEFAULT_KIT, kit)
    return kit


def test_slice_on_unsealed_kit_holds(capsys):
    assert main(["slice", "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["layer0_status"] == "HOLD"
    assert report["jsonLogic_version"] == "pdil_v30.next.2026-11-25"
    assert report["effective_autonomous_score"] == 0.0
    assert report["inputs"]["evaluator_integrity_ok"] is True


def test_halt_latch_blocks_cli(tmp_path, monkeypatch):
    latch = tmp_path / ".adam_halt"
    latch.write_text("drill")
    monkeypatch.setenv("ADAM_HALT_FILE", str(latch))
    assert main(["slice"]) == 2
    assert main(["halt-status"]) == 2


def test_epistemic_laundering_fails(tmp_path):
    kit = _kit(tmp_path)
    prov_path = next(kit.glob("*.prov.json"))
    prov = json.loads(prov_path.read_text())
    prov["evidence_envelopes"][0]["claimed_epistemic_class"] = "OBSERVED"
    prov_path.write_text(json.dumps(prov))
    assert main(["slice", "--kit", str(kit)]) == 4


def test_tampered_pdil_fails(tmp_path):
    kit = _kit(tmp_path)
    pdil = kit / "pdil_v30_next.json"
    pdil.write_text(pdil.read_text().replace("450", "900"))
    assert main(["slice", "--kit", str(kit)]) == 4


def test_missing_kit_fails(tmp_path):
    assert main(["slice", "--kit", str(tmp_path)]) == 4


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash required")
def test_boot_sec_check_holds_on_latch(tmp_path):
    latch = tmp_path / ".adam_halt"
    latch.write_text("drill")
    proc = subprocess.run(["bash", "scripts/boot_sec_check.sh"], cwd=ROOT, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "ADAM_HALT_FILE": str(latch)}, timeout=60)
    assert proc.returncode == 2
    assert "kill latch present" in proc.stdout


def test_entrypoint_guard(tmp_path):
    guard = ROOT / "deploy" / "entrypoint_guard.sh"
    latch = tmp_path / ".adam_halt"
    env = {"PATH": "/usr/bin:/bin", "ADAM_HALT_FILE": str(latch)}
    assert subprocess.run(["sh", str(guard), "true"], env=env).returncode == 0
    latch.write_text("drill")
    assert subprocess.run(["sh", str(guard), "true"], env=env, capture_output=True).returncode == 2
