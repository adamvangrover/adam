"""Deterministic Market Mayhem build: byte-identical rebuilds, committed artifact fresh, fail-closed inputs."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "build_market_mayhem.py"
KIT = REPO_ROOT / "reports" / "market_mayhem" / "2026-11-25"
pytestmark = pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="build toolchain is pinned to Python 3.12")


def _run(*args, env=None):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=REPO_ROOT,
                          env=env, timeout=60)


def _copy_kit(tmp_path):
    kit = tmp_path / "kit"
    shutil.copytree(KIT, kit, ignore=shutil.ignore_patterns("rendered"))
    return kit


def test_committed_build_is_fresh():
    result = _run("--check")
    assert result.returncode == 0, result.stderr
    for line in (KIT / "rendered" / "BUILD_SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((KIT / "rendered" / name).read_bytes()).hexdigest() == digest


def test_rebuild_is_byte_identical(tmp_path):
    kit = _copy_kit(tmp_path)
    assert _run("--kit", str(kit)).returncode == 0
    first = {p.name: p.read_bytes() for p in (kit / "rendered").iterdir()}
    shutil.rmtree(kit / "rendered")
    assert _run("--kit", str(kit)).returncode == 0
    assert first == {p.name: p.read_bytes() for p in (kit / "rendered").iterdir()}
    assert first == {p.name: p.read_bytes() for p in (KIT / "rendered").iterdir()}
    pdf = first["market_mayhem_2026_11_25.pdf"]
    assert pdf.startswith(b"%PDF-1.4\n") and pdf.endswith(b"%%EOF\n") and b"CreationDate" not in pdf


def test_input_change_makes_check_fail(tmp_path):
    kit = _copy_kit(tmp_path)
    assert _run("--kit", str(kit)).returncode == 0
    (kit / "market_mayhem_2026_11_25.css").write_text(".mm-gate { outline: 1px solid red; }\n")
    result = _run("--kit", str(kit), "--check")
    assert result.returncode == 4 and "stale" in result.stderr


def test_missing_input_fails(tmp_path):
    kit = _copy_kit(tmp_path)
    (kit / "market_mayhem_2026_11_25.csv").unlink()
    assert _run("--kit", str(kit)).returncode == 4


def test_kill_latch_holds(tmp_path):
    latch = tmp_path / "halt"
    latch.write_text("test latch")
    assert _run("--check", env={**os.environ, "ADAM_HALT_FILE": str(latch)}).returncode == 2


def test_stylesheet_cannot_close_style_element(tmp_path):
    kit = _copy_kit(tmp_path)
    (kit / "market_mayhem_2026_11_25.css").write_text("a{}</STYLE><script>alert(1)</script>\n")
    result = _run("--kit", str(kit))
    assert result.returncode == 4 and "</style" in result.stderr


def test_obsolete_render_fails_check_and_is_kept(tmp_path):
    kit = _copy_kit(tmp_path)
    assert _run("--kit", str(kit)).returncode == 0
    obsolete, subdir = kit / "rendered" / "old_issue.pdf", kit / "rendered" / "notes"
    obsolete.write_text("old")
    subdir.mkdir()
    result = _run("--kit", str(kit), "--check")
    assert result.returncode == 4 and "obsolete" in result.stderr
    result = _run("--kit", str(kit))
    assert result.returncode == 0 and "obsolete" in result.stderr
    assert obsolete.exists() and subdir.is_dir()
    obsolete.unlink()
    subdir.rmdir()
    assert _run("--kit", str(kit), "--check").returncode == 0


def test_csv_byte_order_mark_keeps_series_names(tmp_path):
    kit = _copy_kit(tmp_path)
    csv_path = kit / "market_mayhem_2026_11_25.csv"
    csv_path.write_bytes(b"\xef\xbb\xbf" + csv_path.read_bytes())
    assert _run("--kit", str(kit)).returncode == 0
    html = (kit / "rendered" / "market_mayhem_2026_11_25.html").read_text(encoding="utf-8")
    assert "<td>None</td>" not in html


def test_ruleset_without_jsonlogic_version_fails(tmp_path):
    kit = _copy_kit(tmp_path)
    pdil_path = kit / "pdil_v30_next.json"
    pdil = json.loads(pdil_path.read_text(encoding="utf-8"))
    del pdil["jsonLogic_version"]
    pdil_path.write_text(json.dumps(pdil), encoding="utf-8")
    result = _run("--kit", str(kit))
    assert result.returncode == 4 and "jsonLogic_version" in result.stderr
