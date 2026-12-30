"""Unit tests for the Path-A hot-load capability manifest, slim llms.txt, vendor adapters, MCP bindings, and CLI."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import jsonschema

REPO = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_pruned_collision_and_build_artifacts_absent():
    assert not (REPO / ".Jules").exists(), ".Jules/ case-collision directory must remain pruned"
    assert not (REPO / "adam_project.egg-info").exists(), "adam_project.egg-info/ must remain untracked"
    assert (REPO / ".jules" / "palette.md").is_file()


def test_adam_manifest_matches_schema_and_excludes_path_b():
    manifest = json.loads((REPO / "adam.manifest.json").read_text(encoding="utf-8"))
    schema = json.loads((REPO / "schemas" / "adam_manifest.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=schema)

    assert manifest["default_scope"] == "PATH_A"
    assert manifest["include_lab"] is False
    assert "lab" not in manifest["canonical_paths"]
    assert "lab/" in manifest["excluded_paths"]
    assert "archive/" in manifest["excluded_paths"]
    assert manifest["mcp"]["canonical_server"] == "server/mcp_server.py"

    counts = manifest["counts"]
    assert counts["skills"] >= 34
    assert counts["prompts"] == 50
    assert counts["tasks"] >= 5
    assert counts["workflows"] >= 10
    assert counts["evals"] >= 5
    assert counts["benchmarks"] >= 2
    for key in ("skills", "prompts", "tasks", "workflows", "evals", "benchmarks"):
        assert len(manifest[key]) == counts[key]


def test_llms_txt_is_slim_routing_table_with_absolute_urls():
    text = (REPO / "llms.txt").read_text(encoding="utf-8")
    assert len(text) < 8000, f"llms.txt too large for single-fetch routing ({len(text)} bytes)"
    assert "https://adamvangrover.github.io/adam/adam.manifest.json" in text
    assert "https://raw.githubusercontent.com/adamvangrover/adam/main/adam.manifest.json" in text
    assert "## Legacy root map (Sprint 1 harvest)" not in text


def test_build_instructions_verify_passes():
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "build_instructions.py"), "--verify"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"build_instructions --verify failed:\n{proc.stdout}\n{proc.stderr}"


def test_evals_registry_paths_exist():
    reg = json.loads((REPO / "evals" / "registry.json").read_text(encoding="utf-8"))
    assert reg["policy"]["path_b_excluded_by_default"] is True
    assert len(reg["suites"]) >= 8
    for suite in reg["suites"]:
        assert (REPO / suite["dataset_path"]).is_file(), f"Missing dataset: {suite['dataset_path']}"
        assert (REPO / suite["runner_path"]).is_file(), f"Missing runner: {suite['runner_path']}"


def test_mcp_hotload_bindings_confinement_and_prompt_render():
    hb = _load_module("mcp_hotload_bindings_test", "server/mcp_hotload_bindings.py")

    # Confined skill loading blocks traversal
    blocked = hb._read_confined_skill("../CLAUDE.md")
    assert blocked.startswith("Error:")

    skill_md = hb._read_confined_skill("credit-risk-briefing")
    assert "credit-risk-briefing" in skill_md

    # Prompt rendering prepends Layer 0 header
    rendered = hb._render_library_prompt("ADAM-01", json.dumps({"entity": "ACME Corp"}))
    assert "[LAYER 0" in rendered
    assert "ADAM-01" in rendered


def test_adam_cli_inspect_and_install(tmp_path: Path):
    from src.adam.core.cli import main

    assert main(["inspect", "--json"]) == 0
    assert main(["inspect", "--kind", "skills", "--json"]) == 0
    for target, fname in (
        ("claude", ".mcp.json"),
        ("codex", "codex.adam.json"),
        ("gemini", "gemini.adam.json"),
        ("mcp", "adam.mcp.json"),
    ):
        assert main(["install", "--target", target, "--dest", str(tmp_path)]) == 0
        out = tmp_path / fname
        assert out.is_file()
        cfg = json.loads(out.read_text(encoding="utf-8"))
        assert "server/mcp_server.py" in json.dumps(cfg)


def test_pages_build_mirrors_adam_manifest_and_evals_registry(tmp_path: Path):
    bps = _load_module("build_pages_site_hotload_test", "scripts/build_pages_site.py")
    out = tmp_path / "site"
    skip_npm = (REPO / "analytical-os-template" / "dist").is_dir()
    bps.build(REPO, out, skip_npm=skip_npm, deterministic=True)
    assert (out / "adam.manifest.json").is_file()
    assert (out / "api" / "evals_registry.json").is_file()
    ag_ui = json.loads((out / "ag-ui.json").read_text(encoding="utf-8"))
    agent_card = json.loads((out / ".well-known" / "agent.json").read_text(encoding="utf-8"))
    assert ag_ui["endpoints"]["adamManifest"] == "adam.manifest.json"
    assert agent_card["manifests"]["adamManifest"] == "/adam/adam.manifest.json"
