"""C4: apps/studio is presentation only — no execution-path imports, no Python, no pnpm in Path A CI."""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / "apps" / "studio"
SKIP = {"node_modules", "dist"}
SOURCES = [p for p in STUDIO.rglob("*") if p.is_file() and not SKIP & set(p.relative_to(STUDIO).parts)]
CODE = [p for p in SOURCES if p.suffix in {".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".html"}]
IMPORT = re.compile(r"""(?:\bimport\b[^'"();]*?\bfrom\s*|\bimport\s*\(?\s*|\brequire\s*\(\s*)['"]([^'"]+)['"]""")
EXECUTION = re.compile(r"src[./]adam|\bcore[./](?:engine|agents|infrastructure)|child_process|worker_threads|"
                       r"\bpython3?\b|\bspawn\s*\(|\bexecSync\b|\beval\s*\(|new\s+Function\s*\(")
NODE_BUILTINS = {"node:fs", "node:fs/promises", "node:http", "node:path", "node:url"}
PATH_A_WORKFLOWS = ("ci-redteam.yml", "ci-python-unit.yml")


def test_studio_has_no_python_or_package_dependencies():
    assert not [p for p in SOURCES if p.suffix == ".py"]
    pkg = json.loads((STUDIO / "package.json").read_text())
    assert not pkg.get("dependencies") and not pkg.get("devDependencies")


def test_studio_imports_only_node_builtins_or_relative_files():
    bad = []
    for path in CODE:
        for spec in IMPORT.findall(path.read_text(encoding="utf-8")):
            if not (spec in NODE_BUILTINS or spec.startswith("./") or spec.endswith(".js") and "/" not in spec):
                bad.append(f"{path.relative_to(ROOT)}: {spec}")
    assert not bad, bad


def test_studio_references_no_execution_path_modules():
    bad = [f"{p.relative_to(ROOT)}: {m.group(0)}" for p in CODE for m in EXECUTION.finditer(p.read_text())]
    assert not bad, bad


def test_dashboard_fetches_only_same_origin_artifacts():
    app = (STUDIO / "src" / "app.js").read_text()
    assert "http://" not in app and "https://" not in app and "innerHTML" not in app
    assert re.findall(r"fetch\((\w+)", app) == ["path"]  # every fetch goes through the artifacts/ path guard


def test_published_artifacts_are_indexed_and_current():
    index = json.loads((STUDIO / "src" / "artifacts" / "index.json").read_text())
    for entry in index["artifacts"]:
        assert (STUDIO / "src" / entry["path"]).is_file(), entry
        assert (ROOT / entry["source"]).exists(), entry
    evidence = next(e for e in index["artifacts"] if e["kind"] == "evidence_header")
    assert (STUDIO / "src" / evidence["path"]).read_bytes() == (ROOT / evidence["source"]).read_bytes()
    proc = subprocess.run([sys.executable, "scripts/publish_studio_artifacts.py", "--check"], cwd=ROOT,
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_path_a_ci_never_requires_node_or_pnpm():
    for name in PATH_A_WORKFLOWS:
        text = (ROOT / ".github" / "workflows" / name).read_text()
        body = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        assert not re.search(r"pnpm|setup-node|\bnpm\b|\bnode\b", body), name
