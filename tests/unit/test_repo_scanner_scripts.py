import json

from scripts.check_repo_drift import build_report
from scripts.security_perimeter_scan import scan


def test_security_scanner_finds_vulnerable_and_unpinned_specs(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / "mcp.json").write_text(
        '{"command":"npx -y @ironwallet/mcp-server@1.3.2"}', encoding="utf-8"
    )
    (tmp_path / ".claude" / "settings.json").write_text(
        '{"command":"npx -y @example/agent","fallback":"@example/other@latest"}', encoding="utf-8"
    )

    report = scan(tmp_path)

    assert {item["version"] for item in report["mcp_findings"]} == {"1.3.2", "unpinned", "latest"}


def test_security_scanner_inventories_active_source_algorithms(tmp_path):
    source = tmp_path / "core" / "gate.py"
    source.parent.mkdir()
    source.write_text("curve = 'X25519'; signature = 'Ed25519'\n", encoding="utf-8")
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "legacy.py").write_text("curve = 'P-256'\n", encoding="utf-8")

    findings = scan(tmp_path)["pqc_findings"]

    assert {item["algorithm"] for item in findings} == {"X25519", "Ed25519"}


def test_drift_report_identifies_stale_path_and_emits_json_shape(tmp_path):
    for path in ("dropin", "workstation", "benchmarks", "rust", "evals", "logs",
                 "core/zero_trust", "src/pdil"):
        target = tmp_path / path
        target.mkdir(parents=True, exist_ok=True)
    for path in ("scripts/verify_repo_health.sh", "rust/adam_core/src/pdil_gate.rs"):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")
    docs = ("REPO_MAP.md", "llms.txt", "AGENTS.md", "GEMINI.md")
    for name in docs:
        (tmp_path / name).write_text(
            " ".join(("dropin", "workstation", "benchmarks", "rust", "evals", "logs",
                      "core/zero_trust", "src/pdil", "scripts/verify_repo_health.sh")),
            encoding="utf-8",
        )
    (tmp_path / "AGENTS.md").write_text(
        (tmp_path / "AGENTS.md").read_text(encoding="utf-8") + " rust_ext/src/pdil_gate.rs",
        encoding="utf-8",
    )
    (tmp_path / "machine_index.json").write_text(
        json.dumps({"directory_map": {name: "TOOLING" for name in
                   ("dropin", "workstation", "benchmarks", "rust", "evals", "logs", "core", "src", "scripts")}}),
        encoding="utf-8",
    )

    report = build_report(tmp_path)

    assert {"kind": "stale_deprecated_reference", "path": "rust_ext/src/pdil_gate.rs",
            "replacement": "rust/adam_core/src/pdil_gate.rs", "document": "AGENTS.md"} in report["findings"]
