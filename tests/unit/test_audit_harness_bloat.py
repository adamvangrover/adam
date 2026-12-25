"""Unit tests for scripts/audit_harness_bloat.py."""

from __future__ import annotations

from pathlib import Path

from scripts.audit_harness_bloat import audit_repo


def test_audit_repo_flags_empty_stubs_oversized_py_and_prompts(tmp_path: Path):
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "empty_stub.py").write_text("", encoding="utf-8")
    (tmp_path / "evals" / "__init__.py").write_text("", encoding="utf-8")

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "big.py").write_text("x = 1\n" * 400, encoding="utf-8")
    (tmp_path / "src" / "small.py").write_text("x = 1\n" * 10, encoding="utf-8")

    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "huge.md").write_text("a" * 9000, encoding="utf-8")

    report = audit_repo(tmp_path, max_py_lines=350, max_prompt_bytes=8192)
    assert report["empty_stubs"] == ["evals/empty_stub.py"]
    assert report["oversized_py_count"] == 1
    assert report["oversized_py_top"][0]["path"] == "src/big.py"
    assert report["oversized_prompts_count"] == 1
    assert report["oversized_prompts_top"][0]["path"] == "prompts/huge.md"
