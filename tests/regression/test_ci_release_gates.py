"""Regression seam tests for v30.3 CI / release-tag gating and epistemic tag isolation.

Covers:
1. Pull Request Labeler avoids GitHub's restricted ``pull_request_target`` trigger.
2. Release Hot-Load Pack Gate blocks tag publishing unless boot/lockfile/manifest
   integrity, Pages QA Gate, Python Unit, and Daily Ritual checks pass.
3. ``daily_ritual.daily_ritual`` imports and runs fallback cleanly without optional
   ``openai`` / ``litellm`` packages installed.
4. ``scripts/build_pages_site.py`` preserves canonical epistemic tags strictly
   separated from ``data-editorial-tag`` editorial labels.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pr_labeler_avoids_restricted_pull_request_target() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "pr-labeler.yml"
    doc = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    triggers = doc.get("on", doc.get(True))
    assert "pull_request_target" not in str(triggers)
    assert "pull_request" in str(triggers)
    triage_job = doc["jobs"]["triage"]
    assert "github.repository" in str(triage_job.get("if", ""))


def test_release_pack_blocks_on_required_gates_and_integrity() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "release-pack.yml"
    raw = wf_path.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    steps = doc["jobs"]["verify-and-pack"]["steps"]
    step_runs = "\n".join(str(s.get("run", "")) for s in steps)

    assert "scripts/boot_sec_check.sh" in step_runs
    assert "sha256sum -c manifest.sha256" in step_runs
    assert "scripts/verify_pages_site.py" in step_runs
    assert "daily_ritual/daily_ritual.py" in step_runs
    assert "CI / Python Unit" in step_runs
    assert "Pages QA Gate" in step_runs
    assert "Daily Ritual & Flywheel Evaluation" in step_runs

    # Publish step must come after all verification gates
    step_names = [s.get("name", "") for s in steps]
    gate5_idx = next(i for i, n in enumerate(step_names) if "Gate 5" in n)
    pub_idx = next(i for i, n in enumerate(step_names) if "Publish GitHub Release" in n)
    assert gate5_idx < pub_idx


def test_daily_ritual_imports_and_falls_back_without_optional_sdks(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    script_path = REPO_ROOT / "daily_ritual" / "daily_ritual.py"
    with mock.patch.dict(sys.modules, {"openai": None, "litellm": None}):
        spec = importlib.util.spec_from_file_location("daily_ritual_script_under_test", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        prompt = mod.get_master_prompt()
        assert "PROTOCOL ARCHITECT_INFINITE" in prompt
        fallback = mod.call_llm("ctx")
        assert "JULES' RATIONALE" in fallback


def test_scheduled_data_workflows_open_pull_requests_instead_of_pushing_to_main() -> None:
    for workflow_name, expected_branch in (
        ("pipeline-refresh.yml", "automation/institutional-pipeline-refresh"),
        ("fred-daily-rates.yml", "automation/fred-daily-rates"),
    ):
        wf_path = REPO_ROOT / ".github" / "workflows" / workflow_name
        raw = wf_path.read_text(encoding="utf-8")
        doc = yaml.safe_load(raw)
        steps = [step for job in doc["jobs"].values() for step in job.get("steps", [])]
        assert "git push" not in raw
        assert any(
            step.get("uses", "").startswith("peter-evans/create-pull-request@")
            and step.get("with", {}).get("branch") == expected_branch
            for step in steps
        )


def test_daily_ritual_leaves_git_writes_to_pull_request_action(monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    script_path = REPO_ROOT / "daily_ritual" / "daily_ritual.py"
    spec = importlib.util.spec_from_file_location("daily_ritual_git_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with mock.patch.object(mod.subprocess, "run") as git_run:
        mod.create_branch_and_commit("ignored in Actions", [])
    git_run.assert_not_called()


def test_build_pages_site_preserves_canonical_epistemic_tags() -> None:
    import scripts.build_pages_site as bps

    assert bps.CANONICAL_EPISTEMIC_TAGS == (
        "LIVE_OBSERVED",
        "STRESS_SIM_TAIL",
        "FEED_REQ",
        "API_HYDRATE",
    )
    assert "[OBSERVED]" in bps.EDITORIAL_TAGS
    assert "[CALCULATED]" in bps.EDITORIAL_TAGS
    assert "[MODEL EST.]" in bps.EDITORIAL_TAGS
    assert "[PENDING]" in bps.EDITORIAL_TAGS
    assert "[REJECTED]" in bps.EDITORIAL_TAGS
    # Ensure no editorial tag leaks into canonical epistemic tags
    assert set(bps.CANONICAL_EPISTEMIC_TAGS).isdisjoint(set(bps.EDITORIAL_TAGS))
