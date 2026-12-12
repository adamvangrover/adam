import asyncio
import json
import shutil

import pytest
import yaml

from evals.runner import run_benchmark as rb
from evals.runner.model_client import REPO_ROOT, MultiFamilyModelClient
from evals.schemas.benchmark_run import BenchmarkFixture
from tests.evals.conftest import TEST_PROVIDERS, sha256

SMOKE = REPO_ROOT / "evals/fixtures/adam_v1_smoke.jsonl"
SCHEMA = "evals/schemas/benchmark_fixture.schema.json"


class CountingClient(MultiFamilyModelClient):
    def __init__(self, registry):
        super().__init__(registry, dry_run=True)
        self.calls = []

    async def invoke(self, alias, messages, **kw):
        self.calls.append((alias, kw.get("purpose", "primary"), kw.get("temperature")))
        return await super().invoke(alias, messages, **kw)


@pytest.fixture
def bench(repo_tmp, test_registry):
    fixtures = repo_tmp / "fixtures.jsonl"
    shutil.copy(SMOKE, fixtures)
    reg = repo_tmp / "registry.yaml"
    reg.write_text(yaml.safe_dump({"registry_version": "test", "providers": TEST_PROVIDERS}))
    rel = lambda p: p.relative_to(REPO_ROOT).as_posix()  # noqa: E731
    manifest = repo_tmp / "manifest.sha256"
    manifest.write_text(f"{sha256(fixtures)}  {rel(fixtures)}\n{sha256(REPO_ROOT / SCHEMA)}  {SCHEMA}\n")

    def argv(*extra):
        return ["--models", "an-model", "--baseline", "oa-hosted", "--default-verifier", "go-model",
                "--registry", rel(reg), "--fixtures", rel(fixtures), "--manifest", rel(manifest),
                "--out-dir", rel(repo_tmp / "out"), "--concurrency", "3", *extra]
    return {"argv": argv, "args": lambda *extra: rb.build_parser().parse_args(argv(*extra)), "fixtures": fixtures, "manifest": manifest, "client": CountingClient(test_registry)}


def test_dry_run_end_to_end_persists_records_and_summary(bench, repo_tmp):
    summary = asyncio.run(rb.run(bench["args"](), bench["client"]))
    records = [json.loads(line) for line in (repo_tmp / "out/runs.jsonl").read_text().splitlines()]
    assert summary["run_count"] == len(records) > 0 and summary["dry_run"] is True
    assert all(rb.PersistedRunRecord.model_validate(r).dry_run for r in records)
    assert all(t == 0.0 for _, _, t in bench["client"].calls)
    assert {a["model_alias"] for a in summary["arms"]} == {"oa-hosted", "an-model"}
    assert json.loads((repo_tmp / "out/summary.json").read_text())["batch_id"] == summary["batch_id"]
    assert summary["paired_vs_baseline"][0]["candidate_alias"] == "an-model"


def test_manifest_tamper_aborts_before_any_api_call(bench):
    bench["fixtures"].write_text(bench["fixtures"].read_text().replace("Synthetic", "Tampered"))
    with pytest.raises(rb.ManifestError, match="digest mismatch"):
        asyncio.run(rb.run(bench["args"](), bench["client"]))
    assert bench["client"].calls == []


def test_tamper_exit_code_is_hard_abort(bench):
    bench["fixtures"].write_text(bench["fixtures"].read_text() + "\n")
    assert rb.main(bench["argv"]()) == rb.EXIT_HARD_ABORT


@pytest.mark.parametrize("bad", ["/etc/passwd", "evals/../../etc/passwd"])
def test_manifest_rejects_absolute_and_parent_paths(bench, bad):
    bench["manifest"].write_text(bench["manifest"].read_text() + f"{'0' * 64}  {bad}\n")
    with pytest.raises(rb.ManifestError, match="rejected"):
        rb.verify_manifest_or_abort(bench["args"]().fixtures, bench["args"]().manifest, SCHEMA)


def test_cross_family_verifier_rejected_before_spend(bench):
    with pytest.raises(ValueError, match="same-family"):
        asyncio.run(rb.run(bench["args"]("--verifier-map", "an-model=an-persistent"), bench["client"]))
    assert bench["client"].calls == []


def test_none_verifier_rejected_for_non_deterministic_fixtures(bench):
    with pytest.raises(ValueError, match="deterministic-only"):
        asyncio.run(rb.run(bench["args"]("--verifier-map", "an-model=none"), bench["client"]))
    assert bench["client"].calls == []


def test_persistent_eligible_gating_skips_non_eligible_fixtures(bench, test_registry):
    fixtures = [BenchmarkFixture.model_validate_json(x) for x in SMOKE.read_text().splitlines()]
    eligible = {f.fixture_id for f in fixtures if rb.persistent_eligible(test_registry, "an-persistent", f)}
    assert eligible == {f.fixture_id for f in fixtures if f.persistent_eligible and not f.mnpi}
    summary = asyncio.run(rb.run(bench["args"]("--models", "an-persistent"), bench["client"]))
    assert summary["skipped_ineligible"] == len(fixtures) - len(eligible) + 1  # + MNPI fixture for oa-hosted
    assert {(a, p) for a, p, _ in bench["client"].calls if a == "an-persistent"} == {("an-persistent", "primary")}


def test_mnpi_fixture_only_runs_on_vpc_eligible_model(test_registry):
    mnpi = next(BenchmarkFixture.model_validate_json(x) for x in SMOKE.read_text().splitlines()
                if json.loads(x)["mnpi"])
    assert rb.persistent_eligible(test_registry, "oa-vpc", mnpi)
    assert not rb.persistent_eligible(test_registry, "oa-hosted", mnpi)


def test_mnpi_evidence_never_sent_to_non_vpc_verifier(bench, test_registry):
    mnpi = next(BenchmarkFixture.model_validate_json(x) for x in SMOKE.read_text().splitlines()
                if json.loads(x)["mnpi"])
    assert not rb.verifier_eligible(test_registry, "go-model", mnpi)
    assert rb.verifier_eligible(test_registry, "none", mnpi) and rb.verifier_eligible(test_registry, "oa-vpc", mnpi)
    asyncio.run(rb.run(bench["args"]("--models", "oa-vpc", "--baseline", "an-model"), bench["client"]))
    assert len([c for c in bench["client"].calls if c[0] == "oa-vpc"]) == 5  # MNPI fixture skipped


def test_reused_out_dir_refused_before_spend(bench):
    asyncio.run(rb.run(bench["args"](), bench["client"]))
    n = len(bench["client"].calls)
    with pytest.raises(ValueError, match="already holds a batch"):
        asyncio.run(rb.run(bench["args"](), bench["client"]))
    assert len(bench["client"].calls) == n


def test_none_verifier_without_pinned_pdil_scores_zero(repo_tmp, test_registry):
    raw = next(x for x in SMOKE.read_text().splitlines() if json.loads(x)["domain"] == "deterministic_policy")
    fixture = BenchmarkFixture.model_validate_json(raw)
    fixture = fixture.model_copy(update={"layer0_assertions": fixture.layer0_assertions.model_copy(
        update={"pdil_expected": {}, "required_jsonlogic_version": None})})
    run = asyncio.run(rb.execute_single_case(CountingClient(test_registry), fixture, "0" * 64, "oa-hosted", "none",
                                             1, asyncio.Semaphore(1), asyncio.Lock(), repo_tmp / "runs.jsonl",
                                             "b", "A"))
    assert run.layer0.status == "PASS" and run.effective_score == 0.0 and not run.outcome_correct
