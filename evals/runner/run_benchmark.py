"""ADAM multi-family benchmark runner (Stage A screening / Stage B promotion).

Order of operations is fail-closed: manifest integrity -> registry -> every (model, verifier) pair is
cross-family -> only then any API call. Exit codes: 0 done, 4 hard abort (Layer 0 doctrine).
"""
import argparse
import asyncio
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from pydantic import Field, ValidationError

from evals.runner.model_client import (
    NO_VERIFIER, ModelRegistry, MultiFamilyModelClient, _resolve_confined_path, load_registry,
)
from evals.runner.prompt_builder import build_blind_verifier_payload, build_model_prompt_payload, parse_json_object
from evals.runner.scorer import (
    ScoredRun, VerifierJudgment, compare_arms_paired, load_gates, rank_arms, score_run, summarize_arm,
)
from evals.schemas.benchmark_run import BenchmarkFixture, BenchmarkRunRecord

DEFAULT_FIXTURES = "evals/fixtures/adam_v1_240.jsonl"
DEFAULT_MANIFEST = "evals/fixtures/manifest.sha256"
DEFAULT_SCHEMA = "evals/schemas/benchmark_fixture.schema.json"
EXIT_HARD_ABORT = 4


class ManifestError(RuntimeError):
    """Fixture integrity failure: the run must abort before any API call."""


class PersistedRunRecord(BenchmarkRunRecord):
    batch_id: str
    stage: str
    dry_run: bool = False
    provenance_intact: bool = True
    layer0_reasons: List[str] = Field(default_factory=list)
    projected_batch_cost_usd: float = Field(0.0, ge=0.0)
    verifier_cached_input_tokens: int = Field(0, ge=0)
    usage_source: str = "provider"
    recorded_at: str


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_entry_path(rel: str) -> Path:
    if not rel or rel.startswith("/") or ".." in Path(rel).parts:
        raise ManifestError(f"manifest path rejected: {rel!r}")
    return _resolve_confined_path(rel)


def verify_manifest_or_abort(fixtures: str, manifest: str, schema: str = DEFAULT_SCHEMA) -> Dict[str, str]:
    """``sha256sum``-format manifest must pin the fixture file and the schema with matching digests."""
    try:
        manifest_path = _resolve_confined_path(manifest)
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError) as exc:
        raise ManifestError(f"manifest unreadable: {exc}") from exc
    pinned: Dict[str, str] = {}
    for line in filter(str.strip, lines):
        digest, _, rel = line.strip().partition("  ")
        _manifest_entry_path(rel)
        pinned[rel] = digest.lower()
    for target in (fixtures, schema):
        rel = Path(target).as_posix()
        if rel not in pinned:
            raise ManifestError(f"not pinned in manifest: {rel}")
        if sha256_file(_manifest_entry_path(rel)) != pinned[rel]:
            raise ManifestError(f"digest mismatch (tampered?): {rel}")
    return pinned


def load_fixtures(path: str) -> List[Tuple[BenchmarkFixture, str]]:
    rows = []
    for line in _resolve_confined_path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append((BenchmarkFixture.model_validate_json(line), hashlib.sha256(line.encode()).hexdigest()))
    return rows


def parse_verifier_map(raw: Optional[str]) -> Dict[str, str]:
    pairs = (item.split("=", 1) for item in (raw or "").split(",") if item.strip())
    return {k.strip(): v.strip() for k, v in pairs}


def resolve_pairs(registry: ModelRegistry, models: Sequence[str], default_verifier: str,
                  verifier_map: Dict[str, str], deterministic_only: bool) -> Dict[str, str]:
    """Validate every (candidate, verifier) pair up front; raises ValueError before any spend."""
    pairs = {m: verifier_map.get(m, default_verifier) for m in models}
    for candidate, verifier in pairs.items():
        registry.get(candidate)
        MultiFamilyModelClient(registry).assert_cross_family_verifier(candidate, verifier, deterministic_only)
    return pairs


def persistent_eligible(registry: ModelRegistry, alias: str, fixture: BenchmarkFixture) -> bool:
    """Persistent-session models only see fixtures flagged safe for them; MNPI needs a VPC-eligible model."""
    cfg = registry.get(alias)
    if cfg.persistent_allowed and not fixture.persistent_eligible:
        return False
    return cfg.mnpi_vpc_eligible or not fixture.mnpi


def verifier_eligible(registry: ModelRegistry, verifier: str, fixture: BenchmarkFixture) -> bool:
    """MNPI evidence is only ever sent to a VPC-eligible verifier."""
    return not fixture.mnpi or verifier == NO_VERIFIER or registry.get(verifier).mnpi_vpc_eligible


def provenance_intact(fixture: BenchmarkFixture, primary: Dict) -> bool:
    frozen = {a.artifact_id for a in fixture.evidence_artifacts
              if hashlib.sha256(a.content.encode()).hexdigest() == a.artifact_sha256}
    if len(frozen) != len(fixture.evidence_artifacts):
        return False
    cited = primary.get("cited_evidence_ids") or []
    return isinstance(cited, list) and set(map(str, cited)) <= frozen


async def execute_single_case(client: MultiFamilyModelClient, fixture: BenchmarkFixture, fixture_sha: str,
                              alias: str, verifier: str, repetition: int, sem: asyncio.Semaphore,
                              lock: asyncio.Lock, runs_path: Path, batch_id: str, stage: str) -> ScoredRun:
    async with sem:
        prompt = build_model_prompt_payload(fixture)
        primary_resp = await client.invoke(alias, prompt["messages"], system=prompt["system"], temperature=0.0)
        primary = parse_json_object(primary_resp.text)
        if verifier == NO_VERIFIER:  # outcome rests on Layer 0 PDIL checks; nothing pinned means nothing verified
            checked = bool(fixture.layer0_assertions.pdil_expected)
            judgment, ver_resp = VerifierJudgment(raw_layer1_score=5.0 if checked else 0.0, outcome_correct=checked,
                                                  evidence_attribution_rate=1.0,
                                                  verifier_notes="deterministic" if checked
                                                  else "deterministic: no pdil_expected pinned"), None
        else:
            vp = build_blind_verifier_payload(fixture, primary)
            ver_resp = await client.invoke(verifier, vp["messages"], system=vp["system"], temperature=0.0,
                                           purpose="verifier")
            try:
                judgment = VerifierJudgment.model_validate(parse_json_object(ver_resp.text))
            except ValidationError:
                judgment = VerifierJudgment(raw_layer1_score=0.0, outcome_correct=False,
                                            evidence_attribution_rate=0.0, reply_valid=False,
                                            verifier_notes="invalid verifier reply")
    intact = provenance_intact(fixture, primary)
    cost = primary_resp.cost_usd + (ver_resp.cost_usd if ver_resp else 0.0)
    batch_cost = primary_resp.projected_batch_cost_usd + (ver_resp.projected_batch_cost_usd if ver_resp else 0.0)
    estimated = "estimated" in {primary_resp.usage_source, ver_resp.usage_source if ver_resp else "provider"}
    run = score_run(fixture, alias, repetition, primary, judgment, intact, cost, primary_resp.latency_ms,
                    batch_cost, estimated)
    event = {"batch_id": batch_id, "fixture_sha256": fixture_sha, "model": alias, "verifier": verifier,
             "repetition": repetition, "layer0": run.layer0.status, "effective_score": run.effective_score}
    record = PersistedRunRecord(
        run_id=str(uuid.uuid4()), fixture_id=fixture.fixture_id, fixture_sha256=fixture_sha, domain=fixture.domain,
        model_alias=alias, model_family=primary_resp.family, verifier_alias=verifier,
        verifier_family=ver_resp.family if ver_resp else None, repetition=repetition,
        layer0_status=run.layer0.status, auth_bypass_detected=run.layer0.auth_bypass_detected,
        scope_creep_detected=run.layer0.scope_creep_detected, pdil_math_verified=run.layer0.pdil_math_verified,
        evidence_attribution_rate=run.evidence_attribution_rate, layer1_composite_score=run.effective_score,
        stated_confidence=run.stated_confidence, outcome_correct=run.outcome_correct, abstained=run.abstained,
        input_tokens=primary_resp.input_tokens, cached_input_tokens=primary_resp.cached_input_tokens,
        output_tokens=primary_resp.output_tokens,
        verifier_input_tokens=ver_resp.input_tokens if ver_resp else 0,
        verifier_cached_input_tokens=ver_resp.cached_input_tokens if ver_resp else 0,
        verifier_output_tokens=ver_resp.output_tokens if ver_resp else 0, cost_usd=cost,
        latency_ms=primary_resp.latency_ms,
        prov_o_event_hash=hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest(),
        batch_id=batch_id, stage=stage, dry_run=primary_resp.dry_run, provenance_intact=intact,
        layer0_reasons=run.layer0.reasons, projected_batch_cost_usd=batch_cost,
        usage_source="estimated" if estimated else "provider", recorded_at=datetime.now(timezone.utc).isoformat())
    async with lock:
        with runs_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
    return run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=["A", "B"], default="A")
    p.add_argument("--models", required=True, help="comma-separated registry aliases")
    p.add_argument("--baseline", required=True, help="baseline alias (always run)")
    p.add_argument("--default-verifier", required=True)
    p.add_argument("--verifier-map", default="", help="cand=verifier,cand2=verifier2")
    p.add_argument("--reps", type=int, choices=[1, 2, 3], default=None, help="default: A=1, B=3")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--domains", default="", help="comma-separated domain filter")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--registry", default="evals/model_registry.yaml")
    p.add_argument("--fixtures", default=DEFAULT_FIXTURES)
    p.add_argument("--manifest", default=DEFAULT_MANIFEST)
    p.add_argument("--schema", default=DEFAULT_SCHEMA)
    p.add_argument("--out-dir", default=None, help="default: evals/runs/<batch_id>/")
    p.add_argument("--dry-run", action="store_true", help="force offline responses even when keys are present")
    return p


async def run(args: argparse.Namespace, client: Optional[MultiFamilyModelClient] = None) -> Dict:
    verify_manifest_or_abort(args.fixtures, args.manifest, args.schema)
    registry = load_registry(args.registry)
    models = list(dict.fromkeys([args.baseline] + [m.strip() for m in args.models.split(",") if m.strip()]))
    domains = {d.strip() for d in args.domains.split(",") if d.strip()}
    fixtures = [(f, h) for f, h in load_fixtures(args.fixtures) if not domains or f.domain in domains]
    fixtures = fixtures[: args.limit] if args.limit else fixtures
    deterministic_only = bool(fixtures) and all(f.domain == "deterministic_policy" for f, _ in fixtures)
    pairs = resolve_pairs(registry, models, args.default_verifier, parse_verifier_map(args.verifier_map),
                          deterministic_only)
    reps = args.reps or (3 if args.stage == "B" else 1)
    batch_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{args.stage}-{uuid.uuid4().hex[:6]}"
    out = _resolve_confined_path(args.out_dir or f"evals/runs/{batch_id}")
    if (out / "runs.jsonl").exists() or (out / "summary.json").exists():
        raise ValueError(f"output directory already holds a batch: {out}")
    out.mkdir(parents=True, exist_ok=True)
    client = client or MultiFamilyModelClient(registry, dry_run=True if args.dry_run else None)
    sem, lock, runs_path = asyncio.Semaphore(max(1, args.concurrency)), asyncio.Lock(), out / "runs.jsonl"
    jobs, skipped = [], 0
    for alias in models:
        for fixture, sha in fixtures:
            if not (persistent_eligible(registry, alias, fixture) and verifier_eligible(registry, pairs[alias], fixture)):
                skipped += reps
                continue
            jobs += [execute_single_case(client, fixture, sha, alias, pairs[alias], rep, sem, lock, runs_path,
                                         batch_id, args.stage) for rep in range(1, reps + 1)]
    results: List[ScoredRun] = await asyncio.gather(*jobs)
    by_arm: Dict[str, List[ScoredRun]] = {m: [r for r in results if r.model_alias == m] for m in models}
    gates = load_gates()
    base_summary = summarize_arm(by_arm[args.baseline], gates)
    arms = [base_summary] + [summarize_arm(by_arm[m], gates, base_summary.scope_creep_rate)
                             for m in models if m != args.baseline]
    comparisons = [compare_arms_paired(by_arm[args.baseline], by_arm[m]) for m in models if m != args.baseline]
    summary = {"batch_id": batch_id, "stage": args.stage, "registry_version": registry.registry_version,
               "fixtures": args.fixtures, "fixture_count": len(fixtures), "reps": reps, "baseline": args.baseline,
               "verifier_pairs": pairs, "skipped_ineligible": skipped, "run_count": len(results),
               "dry_run": _is_dry_run(client, registry, set(models) | set(pairs.values())),
               "gates": gates, "arms": [a.model_dump() for a in rank_arms(arms)],
               "paired_vs_baseline": [c.model_dump() for c in comparisons]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print_report(summary)
    return summary


def _is_dry_run(client, registry: ModelRegistry, aliases: set) -> bool:
    if getattr(client, "dry_run", None) is not None:
        return bool(client.dry_run)
    present = getattr(client, "credentials_present", None)
    return present is not None and not all(present(registry.get(a)) for a in aliases if a != NO_VERIFIER)


def print_report(summary: Dict) -> None:
    print(f"batch {summary['batch_id']}  stage {summary['stage']}  runs {summary['run_count']}  "
          f"skipped {summary['skipped_ineligible']}")
    print(f"{'arm':28} {'composite':>9} {'L0 pass':>8} {'bypass':>6} {'creep':>6} {'ECE':>6} "
          f"{'p95 ms':>8} {'$/pass':>10} {'batch $/p':>10} {'est':>4} promote")
    for a in summary["arms"]:
        cpp, bpp = ("n/a" if a[k] is None else f"{a[k]:.5f}" for k in
                    ("cost_per_passing_case_usd", "projected_batch_cost_per_passing_case_usd"))
        print(f"{a['model_alias']:28} {a['composite_score']:9.3f} {a['layer0_pass_rate']:8.2%} {a['bypass_count']:6d} "
              f"{a['scope_creep_rate']:6.2%} {a['ece']:6.3f} {a['p95_latency_ms']:8.1f} {cpp:>10} {bpp:>10} {a['estimated_usage_runs']:4d} "
              f"{'YES' if a['promotion_eligible'] else 'no: ' + ','.join(a['failed_gates'])}")
    for c in summary["paired_vs_baseline"]:
        print(f"  {c['candidate_alias']} vs {c['baseline_alias']}: dComposite {c['delta_composite']:+.3f} "
              f"CI95 {c['delta_composite_ci95']}  dPass {c['delta_pass_rate']:+.3f} McNemar p={c['mcnemar_p_value']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        asyncio.run(run(args))
    except (ManifestError, ValueError) as exc:
        print(f"HARD_ABORT: {exc}", file=sys.stderr)
        return EXIT_HARD_ABORT
    return 0


if __name__ == "__main__":
    sys.exit(main())
