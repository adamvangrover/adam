"""Stage B promotion gate for Path A PRs: re-checks every gate from ``summary.json`` and emits a PROV-O attachment.

Usage: python -m evals.ci.promotion_gate evals/runs/<batch_id>/summary.json [--arm ALIAS]
Exit 0 = every candidate arm passes, 4 = any gate fails (or the batch is not a live Stage B run).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

from evals.runner.model_client import _resolve_confined_path
from evals.runner.scorer import gate_failures, load_gates

PROV_CONTEXT = {"prov": "http://www.w3.org/ns/prov#", "adam": "https://github.com/adamvangrover/adam/ns#"}


def evaluate_summary(summary: Dict, gates: Dict, arm: Optional[str] = None) -> Dict[str, List[str]]:
    arms = {a["model_alias"]: a for a in summary.get("arms", [])}
    baseline = arms.get(summary.get("baseline"))
    if baseline is None:
        return {"<batch>": ["baseline_missing"]}
    batch = [f for f, bad in (("stage_not_B", summary.get("stage") != "B"),
                              ("dry_run_batch", bool(summary.get("dry_run")))) if bad]
    targets = [arm] if arm else [a for a in arms if a != summary["baseline"]]
    results = {}
    for alias in targets:
        if alias not in arms:
            results[alias] = ["arm_missing"]
            continue
        a = arms[alias]
        results[alias] = batch + (["no_runs"] if not a.get("n_runs") else
                                  gate_failures(a, gates, baseline["scope_creep_rate"]))
    return results or {"<batch>": batch + ["no_candidate_arms"]}


def prov_attachment(summary_rel: str, summary_sha: str, gates: Dict, results: Dict[str, List[str]]) -> Dict:
    record = {"@context": PROV_CONTEXT, "@type": "prov:Activity", "prov:wasAssociatedWith": "adam:promotion_gate",
              "prov:used": [{"path": summary_rel, "sha256": summary_sha}],
              "prov:endedAtTime": datetime.now(timezone.utc).isoformat(),
              "adam:gates_version": gates.get("gates_version"),
              "adam:results": {k: {"passed": not v, "failed_gates": v} for k, v in results.items()},
              "adam:verdict": "PASS" if results and not any(results.values()) else "FAIL"}
    record["adam:recordSha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("summary")
    p.add_argument("--arm", default=None)
    p.add_argument("--gates", default="evals/ci/stage_b_gates.yaml")
    args = p.parse_args(argv)
    path = _resolve_confined_path(args.summary)
    raw = path.read_bytes()
    gates = load_gates(args.gates)
    results = evaluate_summary(json.loads(raw), gates, args.arm)
    record = prov_attachment(path.relative_to(_resolve_confined_path(".")).as_posix(),
                             hashlib.sha256(raw).hexdigest(), gates, results)
    (path.parent / "promotion_prov.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for alias, failed in results.items():
        print(f"{alias}: {'PASS' if not failed else 'FAIL ' + ', '.join(failed)}")
    print(f"PROV-O adam:recordSha256 {record['adam:recordSha256']} -> {path.parent / 'promotion_prov.json'}")
    return 0 if record["adam:verdict"] == "PASS" else 4


if __name__ == "__main__":
    sys.exit(main())
