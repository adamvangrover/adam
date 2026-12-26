"""Lab CLI entrypoint for Path B fail-closed boot + Stage A/B benchmark bridge."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Optional, Sequence

from lab.env_boot_credit_kernel import BootAbortError, boot_credit_kernel, compute_expected_digests

from .benchmark_bridge import BenchmarkBridge, DEFAULT_REGRESSION_PACK, DEFAULT_SMOKE_FIXTURES

EXIT_PASS = 0
EXIT_HOLD = 2
EXIT_FAIL = 4


def _git_head_sha(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return out or "0000000"
    except (OSError, subprocess.CalledProcessError):
        return "0000000"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ADAM Path B Routing & Credit Kernel Lab CLI")
    parser.add_argument("--stage", choices=("A", "B"), default="A")
    parser.add_argument("--models", default="gpt-6.2-astra,claude-sonnet-5-5")
    parser.add_argument("--fixtures", default=DEFAULT_SMOKE_FIXTURES)
    parser.add_argument("--regression-pack", default=DEFAULT_REGRESSION_PACK)
    parser.add_argument("--run-id", default=f"lab-{uuid.uuid4().hex[:10]}")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--log-base-dir", default=None)
    parser.add_argument("--dry-run", action="store_true", default=True)
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    log_base = Path(args.log_base_dir).resolve() if args.log_base_dir else None

    try:
        digests = compute_expected_digests(repo_root)
        boot_ctx = boot_credit_kernel(
            run_id=args.run_id,
            repo_root=repo_root,
            git_commit_sha=_git_head_sha(repo_root),
            jsonlogic_version="v30.1.2",
            expected_digests=digests,
            egress_mode="offline_replay",
            log_base_dir=log_base,
        )
        bridge = BenchmarkBridge(boot_ctx)
        result = bridge.run_stage(
            stage=args.stage,
            models=models,
            fixtures_path=args.fixtures,
            regression_pack_path=args.regression_pack,
            dry_run=args.dry_run,
        )
    except BootAbortError as exc:
        print(json.dumps({"status": "HARD_ABORT", "error": str(exc)}), file=sys.stderr)
        return EXIT_FAIL
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}), file=sys.stderr)
        return EXIT_FAIL

    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "stage": result.stage,
                "boot_sha256": result.boot_sha256,
                "layer0_verdict": result.review_packet.layer0_verdict,
                "review_packet_path": str(result.review_packet_path),
            },
            sort_keys=True,
        )
    )
    if result.review_packet.layer0_verdict == "FAIL":
        return EXIT_FAIL
    return EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
