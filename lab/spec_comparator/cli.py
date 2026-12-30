"""CLI entrypoint for Path B ``lab.spec_comparator``.

POSIX exit codes (aligned with AGENTS.md §0.4 and CONSTITUTION.md Part II):
- ``0``: Layer 0 ``PASS`` (``COMMIT_AUTO``)
- ``2``: Layer 0 ``HOLD`` (kill latch ``.adam_halt`` / ``ADAM_HALT_FILE``,
         ``DECLINED_CAPACITY``, or missing/insufficient ``SemanticAttestation``)
- ``4``: Layer 0 ``FAIL`` (``HARD_ABORT`` — hash mismatch, smuggled primitive/axiom,
         cyclic/malformed export, or cross-family violation)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from .comparator import ZERO_SHA256, build_prov_o_trace, run_comparator
from .schemas import (
    ChallengeSpec,
    ComparatorConfig,
    SemanticAttestation,
    VerificationVerdict,
)
from .semantic_gate import (
    EXIT_FAIL,
    EXIT_HOLD,
    EXIT_PASS,
    apply_semantic_gate,
    build_review_packet,
    verdict_exit_code,
    write_review_packet,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lab.spec_comparator.cli",
        description="Zero-trust, hash-pinned spec-vs-implementation comparator (Path B / lab).",
    )
    parser.add_argument("--challenge", type=Path, required=True, help="Path to challenge_spec.json")
    parser.add_argument("--config", type=Path, required=True, help="Path to comparator.json")
    parser.add_argument("--export", type=Path, required=True, help="Path to untrusted export.ndjson")
    parser.add_argument(
        "--export-sha256",
        required=True,
        help="Expected 64-char hex SHA-256 digest of the untrusted export NDJSON.",
    )
    parser.add_argument(
        "--attestation",
        type=Path,
        default=None,
        help="Optional path to a SemanticAttestation JSON file.",
    )
    parser.add_argument(
        "--producer-family",
        default=None,
        help="Optional producer model family name for cross-family attestation checks.",
    )
    parser.add_argument(
        "--review-packet-out",
        type=Path,
        default=None,
        help="Optional output path for a compact REVIEW_PACKET.json.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Working directory checked for .adam_halt (defaults to current directory).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparator + semantic gate, emit JSON verdict to stdout, return exit code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    verdict = run_comparator(
        challenge_path=args.challenge,
        config_path=args.config,
        export_path=args.export,
        expected_export_sha256=args.export_sha256,
        work_dir=args.work_dir,
    )

    attestation: SemanticAttestation | None = None
    if args.attestation is not None and not verdict.halted:
        try:
            attestation = SemanticAttestation.model_validate(
                json.loads(args.attestation.read_text(encoding="utf-8"))
            )
        except (OSError, ValueError, ValidationError) as exc:
            trace = build_prov_o_trace(
                challenge_sha256=verdict.challenge_sha256 or ZERO_SHA256,
                export_sha256=verdict.export_sha256 or ZERO_SHA256,
                layer0_status="FAIL",
                decision="HARD_ABORT",
                mechanical_status="FAIL",
                checker_names=[r.checker_name for r in verdict.checker_results],
            )
            verdict = verdict.model_copy(
                update={
                    "layer0_status": "FAIL",
                    "decision": "HARD_ABORT",
                    "semantic_attested": False,
                    "escalation_reasons": (f"invalid_semantic_attestation:{exc}",),
                    "prov_o_trace": trace,
                }
            )
            print(json.dumps(verdict.model_dump(mode="json"), indent=2, sort_keys=True))
            return EXIT_FAIL

    final_verdict = apply_semantic_gate(
        verdict,
        attestation,
        producer_family=args.producer_family,
    )

    if args.review_packet_out is not None and not final_verdict.halted:
        if args.challenge.is_file() and args.config.is_file():
            try:
                spec = ChallengeSpec.model_validate(
                    json.loads(args.challenge.read_text(encoding="utf-8"))
                )
                cfg = ComparatorConfig.model_validate(
                    json.loads(args.config.read_text(encoding="utf-8"))
                )
                packet = build_review_packet(spec, cfg, final_verdict)
                write_review_packet(packet, args.review_packet_out)
            except (OSError, ValueError, ValidationError):
                # Do not mask an existing FAIL verdict when inputs are malformed.
                pass

    print(json.dumps(final_verdict.model_dump(mode="json"), indent=2, sort_keys=True))
    return verdict_exit_code(final_verdict)


if __name__ == "__main__":
    sys.exit(main())
