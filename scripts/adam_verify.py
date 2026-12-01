#!/usr/bin/env python3
"""Capsule §6.2 entry point: ``python3 scripts/adam_verify.py [--kit DIR] [--json]`` == ``adam slice``.

Exit codes 0 PASS / 2 HOLD / 4 FAIL. ``--manifest`` runs ``adam verify`` (evaluator integrity only).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.adam.core.cli import main  # noqa: E402

if __name__ == "__main__":
    argv = sys.argv[1:]
    sys.exit(main(["verify", *[a for a in argv if a != "--manifest"]] if "--manifest" in argv else ["slice", *argv]))
