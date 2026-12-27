#!/usr/bin/env python3
"""Fail-closed CI auditor for prompt_library/top50_adam_prompts.yaml."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.runner.model_client import ModelRegistry  # noqa: E402
from prompt_library.loader import PromptLibrary  # noqa: E402

DETERMINISTIC_IDS = {"ADAM-30"}
DETERMINISTIC_KERNELS = {"adam-core-jsonlogic"}
MNPI_PROFILES = {"sovereign_mnpi_zero_egress"}


def audit(prompts_doc: dict[str, Any], registry_doc: dict[str, Any]) -> list[str]:
    try:
        library = PromptLibrary.model_validate(prompts_doc)  # keys, ids, profiles and placeholders
        registry = ModelRegistry.model_validate(registry_doc)  # unique aliases, strict fields
    except ValueError as exc:
        return [str(exc)]
    providers = {p.alias: p for p in registry.providers}
    if not library.prompts:
        return ["Prompt library missing non-empty 'prompts' list"]

    errors: list[str] = []
    for entry in library.prompts:
        pid, tier, profile = entry.id, entry.tier, entry.profile
        primary, verifier = entry.primary, entry.verifier
        if tier is None:
            errors.append(f"{pid}: missing tier")
            continue

        if tier == "deterministic_only" or pid in DETERMINISTIC_IDS:
            if tier != "deterministic_only" or primary not in DETERMINISTIC_KERNELS or verifier != "none":
                errors.append(f"{pid}: deterministic_only invariant violated")
            continue

        unknown = [m for m in (primary, verifier) if m not in providers]
        if unknown:
            errors.append(f"{pid}: not in registry: {', '.join(unknown)}")
            continue

        p_meta = providers[primary]
        v_meta = providers[verifier]

        p_fam, v_fam = p_meta.family, v_meta.family
        if p_fam == v_fam:
            errors.append(f"{pid}: same-family verifier collision ({primary}:{p_fam} vs {verifier}:{v_fam})")

        if tier == "frontier_s2_persistent" and not p_meta.persistent_allowed:
            errors.append(f"{pid}: primary_model '{primary}' lacks persistent_allowed=true")

        if tier == "sovereign_open" or profile in MNPI_PROFILES:
            if not p_meta.mnpi_vpc_eligible:
                errors.append(f"{pid}: MNPI primary '{primary}' lacks mnpi_vpc_eligible=true")
            if not v_meta.mnpi_vpc_eligible:
                errors.append(f"{pid}: MNPI verifier '{verifier}' lacks mnpi_vpc_eligible=true")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed ADAM prompt library auditor")
    parser.add_argument("--prompts", default="prompt_library/top50_adam_prompts.yaml")
    parser.add_argument("--registry", default="evals/model_registry.yaml")
    args = parser.parse_args(argv)

    p_doc = yaml.safe_load(Path(args.prompts).read_text(encoding="utf-8"))
    r_doc = yaml.safe_load(Path(args.registry).read_text(encoding="utf-8"))
    if not isinstance(p_doc, dict) or not isinstance(r_doc, dict):
        print("FAIL: invalid YAML root object", file=sys.stderr)
        return 1

    errs = audit(p_doc, r_doc)
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    print(f"PASS: {len(p_doc['prompts'])} prompts verified against {len(r_doc['providers'])} providers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
