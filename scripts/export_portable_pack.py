#!/usr/bin/env python3
"""Export the prompt library and model registry as portable agent envelopes, a chat bundle and a SHA-256 manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.runner.model_client import ModelRegistry  # noqa: E402
from prompt_library.loader import PromptEntry, PromptLibrary  # noqa: E402
from scripts.audit_prompt_library import audit  # noqa: E402

PROMPTS = "prompt_library/top50_adam_prompts.yaml"
REGISTRY = "evals/model_registry.yaml"
ACTIVE_ROSTER = ["gemini", "antigravity", "devin", "copilot", "claude_chat", "muse", "grokbot", "hermes", "human_review"]
DEPRECATED = ["jules"]


def agent_envelope(entry: PromptEntry, registry: ModelRegistry, contract: dict[str, Any] | None) -> dict[str, Any]:
    deterministic = entry.tier == "deterministic_only"
    primary = None if deterministic else registry.get(entry.primary)
    verifier = None if deterministic else registry.get(entry.verifier)
    return {
        "ENV": "adam-v30next-T0",
        "PROMPT_ID": entry.id,
        "TOOLS_MCP": entry.pdil_tools,
        "MODEL_ROUTE": {"alias": entry.primary, "family": primary.family if primary else "deterministic",
                        "status": primary.status if primary else "active"},
        "VERIFIER_ROUTE": {"alias": entry.verifier, "family": verifier.family if verifier else "none",
                           "status": verifier.status if verifier else "none"},
        "OUTPUT_CONTRACT": contract,
        "STOP_GATES": {
            "layer0_header_profile": entry.profile,
            "deterministic_only": deterministic,
            "mnpi_vpc_eligible": entry.tier == "sovereign_open" or entry.profile == "sovereign_mnpi_zero_egress",
            "persistent_allowed": entry.tier == "frontier_s2_persistent",
            "hitl_required": entry.hitl_required,
        },
    }


def chat_eligible(entry: PromptEntry) -> bool:
    """MNPI prompts must stay in the VPC, and deterministic prompts must run in the policy kernel."""
    gates = (entry.tier in ("sovereign_open", "deterministic_only"), entry.profile == "sovereign_mnpi_zero_egress")
    return not any(gates)


def chat_block(entry: PromptEntry, library: PromptLibrary) -> str:
    contract = json.dumps(library.output_contract, sort_keys=True)
    return (f"### {entry.id}: {entry.title}\n{library.layer0_header_profiles[entry.profile].strip()}\n\n"
            f"SYSTEM:\n{entry.system_prompt}\n\nUSER:\n{entry.user_template}\n\n"
            f"OUTPUT CONTRACT:\n{contract}\n")


def build_pack(prompts: bytes, registry: bytes) -> dict[str, str]:
    """Return ``{file name: content}``; raises ``ValueError`` when the audit fails."""
    prompts_doc, registry_doc = yaml.safe_load(prompts), yaml.safe_load(registry)
    errors = audit(prompts_doc, registry_doc)
    if errors:
        raise ValueError("\n".join(errors))
    library, models = PromptLibrary.model_validate(prompts_doc), ModelRegistry.model_validate(registry_doc)
    manifest = {
        "baseline_epoch": library.library_version,
        "prompt_count": len(library.prompts),
        "provider_count": len(models.providers),
        "active_roster": ACTIVE_ROSTER,
        "deprecated": DEPRECATED,
        "sha256": {PROMPTS: hashlib.sha256(prompts).hexdigest(), REGISTRY: hashlib.sha256(registry).hexdigest()},
    }
    envelopes = [agent_envelope(e, models, library.output_contract) for e in library.prompts]
    return {
        "agent_envelopes.json": json.dumps(envelopes, indent=2, sort_keys=True) + "\n",
        "chat_prompt_bundle.md": "\n---\n\n".join(chat_block(e, library) for e in library.prompts
                                                if chat_eligible(e)),
        "manifest.sha256.json": json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="dist/portable_pack", help="output directory inside the repository")
    args = parser.parse_args(argv)
    out = (REPO_ROOT / args.out_dir).resolve()
    if not out.is_relative_to(REPO_ROOT):
        print(f"FAIL: output path escapes the repository: {args.out_dir}", file=sys.stderr)
        return 1
    try:
        files = build_pack((REPO_ROOT / PROMPTS).read_bytes(), (REPO_ROOT / REGISTRY).read_bytes())
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (out / name).write_text(content, encoding="utf-8")
    print(f"EXPORTED: {', '.join(files)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
