"""5-stage fail-closed boot sequence for Path B env_boot_credit_kernel."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

from . import otel_keys
from .contracts import BootManifest, EgressMode
from .credit_kernel_rpc import CreditKernelRPC
from .prov_logger import ProvLogger
from .sandbox_fs import PathConfinementError, SandboxFS, check_quarantined_path

HALT_FILENAME: Final[str] = ".adam_halt"
HALT_ENV_VAR: Final[str] = "ADAM_HALT_FILE"
DEFAULT_RULES_PATH: Final[str] = "adam_os/contexts/governance/rules.jsonLogic"

REQUIRED_ARTIFACTS: Final[tuple[str, ...]] = (
    "uv.lock",
    "evals/fixtures/manifest.sha256",
    "evals/schemas/benchmark_fixture.schema.json",
    "evals/fixtures/adam_v1_smoke.jsonl",
    "evals/fixtures/claude_5_6_regression_pack.jsonl",
    DEFAULT_RULES_PATH,
)


class BootAbortError(RuntimeError):
    """Raised when any stage of the fail-closed boot sequence fails."""


@dataclass(frozen=True)
class BootContext:
    """Verified runtime handle returned after Stage 5 succeeds."""

    manifest: BootManifest
    sandbox_fs: SandboxFS
    rpc: CreditKernelRPC
    prov_logger: ProvLogger


def compute_expected_digests(
    repo_root: Path,
    artifacts: tuple[str, ...] = REQUIRED_ARTIFACTS,
) -> dict[str, str]:
    """Compute SHA-256 digests for required artifacts under repo_root."""
    resolved_root = repo_root.resolve()
    digests: dict[str, str] = {}
    for rel_path in artifacts:
        target = (resolved_root / rel_path).resolve()
        if not target.is_relative_to(resolved_root) or not target.is_file():
            raise BootAbortError(f"Cannot hash missing or escaped artifact: {rel_path}")
        digests[rel_path] = hashlib.sha256(target.read_bytes()).hexdigest()
    return digests


def _parse_manifest_sha256(text: str) -> dict[str, str]:
    digests: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise BootAbortError(f"Malformed manifest.sha256 line: {raw_line!r}")
        digest, rel_path = parts[0].lower(), parts[1].lstrip("./")
        digests[rel_path] = digest
    return digests


def _compute_boot_sha256(
    *,
    git_commit_sha: str,
    jsonlogic_version: str,
    egress_mode: str,
    verified_digests: dict[str, str],
) -> str:
    payload = {
        "git_commit_sha": git_commit_sha,
        "jsonlogic_version": jsonlogic_version,
        "egress_mode": egress_mode,
        "verified_digests": verified_digests,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def boot_credit_kernel(
    *,
    run_id: str,
    repo_root: Path,
    git_commit_sha: str,
    jsonlogic_version: str,
    expected_digests: dict[str, str],
    egress_mode: EgressMode = "offline_replay",
    target_paths: tuple[str, ...] = (),
    log_base_dir: Path | None = None,
    required_artifacts: tuple[str, ...] = REQUIRED_ARTIFACTS,
    rules_rel_path: str = DEFAULT_RULES_PATH,
) -> BootContext:
    """Execute the 5-stage fail-closed boot sequence and return BootContext."""
    prov = ProvLogger(run_id=run_id, base_dir=log_base_dir)
    resolved_root = repo_root.resolve()

    def _abort(stage: str, reason: str) -> None:
        prov.emit_failure(stage=stage, reason=reason)
        raise BootAbortError(f"[{stage}] {reason}")

    # Stage 1: Halt latch & Sentinel quarantined path check
    artifacts_to_verify: tuple[str, ...] = (
        required_artifacts if rules_rel_path in required_artifacts else (*required_artifacts, rules_rel_path)
    )
    halt_file = resolved_root / HALT_FILENAME
    env_halt = os.environ.get(HALT_ENV_VAR)
    if halt_file.exists() or (env_halt and Path(env_halt).exists()):
        _abort("stage_1_halt_and_quarantine", f"Halt latch present: {HALT_FILENAME}")
    for candidate in (*artifacts_to_verify, *target_paths):
        try:
            check_quarantined_path(candidate)
        except PathConfinementError as exc:
            _abort("stage_1_halt_and_quarantine", str(exc))

    # Stage 2: SHA-256 verification of required artifacts & manifest.sha256 entries
    verified_digests: dict[str, str] = {}
    for rel_path in artifacts_to_verify:
        artifact_path = (resolved_root / rel_path).resolve()
        if not artifact_path.is_relative_to(resolved_root):
            _abort("stage_2_sha256_verify", f"Artifact escapes repo_root: {rel_path}")
        if not artifact_path.is_file():
            _abort("stage_2_sha256_verify", f"Missing required artifact: {rel_path}")
        actual = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        expected = expected_digests.get(rel_path)
        if expected is None:
            _abort("stage_2_sha256_verify", f"No expected SHA-256 provided for: {rel_path}")
        if actual != expected.lower():
            _abort(
                "stage_2_sha256_verify",
                f"SHA-256 drift for {rel_path}: expected {expected.lower()}, got {actual}",
            )
        verified_digests[rel_path] = actual

    manifest_entries = _parse_manifest_sha256(
        (resolved_root / "evals/fixtures/manifest.sha256").read_text(encoding="utf-8")
    )
    for rel_path, expected_hash in manifest_entries.items():
        pinned_path = (resolved_root / rel_path).resolve()
        if not pinned_path.is_relative_to(resolved_root) or not pinned_path.is_file():
            _abort("stage_2_sha256_verify", f"manifest.sha256 target missing or escaped: {rel_path}")
        actual_hash = verified_digests.get(rel_path) or hashlib.sha256(pinned_path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            _abort(
                "stage_2_sha256_verify",
                f"manifest.sha256 mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}",
            )
        verified_digests.setdefault(rel_path, actual_hash)

    # Stage 3: Mount read-only SandboxFS
    try:
        sandbox_fs = SandboxFS(allowed_root=resolved_root)
    except PathConfinementError as exc:
        _abort("stage_3_mount_sandbox_fs", str(exc))

    # Stage 4: Initialize deterministic CreditKernelRPC (live writes disabled)
    try:
        rules_raw = sandbox_fs.read_text(rules_rel_path)
        rules_payload = json.loads(rules_raw) if rules_raw.strip().startswith("{") else {}
    except Exception as exc:
        _abort("stage_4_init_rpc", f"Failed to load {rules_rel_path}: {exc}")

    boot_sha256 = _compute_boot_sha256(
        git_commit_sha=git_commit_sha,
        jsonlogic_version=jsonlogic_version,
        egress_mode=egress_mode,
        verified_digests=verified_digests,
    )
    rpc = CreditKernelRPC(
        boot_sha256=boot_sha256,
        jsonlogic_version=jsonlogic_version,
        prov_logger=prov,
        rules_payload=rules_payload,
    )

    # Stage 5: Emit immutable BootManifest & root prov:Activity
    manifest = BootManifest(
        run_id=run_id,
        booted_at_utc=datetime.now(timezone.utc).isoformat(),
        git_commit_sha=git_commit_sha,
        uv_lock_sha256=verified_digests["uv.lock"],
        fixture_manifest_sha256=verified_digests["evals/fixtures/manifest.sha256"],
        jsonlogic_version=jsonlogic_version,
        halt_latch_clear=True,
        allowed_root=str(resolved_root),
        egress_mode=egress_mode,
        boot_sha256=boot_sha256,
    )
    prov.emit_activity(
        "boot_credit_kernel",
        boot_sha256=boot_sha256,
        otel_attributes={
            otel_keys.ADAM_GIT_COMMIT_SHA: git_commit_sha,
            otel_keys.ADAM_JSONLOGIC_VERSION: jsonlogic_version,
            otel_keys.ADAM_EGRESS_MODE: egress_mode,
            otel_keys.ADAM_HALT_LATCH_CLEAR: True,
            otel_keys.ADAM_ALLOWED_ROOT: str(resolved_root),
            otel_keys.ADAM_BOOT_STAGE: "stage_5_boot_complete",
            otel_keys.ADAM_BOOT_STATUS: "PASS",
        },
        used=list(artifacts_to_verify),
        generated=[f"boot_manifest:{boot_sha256}"],
        metadata=manifest.model_dump(),
    )
    return BootContext(manifest=manifest, sandbox_fs=sandbox_fs, rpc=rpc, prov_logger=prov)
