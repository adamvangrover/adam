"""Zero-trust, hash-pinned spec-vs-implementation comparator.

Security boundary:
- Never executes, imports, evals, or unpickles producer code or caches.
- Checks the ADAM kill latch (``HaltLatchPort`` / ``ADAM_HALT_FILE`` / ``.adam_halt``)
  first and exits fail-closed (``HOLD`` / exit ``2``) when halted.
- Verifies SHA-256 digests and ``max_export_bytes`` *before* parsing untrusted NDJSON.
- Runs structured AST operator/axiom allowlisting and DAG acyclicity verification,
  plus any pluggable ``ExternalKernelAdapter`` checkers (e.g., Rust PDIL, Z3, Lean 4).
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from pydantic import ValidationError

from src.adam.core.ports import AuditSinkPort, HaltLatchPort
from src.adam.core.verify import PROV_CONTEXT, sha256_file

from .schemas import (
    ChallengeSpec,
    CheckerResult,
    ComparatorConfig,
    ExportRecord,
    MaterialityTier,
    MechanicalStatus,
    VerificationVerdict,
)

ZERO_SHA256 = "0" * 64
BUILTIN_CHECKER_NAME = "ast_axiom_and_dag"
INPUT_REF_PREFIX = "input:"


class SpecFileHaltLatch:
    """Default ``HaltLatchPort`` checking ``$ADAM_HALT_FILE`` and ``<work_dir>/.adam_halt``."""

    def __init__(self, work_dir: Path | None = None) -> None:
        self._work_dir = (work_dir or Path.cwd()).resolve()

    def _active_path(self) -> Path | None:
        env_path = os.environ.get("ADAM_HALT_FILE")
        if env_path:
            candidate = Path(env_path)
            if candidate.exists():
                return candidate
        local_candidate = self._work_dir / ".adam_halt"
        if local_candidate.exists():
            return local_candidate
        return None

    def is_halted(self) -> bool:
        return self._active_path() is not None

    def reason(self) -> str | None:
        active = self._active_path()
        if active is None:
            return None
        try:
            text = active.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            text = ""
        return text or f"kill latch present: {active}"


@runtime_checkable
class ExternalKernelAdapter(Protocol):
    """Pluggable second-kernel verifier (e.g., ``rust/adam_core``, Z3, Lean 4 comparator)."""

    @property
    def name(self) -> str: ...

    def verify(
        self,
        challenge_path: Path,
        config_path: Path,
        export_path: Path,
        *,
        timeout_seconds: float = 30.0,
    ) -> CheckerResult: ...


class SubprocessKernelAdapter:
    """Fail-closed subprocess adapter for isolated external checkers (no shell, bounded timeout).

    The external binary receives ``[challenge_path, config_path, export_path]`` and must emit
    a JSON object matching ``CheckerResult`` on stdout with exit code 0. Any timeout, OS error,
    non-zero exit code, or malformed output fails closed.
    """

    def __init__(
        self,
        name: str,
        command: Sequence[str],
        *,
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        if not name.strip():
            raise ValueError("Adapter name must be non-empty")
        if not command:
            raise ValueError("Subprocess command must be non-empty")
        self._name = name
        self._command = tuple(command)
        self._extra_env = dict(extra_env or {})

    @property
    def name(self) -> str:
        return self._name

    def verify(
        self,
        challenge_path: Path,
        config_path: Path,
        export_path: Path,
        *,
        timeout_seconds: float = 30.0,
    ) -> CheckerResult:
        sanitized_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "NO_NETWORK": "1",
            **self._extra_env,
        }
        argv = [*self._command, str(challenge_path), str(config_path), str(export_path)]
        try:
            proc = subprocess.run(
                argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                env=sanitized_env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return CheckerResult(
                checker_name=self._name,
                status="DECLINED_CAPACITY",
                checked_records=0,
                errors=(f"external kernel {self._name!r} timed out after {timeout_seconds}s",),
            )
        except OSError as exc:
            return CheckerResult(
                checker_name=self._name,
                status="FAIL",
                checked_records=0,
                errors=(f"external kernel {self._name!r} invocation failed: {exc}",),
            )

        if proc.returncode != 0:
            stderr_summary = (proc.stderr or proc.stdout or "").strip()[:300]
            return CheckerResult(
                checker_name=self._name,
                status="FAIL",
                checked_records=0,
                errors=(
                    f"external kernel {self._name!r} exited with code {proc.returncode}: {stderr_summary}",
                ),
            )

        try:
            parsed = json.loads(proc.stdout)
            result = CheckerResult.model_validate(parsed)
        except (ValueError, ValidationError) as exc:
            return CheckerResult(
                checker_name=self._name,
                status="FAIL",
                checked_records=0,
                errors=(f"external kernel {self._name!r} emitted invalid CheckerResult JSON: {exc}",),
            )
        if result.checker_name != self._name:
            return CheckerResult(
                checker_name=self._name,
                status="FAIL",
                checked_records=result.checked_records,
                errors=(
                    f"external kernel reported mismatched checker_name: {result.checker_name!r}",
                ),
            )
        return result


def build_prov_o_trace(
    *,
    challenge_sha256: str,
    export_sha256: str,
    layer0_status: str,
    decision: str,
    mechanical_status: str,
    checker_names: Sequence[str],
    halted: bool = False,
    halt_reason: str | None = None,
) -> dict[str, Any]:
    """Build a W3C PROV-O JSON-LD trace aligned with ``src/adam/core/verify.py``."""
    trace: dict[str, Any] = {
        "@context": PROV_CONTEXT,
        "@type": "prov:Activity",
        "prov:entity": {
            "challenge_sha256": challenge_sha256,
            "export_sha256": export_sha256,
        },
        "prov:used": [
            f"urn:sha256:{challenge_sha256}",
            f"urn:sha256:{export_sha256}",
        ],
        "prov:wasAssociatedWith": "adam:lab_spec_comparator",
        "prov:wasGeneratedBy": "adam:spec_comparator_verification",
        "prov:endedAtTime": datetime.now(timezone.utc).isoformat(),
        "adam:path_boundary": "PATH_B_LAB",
        "adam:challenge_sha256": challenge_sha256,
        "adam:export_sha256": export_sha256,
        "adam:layer0_status": layer0_status,
        "adam:decision": decision,
        "adam:mechanical_status": mechanical_status,
        "adam:checkers": list(checker_names),
    }
    if halted:
        trace["prov:wasInvalidatedBy"] = "adam:kill_latch"
        trace["adam:halt_reason"] = halt_reason or "kill latch active"
    return trace


def _emit_audit(audit_sink: AuditSinkPort | None, trace: Mapping[str, Any]) -> None:
    if audit_sink is not None:
        audit_sink.append(trace)


def _check_expr_ast(
    node: Any,
    *,
    allowed_operators: frozenset[str],
    forbidden_placeholders: frozenset[str],
    path: str,
    errors: list[str],
) -> None:
    """Recursively enforce AST operator allowlisting on structured expression dicts."""
    if isinstance(node, dict):
        if not node:
            return
        for key, value in node.items():
            op_key = str(key)
            if op_key.lower() in forbidden_placeholders:
                errors.append(f"{path}: forbidden placeholder operator {op_key!r}")
            elif op_key not in allowed_operators:
                errors.append(f"{path}: unapproved AST operator {op_key!r}")
            if op_key == "var" and isinstance(value, str) and value.lower() in forbidden_placeholders:
                errors.append(f"{path}: forbidden placeholder variable {value!r}")
            _check_expr_ast(
                value,
                allowed_operators=allowed_operators,
                forbidden_placeholders=forbidden_placeholders,
                path=f"{path}.{op_key}",
                errors=errors,
            )
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _check_expr_ast(
                item,
                allowed_operators=allowed_operators,
                forbidden_placeholders=forbidden_placeholders,
                path=f"{path}[{idx}]",
                errors=errors,
            )


def _verify_step_dag(record: ExportRecord, errors: list[str]) -> None:
    """Verify unique step IDs, valid step/input references, and zero cycles."""
    step_ids: list[str] = []
    seen: set[str] = set()
    for step in record.derivation_steps:
        if step.step_id in seen:
            errors.append(f"{record.record_id}: duplicate step_id {step.step_id!r}")
        seen.add(step.step_id)
        step_ids.append(step.step_id)

    adjacency: dict[str, list[str]] = {sid: [] for sid in seen}
    for step in record.derivation_steps:
        for ref in step.inputs:
            if ref.startswith(INPUT_REF_PREFIX):
                if len(ref) <= len(INPUT_REF_PREFIX):
                    errors.append(f"{record.record_id}.{step.step_id}: empty external input ref")
                continue
            if ref == step.step_id:
                errors.append(f"{record.record_id}.{step.step_id}: self-referential step cycle")
                continue
            if ref not in seen:
                errors.append(
                    f"{record.record_id}.{step.step_id}: unknown step reference {ref!r} "
                    f"(external inputs must start with {INPUT_REF_PREFIX!r})"
                )
                continue
            adjacency[step.step_id].append(ref)

    # 3-color DFS cycle detection: 0 = unvisited, 1 = visiting, 2 = done.
    state: dict[str, int] = {sid: 0 for sid in seen}

    def _dfs(node: str) -> bool:
        state[node] = 1
        for dep in adjacency[node]:
            dep_state = state[dep]
            if dep_state == 1:
                return True
            if dep_state == 0 and _dfs(dep):
                return True
        state[node] = 2
        return False

    for sid in step_ids:
        if state[sid] == 0 and _dfs(sid):
            errors.append(f"{record.record_id}: cyclic step reference detected at {sid!r}")
            break


def _run_builtin_checker(
    spec: ChallengeSpec,
    config: ComparatorConfig,
    export_path: Path,
) -> CheckerResult:
    """Built-in deterministic AST allowlist, target coverage, blindness, and DAG checker."""
    errors: list[str] = []
    targets_by_id = {target.target_id: target for target in spec.targets}
    seen_targets: set[str] = set()
    checked_records = 0

    try:
        raw_text = export_path.read_bytes().decode("utf-8", errors="strict")
    except (OSError, UnicodeDecodeError) as exc:
        return CheckerResult(
            checker_name=BUILTIN_CHECKER_NAME,
            status="FAIL",
            checked_records=0,
            errors=(f"export unreadable or invalid UTF-8: {exc}",),
        )

    lines = raw_text.splitlines()
    if not lines:
        return CheckerResult(
            checker_name=BUILTIN_CHECKER_NAME,
            status="FAIL",
            checked_records=0,
            errors=("export NDJSON is empty",),
        )

    forbidden_lower = frozenset(p.lower() for p in config.forbidden_placeholders)

    for line_no, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            errors.append(f"line {line_no}: blank line not allowed in canonical NDJSON")
            continue
        try:
            raw_obj = json.loads(raw_line)
        except ValueError as exc:
            errors.append(f"line {line_no}: malformed JSON: {exc}")
            continue
        if not isinstance(raw_obj, dict):
            errors.append(f"line {line_no}: expected JSON object")
            continue

        try:
            record = ExportRecord.model_validate(raw_obj)
        except ValidationError as exc:
            errors.append(f"line {line_no}: schema validation failed: {exc.errors()[0]['msg']}")
            continue

        checked_records += 1

        if record.producer_family is not None:
            errors.append(
                f"{record.record_id}: unblinded producer_family present in untrusted export"
            )

        if record.target_id in seen_targets:
            errors.append(f"{record.record_id}: duplicate target_id {record.target_id!r}")
        seen_targets.add(record.target_id)

        target = targets_by_id.get(record.target_id)
        if target is None:
            errors.append(f"{record.record_id}: unknown target_id {record.target_id!r}")
        else:
            if record.signature_hash != target.signature_hash:
                errors.append(
                    f"{record.record_id}: signature_hash mismatch for {record.target_id!r}"
                )
            if record.output_type != target.expected_output_type:
                errors.append(
                    f"{record.record_id}: output_type {record.output_type!r} != "
                    f"expected {target.expected_output_type!r}"
                )

        if len(record.derivation_steps) > config.max_steps_per_record:
            return CheckerResult(
                checker_name=BUILTIN_CHECKER_NAME,
                status="DECLINED_CAPACITY",
                checked_records=checked_records,
                errors=(
                    f"{record.record_id}: derivation_steps ({len(record.derivation_steps)}) "
                    f"exceeds max_steps_per_record ({config.max_steps_per_record})",
                ),
            )

        declared_axioms = set(record.used_axioms)
        for axiom in record.used_axioms:
            if axiom.lower() in forbidden_lower:
                errors.append(f"{record.record_id}: forbidden placeholder axiom {axiom!r}")
            elif axiom not in config.allowed_axioms:
                errors.append(f"{record.record_id}: unapproved axiom {axiom!r}")

        for step in record.derivation_steps:
            step_path = f"{record.record_id}.{step.step_id}"
            if step.op.lower() in forbidden_lower:
                errors.append(f"{step_path}: forbidden placeholder op {step.op!r}")
            elif step.op not in config.allowed_operators:
                errors.append(f"{step_path}: unapproved step op {step.op!r}")

            if step.op == "apply_axiom" and not step.axiom:
                errors.append(f"{step_path}: apply_axiom step missing axiom name")

            if step.axiom is not None:
                if step.axiom.lower() in forbidden_lower:
                    errors.append(f"{step_path}: forbidden placeholder step axiom {step.axiom!r}")
                elif step.axiom not in config.allowed_axioms:
                    errors.append(f"{step_path}: unapproved step axiom {step.axiom!r}")
                if step.axiom not in declared_axioms:
                    errors.append(
                        f"{step_path}: step axiom {step.axiom!r} not declared in used_axioms"
                    )

            _check_expr_ast(
                step.expr,
                allowed_operators=config.allowed_operators,
                forbidden_placeholders=forbidden_lower,
                path=f"{step_path}.expr",
                errors=errors,
            )

        _verify_step_dag(record, errors)

    missing_targets = sorted(set(targets_by_id) - seen_targets)
    for target_id in missing_targets:
        errors.append(f"missing required ChallengeTarget {target_id!r}")

    status: MechanicalStatus = "PASS" if not errors else "FAIL"
    return CheckerResult(
        checker_name=BUILTIN_CHECKER_NAME,
        status=status,
        checked_records=checked_records,
        errors=tuple(errors),
    )


def _fail_verdict(
    *,
    challenge_sha256: str,
    export_sha256: str,
    materiality_tier: MaterialityTier,
    reason: str,
    checker_results: tuple[CheckerResult, ...] = (),
    audit_sink: AuditSinkPort | None = None,
) -> VerificationVerdict:
    checker_names = [res.checker_name for res in checker_results]
    trace = build_prov_o_trace(
        challenge_sha256=challenge_sha256,
        export_sha256=export_sha256,
        layer0_status="FAIL",
        decision="HARD_ABORT",
        mechanical_status="FAIL",
        checker_names=checker_names,
    )
    _emit_audit(audit_sink, trace)
    return VerificationVerdict(
        layer0_status="FAIL",
        decision="HARD_ABORT",
        mechanical_status="FAIL",
        mechanical_passed=False,
        semantic_attested=False,
        materiality_tier=materiality_tier,
        challenge_sha256=challenge_sha256,
        export_sha256=export_sha256,
        checker_results=checker_results,
        escalation_reasons=(reason,),
        prov_o_trace=trace,
    )


def run_comparator(
    challenge_path: Path,
    config_path: Path,
    export_path: Path,
    expected_export_sha256: str,
    *,
    external_adapters: Sequence[ExternalKernelAdapter] = (),
    halt_latch: HaltLatchPort | None = None,
    work_dir: Path | None = None,
    audit_sink: AuditSinkPort | None = None,
    adapter_timeout_seconds: float = 30.0,
) -> VerificationVerdict:
    """Verify an untrusted NDJSON export against a hash-pinned ChallengeSpec and ComparatorConfig.

    Returns a mechanical verdict that defaults to ``HOLD / ESCALATE_HITL`` on mechanical ``PASS``
    until ``apply_semantic_gate`` verifies a matching ``SemanticAttestation``.
    """
    latch = halt_latch or SpecFileHaltLatch(work_dir=work_dir)
    if latch.is_halted():
        halt_reason = latch.reason() or "kill latch active"
        trace = build_prov_o_trace(
            challenge_sha256=ZERO_SHA256,
            export_sha256=ZERO_SHA256,
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            mechanical_status="HALTED",
            checker_names=(),
            halted=True,
            halt_reason=halt_reason,
        )
        _emit_audit(audit_sink, trace)
        return VerificationVerdict(
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            mechanical_status="HALTED",
            mechanical_passed=False,
            semantic_attested=False,
            halted=True,
            halt_reason=halt_reason,
            materiality_tier=2,
            challenge_sha256=ZERO_SHA256,
            export_sha256=ZERO_SHA256,
            checker_results=(),
            escalation_reasons=(f"kill_latch_active:{halt_reason}",),
            prov_o_trace=trace,
        )

    for label, path in (
        ("challenge_path", challenge_path),
        ("config_path", config_path),
        ("export_path", export_path),
    ):
        if not path.is_file():
            return _fail_verdict(
                challenge_sha256=ZERO_SHA256,
                export_sha256=ZERO_SHA256,
                materiality_tier=2,
                reason=f"missing_file:{label}:{path}",
                audit_sink=audit_sink,
            )

    actual_challenge_sha256 = sha256_file(challenge_path)
    actual_export_sha256 = sha256_file(export_path)

    # Parse ComparatorConfig first (trusted policy file) before touching untrusted export.
    try:
        config = ComparatorConfig.model_validate(
            json.loads(config_path.read_text(encoding="utf-8"))
        )
    except (OSError, ValueError, ValidationError) as exc:
        return _fail_verdict(
            challenge_sha256=actual_challenge_sha256,
            export_sha256=actual_export_sha256,
            materiality_tier=2,
            reason=f"invalid_comparator_config:{exc}",
            audit_sink=audit_sink,
        )

    # Step 1: Hash Pinning (before parsing ChallengeSpec or untrusted export).
    if actual_challenge_sha256 != config.challenge_sha256:
        return _fail_verdict(
            challenge_sha256=actual_challenge_sha256,
            export_sha256=actual_export_sha256,
            materiality_tier=2,
            reason=(
                f"challenge_sha256_mismatch:expected={config.challenge_sha256}:"
                f"actual={actual_challenge_sha256}"
            ),
            audit_sink=audit_sink,
        )

    if actual_export_sha256 != expected_export_sha256.strip().lower():
        return _fail_verdict(
            challenge_sha256=actual_challenge_sha256,
            export_sha256=actual_export_sha256,
            materiality_tier=2,
            reason=(
                f"export_sha256_mismatch:expected={expected_export_sha256}:"
                f"actual={actual_export_sha256}"
            ),
            audit_sink=audit_sink,
        )

    # Parse pinned ChallengeSpec and verify its internal spec_sha256.
    try:
        spec = ChallengeSpec.model_validate(
            json.loads(challenge_path.read_text(encoding="utf-8"))
        )
    except (OSError, ValueError, ValidationError) as exc:
        return _fail_verdict(
            challenge_sha256=actual_challenge_sha256,
            export_sha256=actual_export_sha256,
            materiality_tier=2,
            reason=f"invalid_challenge_spec:{exc}",
            audit_sink=audit_sink,
        )

    # Step 2: Capacity Guard (before parsing untrusted NDJSON).
    export_size = export_path.stat().st_size
    if export_size > config.max_export_bytes:
        cap_result = CheckerResult(
            checker_name="capacity_guard",
            status="DECLINED_CAPACITY",
            checked_records=0,
            errors=(
                f"export size ({export_size} bytes) exceeds max_export_bytes "
                f"({config.max_export_bytes} bytes)",
            ),
        )
        trace = build_prov_o_trace(
            challenge_sha256=actual_challenge_sha256,
            export_sha256=actual_export_sha256,
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            mechanical_status="DECLINED_CAPACITY",
            checker_names=("capacity_guard",),
        )
        _emit_audit(audit_sink, trace)
        return VerificationVerdict(
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            mechanical_status="DECLINED_CAPACITY",
            mechanical_passed=False,
            semantic_attested=False,
            materiality_tier=spec.materiality_tier,
            challenge_sha256=actual_challenge_sha256,
            export_sha256=actual_export_sha256,
            checker_results=(cap_result,),
            escalation_reasons=("declined_capacity:export_bytes_exceeded",),
            prov_o_trace=trace,
        )

    # Step 3: Run built-in deterministic AST/allowlist/DAG checker + external kernel adapters.
    results: list[CheckerResult] = [_run_builtin_checker(spec, config, export_path)]
    ran_names: set[str] = {BUILTIN_CHECKER_NAME}

    for adapter in external_adapters:
        if adapter.name in ran_names:
            return _fail_verdict(
                challenge_sha256=actual_challenge_sha256,
                export_sha256=actual_export_sha256,
                materiality_tier=spec.materiality_tier,
                reason=f"duplicate_checker_name:{adapter.name}",
                checker_results=tuple(results),
                audit_sink=audit_sink,
            )
        ran_names.add(adapter.name)
        results.append(
            adapter.verify(
                challenge_path,
                config_path,
                export_path,
                timeout_seconds=adapter_timeout_seconds,
            )
        )

    # Enforce that every checker required by ComparatorConfig executed.
    missing_checkers = [name for name in config.required_checkers if name not in ran_names]
    if missing_checkers:
        results.append(
            CheckerResult(
                checker_name="checker_quorum",
                status="FAIL",
                checked_records=0,
                errors=tuple(f"missing required checker: {name}" for name in missing_checkers),
            )
        )

    results_tuple = tuple(results)
    checker_names = [res.checker_name for res in results_tuple]

    # Fail-closed aggregation: any FAIL -> FAIL/HARD_ABORT; else any DECLINED_CAPACITY -> HOLD;
    # else mechanical PASS -> HOLD until semantic_gate verifies SemanticAttestation.
    if any(res.status == "FAIL" for res in results_tuple):
        fail_reasons = tuple(
            f"{res.checker_name}:{err}"
            for res in results_tuple
            if res.status == "FAIL"
            for err in (res.errors or ("failed",))
        )
        trace = build_prov_o_trace(
            challenge_sha256=actual_challenge_sha256,
            export_sha256=actual_export_sha256,
            layer0_status="FAIL",
            decision="HARD_ABORT",
            mechanical_status="FAIL",
            checker_names=checker_names,
        )
        _emit_audit(audit_sink, trace)
        return VerificationVerdict(
            layer0_status="FAIL",
            decision="HARD_ABORT",
            mechanical_status="FAIL",
            mechanical_passed=False,
            semantic_attested=False,
            materiality_tier=spec.materiality_tier,
            challenge_sha256=actual_challenge_sha256,
            export_sha256=actual_export_sha256,
            checker_results=results_tuple,
            escalation_reasons=fail_reasons,
            prov_o_trace=trace,
        )

    if any(res.status == "DECLINED_CAPACITY" for res in results_tuple):
        cap_reasons = tuple(
            f"{res.checker_name}:{err}"
            for res in results_tuple
            if res.status == "DECLINED_CAPACITY"
            for err in (res.errors or ("declined_capacity",))
        )
        trace = build_prov_o_trace(
            challenge_sha256=actual_challenge_sha256,
            export_sha256=actual_export_sha256,
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            mechanical_status="DECLINED_CAPACITY",
            checker_names=checker_names,
        )
        _emit_audit(audit_sink, trace)
        return VerificationVerdict(
            layer0_status="HOLD",
            decision="ESCALATE_HITL",
            mechanical_status="DECLINED_CAPACITY",
            mechanical_passed=False,
            semantic_attested=False,
            materiality_tier=spec.materiality_tier,
            challenge_sha256=actual_challenge_sha256,
            export_sha256=actual_export_sha256,
            checker_results=results_tuple,
            escalation_reasons=cap_reasons,
            prov_o_trace=trace,
        )

    # Mechanical checks passed; default remains HOLD until semantic attestation is applied.
    trace = build_prov_o_trace(
        challenge_sha256=actual_challenge_sha256,
        export_sha256=actual_export_sha256,
        layer0_status="HOLD",
        decision="ESCALATE_HITL",
        mechanical_status="PASS",
        checker_names=checker_names,
    )
    _emit_audit(audit_sink, trace)
    return VerificationVerdict(
        layer0_status="HOLD",
        decision="ESCALATE_HITL",
        mechanical_status="PASS",
        mechanical_passed=True,
        semantic_attested=False,
        materiality_tier=spec.materiality_tier,
        challenge_sha256=actual_challenge_sha256,
        export_sha256=actual_export_sha256,
        checker_results=results_tuple,
        escalation_reasons=("semantic_attestation_required",),
        prov_o_trace=trace,
    )
