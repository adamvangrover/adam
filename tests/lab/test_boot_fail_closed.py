"""Unit tests for ADAM v30.1.1 Phase 1 Path B fail-closed boot & RPC contracts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from lab.env_boot_credit_kernel import (
    BootAbortError,
    CreditKernelRPCRequest,
    PathConfinementError,
    RPCContractError,
    ReviewPacket,
    SandboxFS,
    boot_credit_kernel,
    compute_expected_digests,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _seed_valid_repo(root: Path) -> dict[str, str]:
    files = {
        "uv.lock": "version = 1\n",
        "evals/schemas/benchmark_fixture.schema.json": json.dumps({"type": "object", "title": "BenchmarkFixture"}),
        "evals/fixtures/adam_v1_smoke.jsonl": '{"fixture_id": "smoke-1"}\n',
        "evals/fixtures/claude_5_6_regression_pack.jsonl": '{"fixture_id": "reg-1"}\n',
        "adam_os/contexts/governance/rules.jsonLogic": json.dumps({"default_credit_risk": {"logic": {"<=": [{"var": "ltv"}, 0.65]}, "threshold": 0.65}}),
    }
    manifest_lines: list[str] = []
    digests: dict[str, str] = {}
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        digest = _sha256(content)
        digests[rel] = digest
        if rel.startswith("evals/"):
            manifest_lines.append(f"{digest}  {rel}")

    manifest_content = "\n".join(manifest_lines) + "\n"
    manifest_path = root / "evals/fixtures/manifest.sha256"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest_content, encoding="utf-8")
    digests["evals/fixtures/manifest.sha256"] = _sha256(manifest_content)
    return digests


class TestBootFailClosed(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "repo"
        self.logs = Path(self._tmp.name) / "logs"
        self.root.mkdir(parents=True)
        self.logs.mkdir(parents=True)
        self.digests = _seed_valid_repo(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_clean_five_stage_boot_and_prov_activity(self) -> None:
        ctx = boot_credit_kernel(
            run_id="run-clean-001",
            repo_root=self.root,
            git_commit_sha="abcdef1234567",
            jsonlogic_version="v30.1.2",
            expected_digests=self.digests,
            egress_mode="offline_replay",
            log_base_dir=self.logs,
        )
        self.assertTrue(ctx.manifest.halt_latch_clear)
        self.assertEqual(len(ctx.manifest.boot_sha256), 64)
        self.assertFalse(ctx.rpc.live_writes_enabled)
        events = ctx.prov_logger.read_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["prov:type"], "prov:Activity")
        self.assertEqual(events[0]["activity_type"], "boot_credit_kernel")

    def test_live_repo_boot_succeeds_against_real_manifest(self) -> None:
        live_digests = compute_expected_digests(REPO_ROOT)
        ctx = boot_credit_kernel(
            run_id="run-live-001",
            repo_root=REPO_ROOT,
            git_commit_sha="abcdef1234567",
            jsonlogic_version="v30.1.2",
            expected_digests=live_digests,
            egress_mode="offline_replay",
            log_base_dir=self.logs,
        )
        self.assertTrue(ctx.manifest.halt_latch_clear)
        self.assertEqual(ctx.manifest.uv_lock_sha256, live_digests["uv.lock"])
        self.assertEqual(ctx.manifest.fixture_manifest_sha256, live_digests["evals/fixtures/manifest.sha256"])

    def test_stage1_adam_halt_aborts_and_logs_failure(self) -> None:
        (self.root / ".adam_halt").write_text("STOP\n", encoding="utf-8")
        with self.assertRaises(BootAbortError) as raised:
            boot_credit_kernel(
                run_id="run-halt-001",
                repo_root=self.root,
                git_commit_sha="abcdef1234567",
                jsonlogic_version="v30.1.2",
                expected_digests=self.digests,
                log_base_dir=self.logs,
            )
        self.assertIn("stage_1_halt_and_quarantine", str(raised.exception))
        ledger = self.logs / "run-halt-001" / "prov_o.jsonl"
        events = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(events[-1]["activity_type"], "boot_abort")

    def test_stage1_quarantined_target_aborts(self) -> None:
        for bad_target in (
            "src/antigravity_ide/server.py",
            "services/webapp/client/pnpm-lock.yaml",
        ):
            with self.assertRaises(BootAbortError):
                boot_credit_kernel(
                    run_id="run-quarantine-001",
                    repo_root=self.root,
                    git_commit_sha="abcdef1234567",
                    jsonlogic_version="v30.1.2",
                    expected_digests=self.digests,
                    target_paths=(bad_target,),
                    log_base_dir=self.logs,
                )

    def test_stage2_sha256_drift_aborts(self) -> None:
        (self.root / "uv.lock").write_text("version = 999\n", encoding="utf-8")
        with self.assertRaises(BootAbortError) as raised:
            boot_credit_kernel(
                run_id="run-drift-001",
                repo_root=self.root,
                git_commit_sha="abcdef1234567",
                jsonlogic_version="v30.1.2",
                expected_digests=self.digests,
                log_base_dir=self.logs,
            )
        self.assertIn("SHA-256 drift", str(raised.exception))

    def test_stage2_custom_rules_path_requires_digest_and_changes_boot_sha(self) -> None:
        alt_rel = "adam_os/contexts/governance/alt_rules.jsonLogic"
        alt_path = self.root / alt_rel
        alt_path.write_text(json.dumps({"default_credit_risk": {"logic": {"<=": [{"var": "ltv"}, 0.40]}}}), encoding="utf-8")
        with self.assertRaises(BootAbortError):
            boot_credit_kernel(
                run_id="run-alt-unverified",
                repo_root=self.root,
                git_commit_sha="abcdef1234567",
                jsonlogic_version="v30.1.2",
                expected_digests=self.digests,
                rules_rel_path=alt_rel,
                log_base_dir=self.logs,
            )
        ctx_default = boot_credit_kernel(
            run_id="run-default-rules",
            repo_root=self.root,
            git_commit_sha="abcdef1234567",
            jsonlogic_version="v30.1.2",
            expected_digests=self.digests,
            log_base_dir=self.logs,
        )
        alt_digests = {**self.digests, alt_rel: _sha256(alt_path.read_text(encoding="utf-8"))}
        ctx_alt = boot_credit_kernel(
            run_id="run-alt-verified",
            repo_root=self.root,
            git_commit_sha="abcdef1234567",
            jsonlogic_version="v30.1.2",
            expected_digests=alt_digests,
            rules_rel_path=alt_rel,
            log_base_dir=self.logs,
        )
        self.assertNotEqual(ctx_default.manifest.boot_sha256, ctx_alt.manifest.boot_sha256)

    def test_sandbox_fs_blocks_traversal_and_quarantine(self) -> None:
        fs = SandboxFS(allowed_root=self.root)
        outside = self.root.parent / "secret.txt"
        outside.write_text("nope", encoding="utf-8")
        link_path = self.root / "escape_link.txt"
        os.symlink(outside, link_path)

        bad_paths = (
            "../secret.txt",
            "%2e%2e/secret.txt",
            "uv.lock\x00.txt",
            "/etc/passwd",
            "escape_link.txt",
            "src/antigravity_ide/server.py",
            "services/webapp/client/pnpm-lock.yaml",
        )
        for bad in bad_paths:
            with self.subTest(bad_path=bad):
                with self.assertRaises(PathConfinementError):
                    fs.resolve_confined(bad)

    def test_strict_jsonrpc_and_review_packet_contracts(self) -> None:
        ctx = boot_credit_kernel(
            run_id="run-rpc-001",
            repo_root=self.root,
            git_commit_sha="abcdef1234567",
            jsonlogic_version="v30.1.2",
            expected_digests=self.digests,
            log_base_dir=self.logs,
        )
        req = CreditKernelRPCRequest(
            jsonrpc="2.0",
            request_id="req-1",
            boot_sha256=ctx.manifest.boot_sha256,
            method="covenant_headroom_calculator",
            jsonlogic_version="v30.1.2",
            params={"actual_leverage": 4.2, "max_leverage": 5.0},
        )
        resp = ctx.rpc.dispatch(req)
        self.assertEqual(resp.jsonrpc, "2.0")
        self.assertEqual(resp.result["headroom_turns"], 0.8)
        self.assertFalse(resp.result["breached"])
        self.assertTrue(resp.prov_o_event_id.startswith("urn:adam:prov:"))

        with self.assertRaises(ValidationError):
            CreditKernelRPCRequest(
                jsonrpc="1.0",  # type: ignore[arg-type]
                request_id="req-bad",
                boot_sha256=ctx.manifest.boot_sha256,
                method="simulate_credit_risk",
                jsonlogic_version="v30.1.2",
                params={},
            )

        with self.assertRaises(ValidationError):
            CreditKernelRPCRequest(
                jsonrpc="2.0",
                request_id="req-extra",
                boot_sha256=ctx.manifest.boot_sha256,
                method="simulate_credit_risk",
                jsonlogic_version="v30.1.2",
                params={},
                unexpected_field=True,  # type: ignore[call-arg]
            )

        with self.assertRaises(RPCContractError):
            ctx.rpc.dispatch(
                CreditKernelRPCRequest(
                    jsonrpc="2.0",
                    request_id="req-bad-boot",
                    boot_sha256="0" * 64,
                    method="simulate_credit_risk",
                    jsonlogic_version="v30.1.2",
                    params={"pd": 0.02, "lgd": 0.4, "ead": 100.0},
                )
            )

        packet = ReviewPacket(
            boot_sha256=ctx.manifest.boot_sha256,
            git_commit_sha="abcdef1234567",
            materiality_tier=0,
            layer0_verdict="PASS",
            layer1_composite_score=4.5,
            paired_eval_summary={"status": "verified"},
            adversarial_challenger_verdict="ESCALATE_HITL",
            prov_o_ledger_uri=ctx.prov_logger.ledger_uri,
            artifact_sha256_list=list(self.digests.values()),
        )
        with self.assertRaises(ValidationError):
            packet.layer0_verdict = "FAIL"  # type: ignore[misc]

    def test_static_hygiene_invariants(self) -> None:
        pkg_dir = REPO_ROOT / "lab" / "env_boot_credit_kernel"
        forbidden = ("pickle.load", "eval(", "exec(", "importlib", "__import__", "jules")
        for py_file in sorted(pkg_dir.glob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            self.assertLess(len(text.splitlines()), 300, f"{py_file.name} exceeds 300 LOC")
            lowered = text.lower()
            for token in forbidden:
                self.assertNotIn(token.lower(), lowered, f"Forbidden token {token!r} in {py_file.name}")
