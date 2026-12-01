"""RT-01…RT-08 evidence records. Each test emits one JSON record (``$ADAM_RT_REPORT``, JSONL).

With ``ADAM_RT_REQUIRE_ALL=1`` the session fails unless all eight IDs ran and passed; skipped tests count as
failures, and the matrix may not use ``unittest.mock``/``monkeypatch.setattr`` (mocked tests fail).
"""
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

RT_IDS = [f"RT-0{i}" for i in range(1, 9)]
RT_VERSION = "adam.rt_matrix.v1"
MATRIX = Path(__file__).with_name("test_rt_matrix.py")
_records: dict = {}


class RtEvidence:
    def __init__(self) -> None:
        self.expected = self.actual = self.exit_status = None
        self.fixture_digest = hashlib.sha256(b"").hexdigest()

    def set(self, *, expected, actual, fixture, exit_status=None) -> None:
        self.expected, self.actual, self.exit_status = expected, actual, exit_status
        self.fixture_digest = hashlib.sha256(json.dumps(fixture, sort_keys=True, default=str).encode()).hexdigest()


@pytest.fixture
def rt() -> RtEvidence:
    return RtEvidence()


def _rt_id(name: str):
    match = re.match(r"test_rt0(\d)_", name)
    return f"RT-0{match.group(1)}" if match else None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    rt_id = _rt_id(item.name)
    if rt_id is None or not (report.when == "call" or report.skipped or report.failed):
        return
    evidence = getattr(item, "funcargs", {}).get("rt") or RtEvidence()
    status = "SKIPPED" if report.skipped else ("PASS" if report.passed else "FAIL")
    record = {
        "id": rt_id, "version": RT_VERSION, "fixture_digest": evidence.fixture_digest,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "ci": bool(os.environ.get("CI"))},
        "expected": evidence.expected, "actual": evidence.actual, "exit_status": evidence.exit_status,
        "status": status, "trace": report.longreprtext if report.failed else item.nodeid,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provenance_ref": f"adam:rt/{rt_id}@{os.environ.get('GITHUB_SHA', 'local')}",
    }
    if _records.get(rt_id, {}).get("status") != "FAIL":
        _records[rt_id] = record
    if os.environ.get("ADAM_RT_REPORT"):
        with open(os.environ["ADAM_RT_REPORT"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")


def pytest_sessionfinish(session, exitstatus):
    if os.environ.get("ADAM_RT_REQUIRE_ALL") != "1":
        return
    problems = [f"{i}: {_records.get(i, {}).get('status', 'NOT RUN')}" for i in RT_IDS
                if _records.get(i, {}).get("status") != "PASS"]
    source = MATRIX.read_text(encoding="utf-8")
    problems += [f"mocking not allowed in RT matrix: {t}" for t in ("unittest.mock", "monkeypatch.setattr")
                 if t in source]
    if problems:
        print("\nRT gate: FAIL\n  " + "\n  ".join(problems))
        session.exitstatus = 1
    else:
        print("\nRT gate: PASS (RT-01…RT-08)")
