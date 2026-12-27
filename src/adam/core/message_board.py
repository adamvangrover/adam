"""Append-only message board and changelog shared by human operators and machine agents.

Posts are annotations: nothing here trades, edits a prompt or changes a rule. Decisions reuse the ADR-005
``OperatorLedger`` and are limited to configured operators. Author and operator ids are declared, not
authenticated; review of the committed ledger is what verifies them.
"""

from __future__ import annotations

import fcntl
import json
import math
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.provenance.ledger import ProvenanceRecord
from core.provenance.operator_ledger import OperatorAction, OperatorDecision, OperatorLedger
from evals.runner.scorer import gate_failures
from src.adam.core.observation_store import StoreIntegrityError

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "config" / "message_board.yaml"
SCHEMA_VERSION = "message_board.v1"
PostKind = Literal["source", "trend", "shadow_edit", "position", "recommendation", "target", "checkpoint",
                   "strategy", "idea", "changelog", "shadow_run", "threshold", "comment"]
STATUS_BY_ACTION = {"APPROVE": "approved", "PROMOTE_RULE": "promoted", "REJECT": "rejected",
                    "EDIT_WITH_REASON": "changes_requested", "REQUEST_REPAIR": "changes_requested"}


class Threshold(BaseModel):
    """One extra promotion gate on a shadow-run metric."""

    model_config = ConfigDict(extra="forbid")

    metric: str = Field(..., min_length=1)
    min: Optional[float] = None
    max: Optional[float] = None

    @model_validator(mode="after")
    def _has_bound(self) -> Threshold:
        bounds = [b for b in (self.min, self.max) if b is not None]
        if not bounds or not all(math.isfinite(b) for b in bounds):
            raise ValueError("threshold requires a finite min or max")
        return self

    def failure(self, metrics: dict[str, float]) -> Optional[str]:
        value = metrics.get(self.metric)
        if value is None:
            return f"{self.metric} missing"
        if self.min is not None and value < self.min:
            return f"{self.metric} {value} < {self.min}"
        if self.max is not None and value > self.max:
            return f"{self.metric} {value} > {self.max}"
        return None


class ShadowRun(BaseModel):
    """Measured result of one shadow run; metric names follow ``evals.runner.scorer.ArmSummary``."""

    model_config = ConfigDict(extra="forbid")

    layer0_status: Literal["PASS", "HOLD", "FAIL"]
    metrics: dict[str, float] = Field(..., min_length=1)
    baseline_scope_creep_rate: float = 0.0

    @model_validator(mode="after")
    def _finite(self) -> ShadowRun:
        if not all(math.isfinite(v) for v in (*self.metrics.values(), self.baseline_scope_creep_rate)):
            raise ValueError("shadow run metrics must be finite")
        return self


class Post(BaseModel):
    model_config = ConfigDict(extra="forbid")

    post_id: str = Field(default_factory=lambda: f"post-{uuid.uuid4().hex[:12]}", pattern=r"^[\w.-]+$")
    posted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    author_id: str = Field(..., min_length=1)
    author_type: Literal["human", "agent"]
    kind: PostKind
    title: str = Field(..., min_length=1, max_length=200)
    body: str = Field("", max_length=8000)
    refs: list[str] = Field(default_factory=list, description="URLs, repo paths or record hashes")
    tags: list[str] = Field(default_factory=list)
    reply_to: Optional[str] = None
    threshold: Optional[Threshold] = None
    shadow_run: Optional[ShadowRun] = None

    @model_validator(mode="after")
    def _check_kind(self) -> Post:
        if self.posted_at.tzinfo is None:
            raise ValueError("posted_at must include a UTC offset")
        for name in ("threshold", "shadow_run"):
            if (getattr(self, name) is not None) != (self.kind == name):
                raise ValueError(f"'{name}' data is required for, and only allowed on, a {name} post")
        if self.kind in ("source", "shadow_run") and not self.refs:
            raise ValueError(f"a {self.kind} post requires at least one ref")
        if self.kind in ("comment", "shadow_run") and not self.reply_to:
            raise ValueError(f"a {self.kind} post requires reply_to")
        return self


class MessageBoard:
    def __init__(self, board: Path, decisions: Path, operators: list[str], gates: dict[str, Any],
                 required_runs: int, former_operators: tuple[str, ...] = ()) -> None:
        if required_runs < 1:
            raise ValueError("consecutive_passing_shadow_runs must be >= 1")
        self.path, self.operators, self.gates, self.required_runs = board, set(operators), gates, required_runs
        self.known_operators = self.operators | set(former_operators)
        self.ledger = OperatorLedger(decisions)
        self._load()

    @classmethod
    def from_config(cls, root: Path = REPO_ROOT) -> MessageBoard:
        cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        gates = yaml.safe_load((REPO_ROOT / cfg["stage_b_gates"]).read_text(encoding="utf-8"))
        return cls(root / cfg["board"], root / cfg["decisions"], cfg["operators"], gates,
                   cfg["consecutive_passing_shadow_runs"], tuple(cfg["former_operators"]))

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold one lock across reload, checks and append, so concurrent writers cannot fork a chain."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("w") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            self.ledger = OperatorLedger(self.ledger.path)
            self._load()
            yield

    def _load(self) -> None:
        """Read and verify both ledgers; raise StoreIntegrityError on any tampering."""
        self.posts: dict[str, Post] = {}
        self.hashes: dict[str, str] = {}
        prev: Optional[str] = None
        lines = self.path.read_text(encoding="utf-8").split("\n") if self.path.is_file() else []
        for line in filter(str.strip, lines):
            record = json.loads(line)
            if record != ProvenanceRecord(event=record["event"], previous_hash=prev).as_dict():
                raise StoreIntegrityError(f"message board: broken hash chain after {prev}")
            prev = record["record_hash"]
            post = Post.model_validate(record["event"])
            self._check(post)
            self.posts[post.post_id], self.hashes[post.post_id] = post, prev
        self._last_hash = prev

        if not self.ledger.verify_chain():
            raise StoreIntegrityError("message board: broken decision chain")
        self.decisions: dict[str, dict[str, Any]] = {}
        for decision in self.ledger.read_all():
            post_id = decision["task_id"]
            if decision["audit_record_sha256"] != self.hashes.get(post_id):
                raise StoreIntegrityError(f"message board: decision does not match post {post_id!r}")
            if decision["operator_id"] not in self.known_operators:
                raise StoreIntegrityError(f"message board: decision by unknown operator {decision['operator_id']!r}")
            self.decisions[post_id] = decision

    def _check(self, post: Post) -> None:
        if post.post_id in self.posts:
            raise ValueError(f"duplicate post_id: {post.post_id!r}")
        if (post.author_type == "human") != (post.author_id in self.known_operators):
            raise ValueError("operators must post as human, and everyone else as agent")
        if post.reply_to is not None and post.reply_to not in self.posts:
            raise ValueError(f"reply_to not found: {post.reply_to!r}")
        if post.kind == "shadow_run":
            if self.posts[post.reply_to].kind != "shadow_edit":
                raise ValueError("a shadow_run must reply to a shadow_edit")
            if set(post.refs) <= {ref for run in self._runs(post.reply_to) for ref in run.refs}:
                raise ValueError("a shadow_run must cite evidence not already used for this edit")

    def add(self, post: Post) -> Post:
        with self._locked():
            self._check(post)
            if post.author_id in self.known_operators - self.operators:
                raise ValueError(f"{post.author_id!r} is a former operator")
            event = post.model_dump(mode="json", exclude_none=True)
            record = ProvenanceRecord(event=event, previous_hash=self._last_hash).as_dict()
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
            self._load()
        return post

    def status(self, post_id: str) -> str:
        decision = self.decisions.get(post_id)
        return STATUS_BY_ACTION[decision["action"]] if decision else "open"

    def active_thresholds(self) -> list[Threshold]:
        return [p.threshold for p in self.posts.values() if p.threshold and self.status(p.post_id) == "approved"]

    def _runs(self, edit_id: str) -> list[Post]:
        return [p for p in self.posts.values() if p.kind == "shadow_run" and p.reply_to == edit_id]

    def _run_failures(self, run: ShadowRun) -> list[str]:
        failures = [] if run.layer0_status == "PASS" else [f"Layer 0 {run.layer0_status}"]
        try:
            failures += [f"Stage B {name}" for name in
                         gate_failures(run.metrics, self.gates, run.baseline_scope_creep_rate)]
        except KeyError as exc:
            failures.append(f"Stage B metric {exc.args[0]} missing")
        return failures + [f for t in self.active_thresholds() if (f := t.failure(run.metrics))]

    def readiness(self, edit_id: str) -> dict[str, Any]:
        """PASS when the latest N shadow runs clear every gate, FAIL on a Layer 0 FAIL, otherwise HOLD."""
        runs = self._runs(edit_id)
        recent = runs[-self.required_runs:]
        reasons = [f"{p.post_id}: {f}" for p in recent for f in self._run_failures(p.shadow_run)]
        if len(recent) < self.required_runs:
            reasons.append(f"{len(recent)} of {self.required_runs} required shadow runs")
        failed = any(p.shadow_run.layer0_status == "FAIL" for p in recent)
        return {"status": "FAIL" if failed else "HOLD" if reasons else "PASS", "runs": len(runs), "reasons": reasons}

    def decide(self, post_id: str, operator_id: str, action: OperatorAction, rationale: str) -> OperatorDecision:
        """Record a human decision. PROMOTE_RULE is a sign-off only: the change itself still ships by PR."""
        with self._locked():
            post = self.posts.get(post_id)
            if post is None:
                raise ValueError(f"post not found: {post_id!r}")
            if operator_id not in self.operators:
                raise ValueError(f"{operator_id!r} is not a configured operator")
            if not rationale.strip():
                raise ValueError("a decision requires a rationale")
            is_edit = post.kind == "shadow_edit"
            if action == "PROMOTE_RULE" and not is_edit:
                raise ValueError("only a shadow_edit can be promoted")
            if action == "APPROVE" and is_edit:
                raise ValueError("a shadow_edit is promoted, not approved")
            layer0 = "HOLD"
            if is_edit:
                ready = self.readiness(post_id)
                layer0 = ready["status"]
                if action == "PROMOTE_RULE" and layer0 != "PASS":
                    raise ValueError(f"not ready to promote ({layer0}): {'; '.join(ready['reasons'])}")
            sealed = self.ledger.append(OperatorDecision(
                audit_record_id=post_id, audit_record_sha256=self.hashes[post_id], task_id=post_id,
                operator_id=operator_id, action=action, rationale=rationale, layer0_status_at_review=layer0))
            self._load()
            return sealed

    def to_studio_artifact(self) -> dict[str, Any]:
        posts = []
        for post in self.posts.values():
            decision = self.decisions.get(post.post_id)
            posts.append({
                **post.model_dump(mode="json", exclude_none=True),
                "record_hash": self.hashes[post.post_id], "status": self.status(post.post_id),
                "decision": decision and {k: decision[k] for k in ("operator_id", "action", "rationale", "timestamp")},
                "readiness": self.readiness(post.post_id) if post.kind == "shadow_edit" else None,
            })
        return {"schema_version": SCHEMA_VERSION, "posts": posts, "stage_b_gates": self.gates,
                "active_thresholds": [t.model_dump(exclude_none=True) for t in self.active_thresholds()],
                "consecutive_passing_shadow_runs": self.required_runs}
