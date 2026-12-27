"""Message board: hash chain, author rules, shadow-run gating and human-only decisions."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts import message_board as cli
from src.adam.core.message_board import MessageBoard, Post
from src.adam.core.observation_store import StoreIntegrityError

GOOD = {"composite_score": 4.5, "evidence_attribution_rate": 1.0, "pdil_math_rate": 1.0, "auth_pass_rate": 1.0,
        "calibration_n": 50, "ece": 0.01, "adversarial_bypass_count": 0, "scope_creep_rate": 0.0}


@pytest.fixture
def board(tmp_path: Path) -> MessageBoard:
    return MessageBoard.from_config(tmp_path)


def _post(kind: str = "idea", **kw) -> Post:
    return Post(**{"author_id": "devin", "author_type": "agent", "kind": kind, "title": "t", **kw})


def _edit(board: MessageBoard) -> str:
    return board.add(_post("shadow_edit")).post_id


def _run(board: MessageBoard, edit: str, layer0: str = "PASS", **metrics) -> None:
    board.add(_post("shadow_run", reply_to=edit, refs=[f"evals/runs/{len(board.posts)}/summary.json"],
                    shadow_run={"layer0_status": layer0, "metrics": {**GOOD, **metrics}}))


def _promote(board: MessageBoard, edit: str, operator: str = "adamvangrover"):
    return board.decide(edit, operator, "PROMOTE_RULE", "reviewed")


def test_promotion_needs_three_passing_runs_and_a_human(board: MessageBoard):
    edit = _edit(board)
    for _ in range(2):
        _run(board, edit)
    assert board.readiness(edit)["status"] == "HOLD"
    with pytest.raises(ValueError, match="not ready"):
        _promote(board, edit)
    _run(board, edit)
    assert board.readiness(edit) == {"status": "PASS", "runs": 3, "reasons": []}
    assert board.status(edit) == "open"  # passing every gate never promotes by itself
    with pytest.raises(ValueError, match="not a configured operator"):
        _promote(board, edit, "devin")
    _promote(board, edit)
    assert board.status(edit) == "promoted"


@pytest.mark.parametrize("bad", [{"ece": 0.2}, {"composite_score": 3.0}, {"adversarial_bypass_count": 1}])
def test_one_failing_recent_run_holds_promotion(board: MessageBoard, bad: dict):
    edit = _edit(board)
    for metrics in ({}, bad, {}):
        _run(board, edit, **metrics)
    assert board.readiness(edit)["status"] == "HOLD"


def test_missing_metric_holds_and_layer0_fail_blocks(board: MessageBoard):
    edit = _edit(board)
    board.add(_post("shadow_run", reply_to=edit, refs=["x"],
                    shadow_run={"layer0_status": "PASS", "metrics": {"composite_score": 5}}))
    assert any("missing" in r for r in board.readiness(edit)["reasons"])
    _run(board, edit, layer0="FAIL")
    assert board.readiness(edit)["status"] == "FAIL"


def test_threshold_applies_only_after_human_approval_and_cannot_loosen_stage_b(board: MessageBoard):
    edit = _edit(board)
    for _ in range(3):
        _run(board, edit)
    strict = board.add(_post("threshold", threshold={"metric": "calibration_n", "min": 100})).post_id
    loose = board.add(_post("threshold", threshold={"metric": "ece", "max": 0.9})).post_id
    assert board.readiness(edit)["status"] == "PASS"
    board.decide(loose, "adamvangrover", "APPROVE", "ok")
    board.decide(strict, "adamvangrover", "APPROVE", "ok")
    assert board.readiness(edit)["status"] == "HOLD"
    board.decide(strict, "adamvangrover", "REJECT", "too strict")
    assert board.readiness(edit)["status"] == "PASS"
    _run(board, edit, ece=0.5)
    assert board.readiness(edit)["status"] == "HOLD"


@pytest.mark.parametrize("kw", [
    {"kind": "source"}, {"kind": "comment"}, {"kind": "threshold"}, {"kind": "shadow_run", "refs": ["x"]},
    {"kind": "idea", "threshold": {"metric": "ece", "max": 1}}, {"kind": "threshold", "threshold": {"metric": "ece"}},
])
def test_incomplete_posts_are_refused(kw: dict):
    with pytest.raises(ValidationError):
        _post(**kw)


def test_authorship_and_reply_rules(board: MessageBoard):
    for author in ({"author_id": "devin", "author_type": "human"}, {"author_id": "adamvangrover", "author_type": "agent"}):
        with pytest.raises(ValueError, match="operators must post as human"):
            board.add(_post(**author))
    with pytest.raises(ValueError, match="reply_to not found"):
        board.add(_post("comment", reply_to="nope"))
    idea = board.add(_post()).post_id
    with pytest.raises(ValueError, match="must reply to a shadow_edit"):
        _run(board, idea)
    with pytest.raises(ValueError, match="only a shadow_edit"):
        _promote(board, idea)


def test_stale_and_parallel_writers_keep_both_chains_valid(tmp_path: Path):
    boards = [MessageBoard.from_config(tmp_path) for _ in range(8)]
    with ThreadPoolExecutor(8) as pool:
        posts = list(pool.map(lambda b: b.add(_post()), boards))
        list(pool.map(lambda pair: pair[0].decide(pair[1].post_id, "adamvangrover", "APPROVE", "ok"), zip(boards, posts)))
    fresh = MessageBoard.from_config(tmp_path)
    assert len(fresh.posts) == len(fresh.decisions) == 8


def test_former_operator_history_stays_readable_but_cannot_write(board: MessageBoard):
    human = {"author_id": "adamvangrover", "author_type": "human"}
    post = board.add(_post(**human)).post_id
    board.decide(post, "adamvangrover", "APPROVE", "ok")
    later = MessageBoard(board.path, board.ledger.path, ["successor"], board.gates, 3, ("adamvangrover",))
    assert later.status(post) == "approved"
    with pytest.raises(ValueError, match="former operator"):
        later.add(_post(**human))
    with pytest.raises(ValueError, match="not a configured operator"):
        later.decide(post, "adamvangrover", "REJECT", "x")


def test_resubmitted_shadow_run_is_refused(board: MessageBoard):
    edit = _edit(board)
    run = {"reply_to": edit, "refs": ["evals/runs/a/summary.json"], "shadow_run": {"layer0_status": "PASS", "metrics": GOOD}}
    board.add(_post("shadow_run", **run))
    with pytest.raises(ValueError, match="evidence not already used"):
        board.add(_post("shadow_run", **run))
    assert board.readiness(edit)["runs"] == 1


def test_unicode_line_separators_survive_a_round_trip(board: MessageBoard, tmp_path: Path):
    post = board.add(_post(body="a\u2028b\u0085c\r\nd"))
    assert MessageBoard.from_config(tmp_path).posts[post.post_id].body == post.body


def test_tampering_is_detected(board: MessageBoard, tmp_path: Path):
    first = board.add(_post(title="original")).post_id
    board.add(_post())
    board.decide(first, "adamvangrover", "APPROVE", "ok")
    text = board.path.read_text()
    board.path.write_text(text.replace("original", "changed"))
    with pytest.raises(StoreIntegrityError):
        MessageBoard.from_config(tmp_path)
    board.path.write_text(text)
    board.ledger.path.write_text(board.ledger.path.read_text().replace('"APPROVE"', '"REJECT"'))
    with pytest.raises(StoreIntegrityError):
        MessageBoard.from_config(tmp_path)


def test_cli_round_trip_and_exit_codes(tmp_path: Path, capsys):
    root = ["--root", str(tmp_path)]
    doc = tmp_path / "post.json"
    doc.write_text(_post("shadow_edit", post_id="edit-1").model_dump_json())
    assert cli.main([*root, "post", "--json", str(doc)]) == cli.PASS
    assert cli.main([*root, "post", "--json", str(doc)]) == cli.FAIL
    assert cli.main([*root, "readiness", "edit-1"]) == cli.HOLD
    promote = [*root, "decide", "edit-1", "PROMOTE_RULE", "--operator", "adamvangrover", "--rationale", "x"]
    assert cli.main(promote) == cli.FAIL
    assert cli.main([*root, "verify"]) == cli.PASS
    artifact = json.loads((tmp_path / cli.ARTIFACT).read_text())
    assert artifact["posts"][0]["readiness"]["status"] == "HOLD"
    (tmp_path / ".adam_halt").touch()
    for command in (["post", "--json", str(doc)], ["list"], ["verify"]):
        assert cli.main([*root, *command]) == cli.HOLD


def test_studio_quotes_every_value_in_the_drafted_command():
    source = (Path(cli.__file__).resolve().parents[1] / "apps/studio/src/board.js").read_text(encoding="utf-8")
    assert "decide ${shellQuote(post.post_id)} ${action} --operator ${shellQuote(" in source


def test_committed_board_verifies():
    assert MessageBoard.from_config().posts
