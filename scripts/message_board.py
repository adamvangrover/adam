#!/usr/bin/env python3
"""Post to, decide on and read the operator/agent message board (data/message_board/).

    python scripts/message_board.py post --json post.json          # or --json - for stdin
    python scripts/message_board.py decide POST_ID PROMOTE_RULE --operator adamvangrover --rationale "..."
    python scripts/message_board.py list [--kind shadow_edit] [--status open]
    python scripts/message_board.py readiness POST_ID              # exit 0 PASS, 2 HOLD, 4 FAIL
    python scripts/message_board.py verify

Writes refresh the Studio artifact. Exit codes: 0 PASS, 2 HOLD, 4 FAIL (refused or failed verification).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import get_args

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.provenance.operator_ledger import OperatorAction  # noqa: E402
from src.adam.core.adapters.local import FileHaltLatch  # noqa: E402
from src.adam.core.message_board import MessageBoard, Post, PostKind  # noqa: E402
from src.adam.core.observation_store import StoreIntegrityError  # noqa: E402

PASS, HOLD, FAIL = 0, 2, 4
ARTIFACT = Path("apps/studio/src/artifacts/message_board.json")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("post").add_argument("--json", required=True, help="Post JSON file, or - for stdin")
    decide = sub.add_parser("decide")
    decide.add_argument("post_id")
    decide.add_argument("action", choices=get_args(OperatorAction))
    decide.add_argument("--operator", required=True)
    decide.add_argument("--rationale", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--kind", choices=get_args(PostKind))
    listing.add_argument("--status")
    sub.add_parser("readiness").add_argument("post_id")
    sub.add_parser("verify")
    return p


def _run(args: argparse.Namespace) -> int:
    board = MessageBoard.from_config(args.root)
    if args.command == "post":
        text = sys.stdin.read() if args.json == "-" else Path(args.json).read_text(encoding="utf-8")
        print(board.add(Post.model_validate_json(text)).post_id)
    elif args.command == "decide":
        print(board.decide(args.post_id, args.operator, args.action, args.rationale).decision_id)
    elif args.command == "list":
        for post in board.posts.values():
            status = board.status(post.post_id)
            if args.kind in (None, post.kind) and args.status in (None, status):
                print(f"{post.post_id}  {post.kind:<14} {status:<17} {post.author_id}: {post.title}")
        return PASS
    elif args.command == "readiness":
        if args.post_id not in board.posts or board.posts[args.post_id].kind != "shadow_edit":
            raise ValueError(f"not a shadow_edit: {args.post_id!r}")
        ready = board.readiness(args.post_id)
        print(json.dumps(ready, indent=2))
        return {"PASS": PASS, "HOLD": HOLD, "FAIL": FAIL}[ready["status"]]
    else:
        print(f"PASS: {len(board.posts)} posts, {len(board.ledger.read_all())} decisions")
        return PASS
    artifact = args.root / ARTIFACT
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(json.dumps(board.to_studio_artifact(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return PASS


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command in ("post", "decide") and FileHaltLatch(args.root / ".adam_halt").is_halted():
        print("HOLD: .adam_halt kill latch is active", file=sys.stderr)
        return HOLD
    try:
        return _run(args)
    except (StoreIntegrityError, ValueError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return FAIL


if __name__ == "__main__":
    raise SystemExit(main())
