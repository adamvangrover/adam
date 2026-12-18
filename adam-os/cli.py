"""Thin Path B wrapper re-exporting Path A `adam_os.cli` (Path B -> Path A is permitted)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adam_os.cli import (  # noqa: E402, F401
    EXIT_FAIL,
    EXIT_HOLD,
    EXIT_PASS,
    MANIFEST_PATH,
    SURFACE_DISPATCH,
    build_parser,
    check_kill_latch,
    load_surface_manifest,
    main,
    verify_trusted_manifest,
)

if __name__ == "__main__":
    raise SystemExit(main())
