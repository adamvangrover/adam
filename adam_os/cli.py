"""Installed entrypoint shim for `adam-os` CLI."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    cli_path = Path(__file__).resolve().parent.parent / "adam-os" / "cli.py"
    spec = importlib.util.spec_from_file_location("adam_os_umbrella_cli", str(cli_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load umbrella CLI from {cli_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main(argv))
