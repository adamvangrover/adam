"""Loads port adapters for a profile from ``config/adapters.yaml``."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import yaml

from src.adam.core.ports import PORTS

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = REPO_ROOT / "config" / "adapters.yaml"
_PATH_OPTIONS = ("root", "path", "routing_config", "sources_config")


class AdapterConfigError(RuntimeError):
    """``config/adapters.yaml`` is invalid for the requested profile (Layer 0 FAIL)."""


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    missing = sorted(set(PORTS) - set(cfg.get("ports") or {}))
    if missing:
        raise AdapterConfigError(f"ports without bindings: {missing}")
    return cfg


def _instantiate(spec: str, options: dict[str, Any], prefix: str, root: Path) -> Any:
    module_name, _, attr = spec.partition(":")
    if not module_name.startswith(prefix) or not attr:
        raise AdapterConfigError(f"adapter outside {prefix!r} or malformed: {spec}")
    kwargs = {k: str(root / v) if k in _PATH_OPTIONS and isinstance(v, str) else v for k, v in options.items()}
    return getattr(importlib.import_module(module_name), attr)(**kwargs)


def load_adapters(profile: str | None = None, config_path: Path = DEFAULT_CONFIG,
                  root: Path = REPO_ROOT) -> dict[str, Any]:
    """Return ``{port_name: adapter}`` for ``profile``; every adapter must satisfy its port."""
    cfg = load_config(config_path)
    profile = profile or cfg.get("default_profile", "core")
    prefix = cfg.get("allowed_adapter_prefix", "src.adam.core.adapters.")
    adapters: dict[str, Any] = {}
    for port_name, port in PORTS.items():
        binding = (cfg["ports"][port_name] or {}).get(profile) or {}
        if "adapter" not in binding:
            raise AdapterConfigError(f"{port_name}: profile {profile!r} has no loadable adapter")
        adapter = _instantiate(binding["adapter"], dict(binding.get("options") or {}), prefix, root)
        if not isinstance(adapter, port):
            raise AdapterConfigError(f"{binding['adapter']} does not satisfy {port_name}")
        adapters[port_name] = adapter
    return adapters
