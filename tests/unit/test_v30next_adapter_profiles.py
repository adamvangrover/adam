"""C1 adapter profile matrix: every loadable profile in config/adapters.yaml binds all nine ports."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.adam.core.adapters.registry import DEFAULT_CONFIG, load_adapters
from src.adam.core.ports import PORTS

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
PROFILES = ("core", "offline", "local", "live")
NETWORK_MODULES = ("socket", "ssl", "http.client", "urllib.request", "requests", "httpx", "aiohttp", "grpc",
                   "nats", "temporalio", "qdrant_client", "redis", "websockets", "rust_ext")


def test_declared_profiles():
    assert CFG["profiles"] == list(PROFILES)
    assert CFG["default_profile"] == "core"


@pytest.mark.parametrize("profile", PROFILES)
def test_profile_resolves_every_port(profile):
    adapters = load_adapters(profile)
    assert set(adapters) == set(PORTS)
    for name, adapter in adapters.items():
        assert isinstance(adapter, PORTS[name]), f"{profile}/{name}"


@pytest.mark.parametrize("profile", PROFILES)
def test_profile_respects_adapter_prefix(profile):
    prefix = CFG["allowed_adapter_prefix"]
    for name, port in CFG["ports"].items():
        assert port[profile]["adapter"].startswith(prefix), f"{profile}/{name}"


def test_offline_and_local_bind_only_local_adapters():
    for profile in ("offline", "local"):
        for name, port in CFG["ports"].items():
            assert port[profile]["adapter"].startswith("src.adam.core.adapters.local:"), f"{profile}/{name}"


def test_offline_writes_nothing():
    assert load_adapters("offline")["AuditSinkPort"].path is None


def test_local_audit_mirrors_to_jsonl(tmp_path):
    sink = load_adapters("local", root=tmp_path)["AuditSinkPort"]
    assert sink.path == tmp_path / "logs" / "adam_audit.jsonl"


def test_live_references_existing_full_stack_sources():
    for name, port in CFG["ports"].items():
        live = port["live"]
        assert live.get("implementation"), name
        if live.get("source"):
            assert (ROOT / live["source"]).is_file(), f"{name}: {live['source']}"


@pytest.mark.parametrize("profile", ("core", "offline"))
def test_profile_imports_no_network_modules(profile):
    """Fresh interpreter so modules imported by other tests cannot mask (or fake) a network import."""
    code = (
        "import json, sys\n"
        "from src.adam.core.adapters.registry import load_adapters\n"
        f"load_adapters({profile!r})\n"
        f"net = {list(NETWORK_MODULES)!r}\n"
        "print(json.dumps(sorted(m for m in net if m in sys.modules)))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
