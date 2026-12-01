"""Sprint 0 hexagonal ports and `core` profile adapter bindings (config/adapters.yaml)."""

from pathlib import Path

import pytest
import yaml

from src.adam.core.adapters.registry import AdapterConfigError, DEFAULT_CONFIG, load_adapters
from src.adam.core.ports import PORTS

ROOT = Path(__file__).resolve().parents[2]


def test_nine_ports_defined():
    assert set(PORTS) == {
        "ComputeKernelPort", "MessageBusPort", "WorkflowOrchestratorPort", "VectorContextPort",
        "DataIngestionPort", "ToolRegistryPort", "AuditSinkPort", "HaltLatchPort", "LlmRouterPort",
    }


def test_core_profile_binds_every_port():
    adapters = load_adapters("core")
    assert set(adapters) == set(PORTS)
    for name, adapter in adapters.items():
        assert isinstance(adapter, PORTS[name])


def test_config_refs_and_full_stack_sources_exist():
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    for ref in cfg["config_refs"].values():
        assert (ROOT / ref).is_file(), ref
    for name, binding in cfg["ports"].items():
        source = binding.get("full_stack", {}).get("source")
        if source:
            assert (ROOT / source).is_file(), f"{name}: {source}"
    assert cfg["ports"]["ToolRegistryPort"]["full_stack"]["source"] == "mcp/server.py"
    assert cfg["ports"]["ComputeKernelPort"]["full_stack"]["source"] == "rust/adam_core/src/pdil_gate.rs"


def test_full_stack_profile_is_reference_only():
    with pytest.raises(AdapterConfigError):
        load_adapters("full_stack")


def test_adapter_prefix_enforced(tmp_path):
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    cfg["ports"]["AuditSinkPort"]["core"]["adapter"] = "os:system"
    bad = tmp_path / "adapters.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(AdapterConfigError):
        load_adapters("core", config_path=bad)


def test_kernel_requires_pdil_version():
    kernel = load_adapters("core")["ComputeKernelPort"]
    rules = {"rules": {"r": {">": [{"var": "x"}, 1]}}}
    with pytest.raises(ValueError):
        kernel.evaluate(rules, "r", {"x": 2})
    assert kernel.evaluate({"jsonLogic_version": "t", **rules}, "r", {"x": 2}) is True


def test_halt_latch_env_override(tmp_path, monkeypatch):
    latch = tmp_path / ".adam_halt"
    monkeypatch.setenv("ADAM_HALT_FILE", str(latch))
    port = load_adapters("core")["HaltLatchPort"]
    assert not port.is_halted()
    latch.write_text("maintenance")
    assert port.is_halted() and port.reason() == "maintenance"


def test_ingestion_rejects_escape(tmp_path):
    from src.adam.core.adapters.local import LocalFileDataIngestion

    (tmp_path / "ok.json").write_text('{"a": 1}')
    (tmp_path.parent / "outside.json").write_text("{}")
    ingest = LocalFileDataIngestion(root=tmp_path)
    assert ingest.fetch("ok.json") == {"a": 1}
    with pytest.raises(PermissionError):
        ingest.fetch("../outside.json")


def test_bus_orchestrator_vector_tools_audit():
    a = load_adapters("core")
    seen = []
    a["MessageBusPort"].subscribe("risk", seen.append)
    a["MessageBusPort"].publish("risk", {"x": 1})
    assert seen == [{"x": 1}]
    wf = a["WorkflowOrchestratorPort"]
    wf.register("noop", lambda p: None)
    assert wf.status(wf.start("noop", {})) == "COMPLETED"
    assert wf.status(wf.start("missing", {})) == "UNKNOWN_WORKFLOW"
    vec = a["VectorContextPort"]
    vec.upsert("a", "high yield spread widening")
    vec.upsert("b", "equity rally")
    assert vec.query("high yield spreads", k=1)[0]["id"] == "a"
    tools = a["ToolRegistryPort"]
    assert tools.call("nope", {}, {})["status"] == "error"
    a["AuditSinkPort"].append({"event": "x"})
    assert a["AuditSinkPort"].records == [{"event": "x"}]
