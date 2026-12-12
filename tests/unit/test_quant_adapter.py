"""C5: system3_quant behind ComputeKernelPort — live profile only, stubbed transport, fails closed."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.adam.core import cli
from src.adam.core.adapters import quant
from src.adam.core.adapters.local import JsonLogicKernel
from src.adam.core.adapters.quant import EVALUATE_PATH, QuantServiceError, QuantServiceKernel, default_base_url
from src.adam.core.adapters.registry import DEFAULT_CONFIG, load_adapters
from src.adam.core.ports import ComputeKernelPort

ROOT = Path(__file__).resolve().parents[2]
RULESET = {"jsonLogic_version": "pdil_test.v1", "rules": {"lev_ok": {"<=": [{"var": "lev"}, 6.0]}}}


class Stub:
    """Records requests; answers like system3_quant would by evaluating with the local kernel (or a canned reply)."""

    def __init__(self, reply=None, status=200, error=None):
        self.reply, self.status, self.error, self.calls = reply, status, error, []

    def __call__(self, url, body, headers, timeout):
        self.calls.append((url, json.loads(body), dict(headers), timeout))
        if self.error:
            raise self.error
        if self.reply is not None:
            return self.status, self.reply if isinstance(self.reply, bytes) else json.dumps(self.reply).encode()
        req = json.loads(body)
        result = JsonLogicKernel().evaluate(req["ruleset"], req["rule"], req["data"])
        return self.status, json.dumps({"jsonLogic_version": req["jsonLogic_version"], "rule": req["rule"],
                                        "result": result}).encode()


def _kernel(stub, **kw):
    return QuantServiceKernel(base_url="http://quant.test:50052", transport=stub, **kw)


def test_satisfies_port_and_matches_local_kernel():
    stub = Stub()
    kernel = _kernel(stub, timeout=3)
    assert isinstance(kernel, ComputeKernelPort)
    for lev in (4.0, 6.0, 7.5):
        assert kernel.evaluate(RULESET, "lev_ok", {"lev": lev}) == JsonLogicKernel().evaluate(RULESET, "lev_ok",
                                                                                                 {"lev": lev})
    url, body, headers, timeout = stub.calls[0]
    assert url == "http://quant.test:50052" + EVALUATE_PATH and timeout == 3.0
    assert body == {"jsonLogic_version": "pdil_test.v1", "rule": "lev_ok", "ruleset": RULESET, "data": {"lev": 4.0}}
    assert headers["content-type"] == "application/json"


@pytest.mark.parametrize("ruleset, rule, exc", [
    ({"rules": RULESET["rules"]}, "lev_ok", ValueError),
    (RULESET, "missing_rule", KeyError),
])
def test_invalid_request_never_reaches_the_service(ruleset, rule, exc):
    stub = Stub()
    with pytest.raises(exc):
        _kernel(stub).evaluate(ruleset, rule, {"lev": 1.0})
    assert stub.calls == []


@pytest.mark.parametrize("stub", [
    Stub(error=ConnectionRefusedError(111, "refused")),
    Stub(error=TimeoutError("timed out")),
    Stub(status=503, reply={"detail": "down"}),
    Stub(reply=b"<html>"),
    Stub(reply={"jsonLogic_version": "pdil_test.v1", "rule": "lev_ok"}),
    Stub(reply={"jsonLogic_version": "pdil_other.v9", "rule": "lev_ok", "result": True}),
    Stub(reply={"jsonLogic_version": "pdil_test.v1", "rule": "other", "result": True}),
    Stub(reply=[True]),
], ids=["refused", "timeout", "http_503", "non_json", "no_result", "version_mismatch", "rule_mismatch", "not_object"])
def test_service_failures_fail_closed(stub):
    with pytest.raises(QuantServiceError):
        _kernel(stub).evaluate(RULESET, "lev_ok", {"lev": 1.0})


def test_non_finite_result_rejected():
    stub = Stub(reply=b'{"jsonLogic_version": "pdil_test.v1", "rule": "lev_ok", "result": NaN}')
    with pytest.raises(ValueError):
        _kernel(stub).evaluate(RULESET, "lev_ok", {"lev": 1.0})


def test_non_finite_input_rejected_before_send():
    stub = Stub()
    with pytest.raises(ValueError):
        _kernel(stub).evaluate(RULESET, "lev_ok", {"lev": float("inf")})
    assert stub.calls == []


def test_base_url_follows_compose_host_port(monkeypatch):
    compose = yaml.safe_load((ROOT / "deploy" / "compose.yml").read_text())
    assert compose["services"]["system3_quant"]["ports"] == ["127.0.0.1:${ADAM_QUANT_PORT:-50052}:50051"]
    monkeypatch.delenv("ADAM_QUANT_URL", raising=False)
    monkeypatch.delenv("ADAM_QUANT_PORT", raising=False)
    assert default_base_url() == "http://127.0.0.1:50052"
    monkeypatch.setenv("ADAM_QUANT_PORT", "6000")
    assert QuantServiceKernel(transport=Stub()).base_url == "http://127.0.0.1:6000"
    monkeypatch.setenv("ADAM_QUANT_URL", "http://system3_quant:50051/")
    assert QuantServiceKernel(transport=Stub()).base_url == "http://system3_quant:50051"
    with pytest.raises(ValueError):
        QuantServiceKernel(base_url="file:///etc/passwd")


def test_quant_bound_only_in_live():
    port = yaml.safe_load(DEFAULT_CONFIG.read_text())["ports"]["ComputeKernelPort"]
    assert port["live"]["adapter"] == "src.adam.core.adapters.quant:QuantServiceKernel"
    assert port["live"]["compose_service"] == "system3_quant"
    assert all("quant" not in port[p]["adapter"] for p in ("core", "offline", "local"))
    assert isinstance(load_adapters("live")["ComputeKernelPort"], QuantServiceKernel)


@pytest.mark.parametrize("profile", ["core", "offline", "live"])
def test_loading_never_contacts_or_imports_the_network(profile):
    """Fresh interpreter: core/offline never import the quant adapter; live loads it without urllib/socket."""
    code = (
        "import json, sys\n"
        "from src.adam.core.adapters.registry import load_adapters\n"
        f"kernel = load_adapters({profile!r})['ComputeKernelPort']\n"
        "mods = ['src.adam.core.adapters.quant', 'urllib.request', 'http.client', 'socket']\n"
        "print(json.dumps([type(kernel).__name__, sorted(m for m in mods if m in sys.modules)]))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    name, loaded = json.loads(out.stdout.strip().splitlines()[-1])
    if profile == "live":
        assert name == "QuantServiceKernel" and loaded == ["src.adam.core.adapters.quant"]
    else:
        assert name == "JsonLogicKernel" and loaded == []


def test_live_slice_with_service_down_fails_closed_with_exit_4(monkeypatch, capsys):
    def refused(url, body, headers, timeout):
        raise ConnectionRefusedError(111, "refused")

    monkeypatch.setattr(quant, "_urllib_transport", refused)
    monkeypatch.setattr(cli, "FileHaltLatch", lambda path: type("Clear", (), {"is_halted": lambda self: False})())
    assert cli.main(["slice", "--profile", "live", "--json"]) == 4
    report = json.loads(capsys.readouterr().out)
    assert report["layer0_status"] == "FAIL" and report["error"].startswith("QuantServiceError")
