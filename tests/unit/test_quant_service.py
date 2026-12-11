"""system3_quant service side of the C5 contract: same engine as core, rejections are non-200, port wiring agrees."""

import json
from pathlib import Path

import pytest
import yaml

from src.adam.core.adapters.local import JsonLogicKernel
from src.adam.core.adapters.quant import EVALUATE_PATH, QuantServiceError, QuantServiceKernel
from src.api.pdil_service import evaluate_request

ROOT = Path(__file__).resolve().parents[2]
RULESET = {"jsonLogic_version": "pdil_test.v1", "rules": {"lev_ok": {"<=": [{"var": "lev"}, 6.0]},
                                                          "ratio": {"/": [{"var": "a"}, {"var": "b"}]}}}


def _req(**over):
    return {"jsonLogic_version": "pdil_test.v1", "rule": "lev_ok", "ruleset": RULESET, "data": {"lev": 5.0}} | over


def _in_process(url, body, headers, timeout):
    assert url.endswith(EVALUATE_PATH)
    status, reply = evaluate_request(json.loads(body))
    return status, json.dumps(reply).encode()


def test_client_and_service_agree_with_core_kernel():
    kernel = QuantServiceKernel(base_url="http://system3_quant:50051", transport=_in_process)
    for lev in (4.0, 6.0, 9.0):
        assert kernel.evaluate(RULESET, "lev_ok", {"lev": lev}) == JsonLogicKernel().evaluate(RULESET, "lev_ok",
                                                                                                 {"lev": lev})


@pytest.mark.parametrize("payload, status", [
    ([1], 400),
    (_req(jsonLogic_version=""), 400),
    (_req(data=None), 400),
    (_req(jsonLogic_version="pdil_other.v9"), 422),
    (_req(rule="missing"), 422),
    (_req(data={}), 422),
    (_req(rule="ratio", data={"a": 1, "b": 0}), 422),
])
def test_bad_requests_are_rejected(payload, status):
    assert evaluate_request(payload)[0] == status


def test_service_rejection_fails_closed_in_client():
    kernel = QuantServiceKernel(base_url="http://system3_quant:50051", transport=_in_process)
    with pytest.raises(QuantServiceError):
        kernel.evaluate(RULESET, "lev_ok", {})


def test_compose_listen_port_matches_mapping_and_healthcheck():
    svc = yaml.safe_load((ROOT / "deploy" / "compose.yml").read_text())["services"]["system3_quant"]
    listen = svc["command"][svc["command"].index("--port") + 1]
    assert svc["ports"] == [f"${{ADAM_QUANT_PORT:-50052}}:{listen}"]
    assert f"localhost:{listen}/health" in " ".join(svc["healthcheck"]["test"])


def test_http_route():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.routers.pdil import router

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    ok = client.post(EVALUATE_PATH, json=_req())
    assert ok.status_code == 200 and ok.json() == {"jsonLogic_version": "pdil_test.v1", "rule": "lev_ok", "result": True}
    assert client.post(EVALUATE_PATH, json=_req(data={})).status_code == 422
