"""system3_quant service side of the C5 contract: pinned rulesets only, same engine as core, loopback-only wiring."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.adam.core.adapters.local import JsonLogicKernel
from src.adam.core.adapters.quant import EVALUATE_PATH, QuantServiceError, QuantServiceKernel
from src.adam.core.verify import sha256_file
from src.api.pdil_service import evaluate_request, pinned_ruleset

ROOT = Path(__file__).resolve().parents[2]
PDIL = ROOT / "reports" / "market_mayhem" / "2026-11-25" / "pdil_v30_next.json"
RULESET = {"jsonLogic_version": "pdil_test.v1", "rules": {"lev_ok": {"<=": [{"var": "lev"}, 6.0]},
                                                          "ratio": {"/": [{"var": "a"}, {"var": "b"}]}}}


def _pins(version):
    return RULESET if version == RULESET["jsonLogic_version"] else None


def _req(**over):
    return {"jsonLogic_version": "pdil_test.v1", "rule": "lev_ok", "ruleset": RULESET, "data": {"lev": 5.0}} | over


def _unpinned(rule):
    return _req(rule="r", ruleset={"jsonLogic_version": "pdil_test.v1", "rules": {"r": rule}}, data={"xs": [1, 2]})


def _in_process(url, body, headers, timeout):
    assert url.endswith(EVALUATE_PATH)
    status, reply = evaluate_request(json.loads(body), _pins)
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
    assert evaluate_request(payload, _pins)[0] == status


@pytest.mark.parametrize("rule", [
    {"method": ["", "__getattribute__", ["__class__"]]},
    {"reduce": [{"var": "xs"}, {"cat": [{"var": "accumulator"}, {"var": "accumulator"}]}, "x"]},
    {"<=": [{"var": "lev"}, 600.0]},
])
def test_caller_supplied_rules_are_never_evaluated(rule):
    assert evaluate_request(_unpinned(rule), _pins) == (422, {"detail": "ruleset is not the pinned PDIL ruleset "
                                                                         "for this version"})


def test_rejections_do_not_echo_exception_text():
    status, body = evaluate_request(_req(data={}), _pins)
    assert status == 422 and "lev" not in body["detail"]


def test_manifest_pinned_ruleset_round_trip():
    pdil = json.loads(PDIL.read_text())
    request = {"jsonLogic_version": pdil["jsonLogic_version"], "rule": "snc_grade_from_icr", "ruleset": pdil,
               "data": {"stressed_icr": 1.3}}
    assert evaluate_request(request) == (200, {"jsonLogic_version": pdil["jsonLogic_version"],
                                               "rule": "snc_grade_from_icr", "result": "SUBSTANDARD"})
    tampered = pdil | {"rules": pdil["rules"] | {"snc_grade_from_icr": "PASS_WATCH"}}
    assert evaluate_request(request | {"ruleset": tampered})[0] == 422


def test_pinned_ruleset_fails_closed_on_digest_mismatch(tmp_path):
    (tmp_path / "rules.json").write_text(json.dumps(RULESET))
    manifest = tmp_path / "manifest.json"
    entry = {"path": "rules.json", "sha256": sha256_file(tmp_path / "rules.json")}
    manifest.write_text(json.dumps({"pdil_rulesets": {"pdil_test.v1": entry}}))
    assert pinned_ruleset("pdil_test.v1", manifest, tmp_path) == RULESET
    assert pinned_ruleset("pdil_other.v9", manifest, tmp_path) is None
    (tmp_path / "rules.json").write_text(json.dumps(RULESET | {"rules": {}}))
    assert pinned_ruleset("pdil_test.v1", manifest, tmp_path) is None
    assert pinned_ruleset("pdil_test.v1", tmp_path / "absent.json", tmp_path) is None


def test_service_rejection_fails_closed_in_client():
    kernel = QuantServiceKernel(base_url="http://system3_quant:50051", transport=_in_process)
    with pytest.raises(QuantServiceError):
        kernel.evaluate(RULESET, "lev_ok", {})


def test_compose_runs_quant_app_on_loopback():
    svc = yaml.safe_load((ROOT / "deploy" / "compose.yml").read_text())["services"]["system3_quant"]
    listen = svc["command"][svc["command"].index("--port") + 1]
    assert "src.api.quant_app:app" in svc["command"]
    assert svc["build"]["dockerfile"] == "deploy/Dockerfile.quant"
    dockerfile = (ROOT / svc["build"]["dockerfile"]).read_text()
    assert "uv sync --frozen" in dockerfile and "--extra async-web" in dockerfile
    assert f'"src.api.quant_app:app", "--host", "0.0.0.0", "--port", "{listen}"' in dockerfile
    assert svc["ports"] == [f"127.0.0.1:${{ADAM_QUANT_PORT:-50052}}:{listen}"]
    assert svc["environment"]["ADAM_QUANT_MAX_BODY_BYTES"] == "${ADAM_QUANT_MAX_BODY_BYTES:-1048576}"
    assert f"localhost:{listen}/health" in " ".join(svc["healthcheck"]["test"])
    assert "curl" not in svc["healthcheck"]["test"]


def test_quant_app_imports_no_ingestion_stack():
    pytest.importorskip("fastapi")
    code = ("import sys; import src.api.quant_app; "
            "print(sorted(m for m in ('redis', 'celery', 'src.api.routers.ingest', 'src.orchestration.tasks') "
            "if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_http_routes():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from src.api import quant_app
    from src.api.routers import pdil

    assert not quant_app.app.user_middleware
    assert {r.path for r in quant_app.app.routes} - {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"} \
        == {"/health", EVALUATE_PATH}
    client = TestClient(quant_app.app)
    assert client.get("/health").json() == {"status": "healthy"}
    pdil_rules = json.loads(PDIL.read_text())
    ok = client.post(EVALUATE_PATH, json={"jsonLogic_version": pdil_rules["jsonLogic_version"],
                                          "rule": "snc_grade_from_icr", "ruleset": pdil_rules,
                                          "data": {"stressed_icr": 2.0}})
    assert ok.status_code == 200 and ok.json()["result"] == "PASS_WATCH"
    assert client.post(EVALUATE_PATH, json=_unpinned({"method": ["", "upper"]})).status_code == 422
    assert client.post(EVALUATE_PATH, content=b"{not json").status_code == 400
    assert client.post(EVALUATE_PATH, content=b" " * (pdil.MAX_BODY_BYTES + 1)).status_code == 413
