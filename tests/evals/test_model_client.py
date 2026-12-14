import asyncio

import pytest

from evals.runner import model_client as mc
from evals.runner.model_client import MultiFamilyModelClient, ProviderConfig, estimate_cost_usd
from tests.evals.conftest import provider


def _patch_routes(monkeypatch):
    calls = []
    for name in ("_call_openai_compat", "_call_openai_responses", "_call_anthropic", "_call_gemini"):
        async def fake(self, cfg, *a, _n=name):
            calls.append(_n)
            return '{"ok": true}', {"input": 10, "cached": 0, "output": 5}
        monkeypatch.setattr(MultiFamilyModelClient, name, fake)
    return calls


def test_endpoint_env_routes_openai_family_to_chat_completions(monkeypatch, test_registry):
    calls = _patch_routes(monkeypatch)
    monkeypatch.setenv("ADAM_TEST_VPC_ENDPOINT", "http://vpc.internal/v1")
    monkeypatch.setenv("ADAM_TEST_OPENAI_KEY", "k")
    client = MultiFamilyModelClient(test_registry, dry_run=False)
    vpc = asyncio.run(client.invoke("oa-vpc", [{"role": "user", "content": "hi"}]))
    hosted = asyncio.run(client.invoke("oa-hosted", [{"role": "user", "content": "hi"}]))
    assert calls == ["_call_openai_compat", "_call_openai_responses"]
    assert (vpc.route, vpc.family, hosted.route) == ("openai_compat", "openai", "openai_responses")


def test_missing_credentials_falls_back_to_dry_run(monkeypatch, test_registry):
    calls = _patch_routes(monkeypatch)
    monkeypatch.delenv("ADAM_TEST_ANTHROPIC_KEY", raising=False)
    resp = asyncio.run(MultiFamilyModelClient(test_registry).invoke("an-model", [{"role": "user", "content": "x"}]))
    assert resp.dry_run and resp.route == "dry_run" and calls == []


def test_cross_family_verifier_rules(test_registry):
    client = MultiFamilyModelClient(test_registry)
    client.assert_cross_family_verifier("oa-hosted", "an-model")
    with pytest.raises(ValueError, match="same-family"):
        client.assert_cross_family_verifier("oa-hosted", "oa-vpc")
    with pytest.raises(ValueError, match="deterministic-only"):
        client.assert_cross_family_verifier("oa-hosted", "none")
    client.assert_cross_family_verifier("oa-hosted", "none", deterministic_only=True)


@pytest.mark.parametrize("field,value", [("api_key_env", "sk-live-abc123"), ("endpoint_env", "https://x/v1"),
                                         ("verifier_exclude_family", "google")])
def test_provider_config_rejects_raw_secrets_and_bad_exclusion(field, value):
    with pytest.raises(ValueError):
        ProviderConfig(**provider("p", "openai", **{field: value}))


def test_batch_mode_discount_and_confined_paths():
    cfg = ProviderConfig(**provider("p", "openai"))
    assert estimate_cost_usd(cfg, 1_000_000, 0, 1_000_000) == pytest.approx(5.0)
    assert estimate_cost_usd(cfg, 1_000_000, 0, 1_000_000, batch_mode=True) == pytest.approx(2.5)
    with pytest.raises(ValueError, match="escapes"):
        mc._resolve_confined_path("../outside.yaml")
    with pytest.raises(ValueError, match="escapes"):
        mc.load_registry("/etc/passwd")


def test_live_requests_priced_at_list_rate_with_batch_projection(monkeypatch, test_registry):
    _patch_routes(monkeypatch)
    monkeypatch.setenv("ADAM_TEST_OPENAI_KEY", "k")
    resp = asyncio.run(MultiFamilyModelClient(test_registry, dry_run=False).invoke(
        "oa-hosted", [{"role": "user", "content": "hi"}]))
    cfg = test_registry.get("oa-hosted")
    assert resp.cost_usd == estimate_cost_usd(cfg, 10, 0, 5) and resp.usage_source == "provider"
    assert resp.projected_batch_cost_usd == pytest.approx(resp.cost_usd * (1 - cfg.batch_discount_pct / 100))


def test_live_reply_without_usage_is_estimated_not_free(monkeypatch, test_registry):
    async def no_usage(self, cfg, *a):
        return '{"ok": true}', {"input": 0, "cached": 0, "output": 0}
    monkeypatch.setattr(MultiFamilyModelClient, "_call_openai_responses", no_usage)
    monkeypatch.setenv("ADAM_TEST_OPENAI_KEY", "k")
    resp = asyncio.run(MultiFamilyModelClient(test_registry, dry_run=False).invoke(
        "oa-hosted", [{"role": "user", "content": "hello there"}]))
    assert resp.usage_source == "estimated" and resp.cost_usd > 0 and resp.projected_batch_cost_usd > 0
