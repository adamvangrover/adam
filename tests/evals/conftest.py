import hashlib
import shutil
import uuid
from pathlib import Path

import pytest

from evals.runner.model_client import REPO_ROOT, ModelRegistry


def provider(alias, family, **kw):
    base = dict(alias=alias, family=family, tier="test", api_model_id=f"{alias}-id", api_key_env=None,
                endpoint_env=None, max_wall_clock_sec=60, context_window_tokens=128000, usd_per_1m_in=1.0,
                usd_per_1m_cached_in=0.1, usd_per_1m_out=4.0, batch_discount_pct=50.0, license_class="proprietary",
                license_name="test", verifier_exclude_family=family)
    return {**base, **kw}


TEST_PROVIDERS = [
    provider("oa-hosted", "openai", api_key_env="ADAM_TEST_OPENAI_KEY"),
    provider("oa-vpc", "openai", endpoint_env="ADAM_TEST_VPC_ENDPOINT", license_class="open_permissive",
             mnpi_vpc_eligible=True),
    provider("an-model", "anthropic", api_key_env="ADAM_TEST_ANTHROPIC_KEY"),
    provider("go-model", "google", api_key_env="ADAM_TEST_GOOGLE_KEY"),
    provider("an-persistent", "anthropic", api_key_env="ADAM_TEST_ANTHROPIC_KEY", persistent_allowed=True),
]


@pytest.fixture
def test_registry() -> ModelRegistry:
    return ModelRegistry.model_validate({"registry_version": "test", "providers": TEST_PROVIDERS})


@pytest.fixture
def repo_tmp():
    """Scratch dir inside the repo (benchmark paths are confined to REPO_ROOT)."""
    path = REPO_ROOT / "evals" / "runs" / f"pytest-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
