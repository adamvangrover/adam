"""ComputeKernelPort over HTTP to the ``system3_quant`` service (``live`` profile only, never the default).

``deploy/compose.yml`` publishes the service on host port ``${ADAM_QUANT_PORT:-50052}`` (container ``50051``).
Contract: ``POST {base_url}/v1/pdil/evaluate`` with ``{"jsonLogic_version", "rule", "ruleset", "data"}``; the
service answers ``{"jsonLogic_version", "rule", "result"}``. Fails closed: any transport error, non-200 status,
malformed body, version/rule mismatch or non-finite result raises; nothing falls back to another kernel.
No network module is imported until the first ``evaluate`` with the default transport.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Callable, Mapping

Payload = Mapping[str, Any]
Transport = Callable[[str, bytes, Mapping[str, str], float], tuple[int, bytes]]
EVALUATE_PATH = "/v1/pdil/evaluate"


class QuantServiceError(OSError):
    """The quant service could not produce a verifiable result (Layer 0 FAIL; ``adam slice`` exits 4)."""


def _urllib_transport(url: str, body: bytes, headers: Mapping[str, str], timeout: float) -> tuple[int, bytes]:
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme checked in __init__
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def default_base_url() -> str:
    return os.environ.get("ADAM_QUANT_URL") or f"http://127.0.0.1:{os.environ.get('ADAM_QUANT_PORT') or 50052}"


class QuantServiceKernel:
    """ComputeKernelPort: delegates ``evaluate`` to ``system3_quant``; ``transport`` is injectable for tests."""

    def __init__(self, base_url: str | None = None, timeout: float = 10.0, transport: Transport | None = None):
        self.base_url = (base_url or default_base_url()).rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(f"quant base_url must be http(s): {self.base_url!r}")
        self.timeout = float(timeout)
        self._transport = transport or _urllib_transport

    def evaluate(self, ruleset: Payload, rule: str, data: Payload) -> Any:
        version = ruleset.get("jsonLogic_version")
        if not version:
            raise ValueError("PDIL ruleset has no jsonLogic_version")
        if rule not in (ruleset.get("rules") or {}):
            raise KeyError(f"rule not in ruleset {version}: {rule}")
        body = json.dumps({"jsonLogic_version": version, "rule": rule, "ruleset": dict(ruleset), "data": dict(data)},
                          sort_keys=True, allow_nan=False).encode("utf-8")
        headers = {"content-type": "application/json", "accept": "application/json"}
        try:
            status, raw = self._transport(self.base_url + EVALUATE_PATH, body, headers, self.timeout)
        except OSError as exc:  # URLError, timeouts and connection errors are all OSError
            raise QuantServiceError(f"quant service unreachable at {self.base_url}: {exc}") from exc
        if status != 200:
            raise QuantServiceError(f"quant service returned HTTP {status} for {rule}")
        try:
            reply = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise QuantServiceError(f"quant service returned a non-JSON body for {rule}") from exc
        if not isinstance(reply, dict) or "result" not in reply:
            raise QuantServiceError(f"quant service reply for {rule} has no result")
        if reply.get("jsonLogic_version") != version or reply.get("rule") != rule:
            raise QuantServiceError(f"quant service answered {reply.get('jsonLogic_version')}/{reply.get('rule')}, "
                                    f"expected {version}/{rule}")
        result = reply["result"]
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError(f"{rule}: non-finite result {result}")
        return result
