"""Centralized OpenTelemetry GenAI and ADAM provenance attribute constants."""

from __future__ import annotations

from typing import Final

# OpenTelemetry GenAI semantic convention keys
GEN_AI_OPERATION_NAME: Final[str] = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME: Final[str] = "gen_ai.provider.name"
GEN_AI_AGENT_NAME: Final[str] = "gen_ai.agent.name"
GEN_AI_TOOL_NAME: Final[str] = "gen_ai.tool.name"
GEN_AI_CONVERSATION_ID: Final[str] = "gen_ai.conversation.id"

# ADAM OS provenance & governance keys
ADAM_RUN_ID: Final[str] = "adam.run.id"
ADAM_BOOT_SHA256: Final[str] = "adam.boot.sha256"
ADAM_GIT_COMMIT_SHA: Final[str] = "adam.git.commit_sha"
ADAM_JSONLOGIC_VERSION: Final[str] = "adam.jsonlogic.version"
ADAM_EGRESS_MODE: Final[str] = "adam.egress.mode"
ADAM_HALT_LATCH_CLEAR: Final[str] = "adam.halt_latch.clear"
ADAM_ALLOWED_ROOT: Final[str] = "adam.sandbox.allowed_root"
ADAM_PATH_BOUNDARY: Final[str] = "adam.path.boundary"
ADAM_PROV_O_EVENT_ID: Final[str] = "adam.prov_o.event_id"
ADAM_MATERIALITY_TIER: Final[str] = "adam.materiality.tier"
ADAM_LAYER0_VERDICT: Final[str] = "adam.layer0.verdict"
ADAM_BOOT_STAGE: Final[str] = "adam.boot.stage"
ADAM_BOOT_STATUS: Final[str] = "adam.boot.status"
ADAM_LIVE_WRITES_ENABLED: Final[str] = "adam.rpc.live_writes_enabled"

GEN_AI_ATTRS: Final[frozenset[str]] = frozenset(
    {
        GEN_AI_OPERATION_NAME,
        GEN_AI_PROVIDER_NAME,
        GEN_AI_AGENT_NAME,
        GEN_AI_TOOL_NAME,
        GEN_AI_CONVERSATION_ID,
    }
)

ADAM_ATTRS: Final[frozenset[str]] = frozenset(
    {
        ADAM_RUN_ID,
        ADAM_BOOT_SHA256,
        ADAM_GIT_COMMIT_SHA,
        ADAM_JSONLOGIC_VERSION,
        ADAM_EGRESS_MODE,
        ADAM_HALT_LATCH_CLEAR,
        ADAM_ALLOWED_ROOT,
        ADAM_PATH_BOUNDARY,
        ADAM_PROV_O_EVENT_ID,
        ADAM_MATERIALITY_TIER,
        ADAM_LAYER0_VERDICT,
        ADAM_BOOT_STAGE,
        ADAM_BOOT_STATUS,
        ADAM_LIVE_WRITES_ENABLED,
    }
)
