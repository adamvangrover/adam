"""Path B additive Phase 1 environment boot and credit-kernel RPC boundary."""

from __future__ import annotations

from .boot import (
    BootAbortError,
    BootContext,
    DEFAULT_RULES_PATH,
    REQUIRED_ARTIFACTS,
    boot_credit_kernel,
    compute_expected_digests,
)
from .contracts import (
    BootManifest,
    CreditKernelRPCRequest,
    CreditKernelRPCResponse,
    ReviewPacket,
)
from .credit_kernel_rpc import CreditKernelRPC, RPCContractError
from .otel_keys import ADAM_ATTRS, GEN_AI_ATTRS
from .prov_logger import ProvLogger
from .sandbox_fs import PathConfinementError, QUARANTINED_PATHS, SandboxFS

__all__ = [
    "ADAM_ATTRS",
    "BootAbortError",
    "BootContext",
    "BootManifest",
    "CreditKernelRPC",
    "CreditKernelRPCRequest",
    "CreditKernelRPCResponse",
    "DEFAULT_RULES_PATH",
    "GEN_AI_ATTRS",
    "PathConfinementError",
    "ProvLogger",
    "QUARANTINED_PATHS",
    "REQUIRED_ARTIFACTS",
    "RPCContractError",
    "ReviewPacket",
    "SandboxFS",
    "boot_credit_kernel",
    "compute_expected_digests",
]
