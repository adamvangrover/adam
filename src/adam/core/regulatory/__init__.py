"""Deterministic-first regulatory & audit agentic pipeline (99%+ accuracy)."""

from src.adam.core.regulatory.cache import (
    CacheEntry,
    ComplianceIsolatedCache,
    build_composite_cache_key,
)
from src.adam.core.regulatory.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    TriadEvaluationSummary,
    compute_ece,
)
from src.adam.core.regulatory.engine import (
    AUTHORITY_REGISTRY,
    RegulatoryPipeline,
    evaluate_gate,
    hash_golden_source_snapshot,
    load_authority_registry,
    load_policy_config,
    resolve_conflicts,
    verify_citations,
)
from src.adam.core.regulatory.models import (
    AuditRecord,
    CitationRecord,
    ConflictResult,
    GateStatus,
    HITLReviewDecision,
    OTelSpanContext,
    RetrievalEnvelope,
    RetrievedClaim,
    VerificationScores,
    VerifierHandoffPayload,
)
from src.adam.core.regulatory.worm_audit import (
    AzureImmutableBlobBackend,
    LocalJSONLWORMBackend,
    S3ObjectLockBackend,
    WORMAuditLogger,
    WORMStorageBackend,
    build_otel_context,
)

__all__ = [
    "AUTHORITY_REGISTRY",
    "AuditRecord",
    "AzureImmutableBlobBackend",
    "CacheEntry",
    "CitationRecord",
    "ComplianceIsolatedCache",
    "ConflictResult",
    "GateStatus",
    "HITLReviewDecision",
    "IsotonicCalibrator",
    "LocalJSONLWORMBackend",
    "OTelSpanContext",
    "PlattCalibrator",
    "RegulatoryPipeline",
    "RetrievalEnvelope",
    "RetrievedClaim",
    "S3ObjectLockBackend",
    "TriadEvaluationSummary",
    "VerificationScores",
    "VerifierHandoffPayload",
    "WORMAuditLogger",
    "WORMStorageBackend",
    "build_composite_cache_key",
    "build_otel_context",
    "compute_ece",
    "evaluate_gate",
    "hash_golden_source_snapshot",
    "load_authority_registry",
    "load_policy_config",
    "resolve_conflicts",
    "verify_citations",
]
