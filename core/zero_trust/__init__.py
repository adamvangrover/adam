"""Zero-trust ingestion: gateway (STS/mTLS/PROV-O checksum), schema bounds, triangulated feed consensus.

Promoted from the ``afos_v3`` snapshot (see ``archive/snapshots/afos_v3/SNAPSHOT.md``).
"""

from .pdil_bridge import PDILGateDecision, PDILRustUnavailableError, evaluate_pdil_gate

__all__ = ["PDILGateDecision", "PDILRustUnavailableError", "evaluate_pdil_gate"]
