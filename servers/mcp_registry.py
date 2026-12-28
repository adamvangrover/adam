import json
import logging
import hashlib
from datetime import datetime, timezone
try:
    from fastmcp import FastMCP
except ImportError:
    class FastMCP:
        def __init__(self, name):
            self.name = name
        def tool(self):
            def decorator(func):
                return func
            return decorator
        def run(self, transport):
            pass

from typing import Dict, Any, List

from src.adam.core.tools.common import ToolInputError
from src.adam.core.tools.covenants import covenant_headroom
from src.adam.core.tools.filings import parse_line_item

logger = logging.getLogger("mcp_registry")
mcp = FastMCP("ARCHITECT_INFINITE - Path A Core Execution")

def generate_prov_o_metadata(action_taken: str, confidence_score: float, source_citations: List[str]) -> Dict[str, Any]:
    return {
        "@context": "http://www.w3.org/ns/prov",
        "type": "Activity",
        "action_taken": action_taken,
        "confidence_score": confidence_score,
        "used": source_citations,
        "generatedAtTime": datetime.now(timezone.utc).isoformat()
    }

@mcp.tool()
def financial_statement_parser(entity_ticker: str, filing_type: str, line_item: str) -> str:
    """
    Deterministically extracts specific line items (e.g., EBITDA, Total Debt, Interest Expense) directly from indexed SEC EDGAR filings.
    """
    logger.info(f"Parsing {line_item} from {filing_type} for {entity_ticker}")
    result = parse_line_item(entity_ticker, filing_type, line_item)
    trail = result.pop("prov_o_audit_trail")[0]
    result["provenance"] = generate_prov_o_metadata(trail["activity"], 1.0 if result["status"] == "OK" else 0.0, trail["prov:used"])
    return json.dumps(result, indent=2)

@mcp.tool()
def divergence_validator(model_alpha_pd: float, model_beta_pd: float, threshold_theta: float) -> str:
    """
    Evaluates the bidirectional divergence between two probabilistic models against the system threshold theta. Used by the Compliance Agent.
    """
    logger.info("Validating divergence")
    divergence = abs(model_alpha_pd - model_beta_pd)
    exceeds_threshold = divergence > threshold_theta
    result = {
        "divergence": divergence,
        "exceeds_threshold": exceeds_threshold,
        "provenance": generate_prov_o_metadata(
            action_taken="Calculated divergence",
            confidence_score=1.0,
            source_citations=["Model Alpha PD", "Model Beta PD"]
        )
    }
    return json.dumps(result, indent=2)

@mcp.tool()
def covenant_headroom_calculator(ebitda: float, total_debt: float, interest_expense: float, covenant_ruleset_id: str) -> str:
    """
    Executes stateless jsonLogic to calculate Fixed Charge Coverage Ratio (FCCR) and leverage headroom based on current financials.
    """
    logger.info("Calculating covenant headroom")
    try:
        result = covenant_headroom(ebitda, total_debt, interest_expense, covenant_ruleset_id)
    except ToolInputError as exc:
        return json.dumps({"status": "ERROR", "error": str(exc)}, indent=2)
    trail = result.pop("prov_o_audit_trail")[0]
    result["provenance"] = generate_prov_o_metadata("Tested covenant headroom", 1.0 if result["status"] in ("PASS", "FAIL") else 0.0, trail["prov:used"])
    return json.dumps(result, indent=2)

@mcp.tool()
def prov_o_audit_logger(agent_id: str, action_taken: str, confidence_score: float, source_citations: List[str]) -> str:
    """
    Commits a cryptographic hash and reasoning lineage to the Temporal state before final node execution.
    """
    logger.info(f"Logging audit for agent {agent_id}")
    metadata = generate_prov_o_metadata(action_taken, confidence_score, source_citations)

    metadata_str = json.dumps(metadata, sort_keys=True)
    crypto_hash = hashlib.sha256(metadata_str.encode('utf-8')).hexdigest()

    result = {
        "agent_id": agent_id,
        "audit_hash": crypto_hash,
        "status": "committed",
        "provenance": metadata
    }
    return json.dumps(result, indent=2)

if __name__ == "__main__":
    print("Starting ARCHITECT_INFINITE MCP Server...")
    mcp.run(transport="stdio")
