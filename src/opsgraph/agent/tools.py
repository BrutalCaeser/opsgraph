"""
LangGraph tool definitions for the OpsGraph agent.

Each tool is a Python callable decorated with @tool. The agent calls them
by name; LangGraph handles the serialization.

Tools:
  vector_search_tool    — semantic search over the graph
  graph_query_tool      — relational query (template or text-to-Cypher)
  three_way_match_tool  — deterministic reconciliation
  get_document_tool     — fetch full node properties by ID
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import tool
from neo4j import GraphDatabase

from opsgraph.retrieve import vector as vec_module
from opsgraph.retrieve import cypher as cypher_module
from opsgraph.retrieve import hybrid as hybrid_module
from opsgraph.reconcile.three_way_match import run_three_way_match

load_dotenv()
logger = logging.getLogger(__name__)


def _driver():
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
    )


@tool
def vector_search_tool(query: str, top_n: int = 5) -> str:
    """
    Semantic search over Vendor, Product, and LineItem nodes.
    Use for simple lookups by name, description, or SKU.
    Returns JSON list of matching nodes with scores.
    """
    driver = _driver()
    try:
        results = vec_module.vector_search(query, driver, top_n=top_n)
        for r in results:
            r.pop("embedding", None)
        return json.dumps(results, default=str)
    finally:
        driver.close()


@tool
def graph_query_tool(question: str, template: str | None = None) -> str:
    """
    Relational graph query. Provide either a template name (preferred) or a
    free-form question for text-to-Cypher generation.

    Available templates (use these when they fit):
      - invoices_without_grn
      - price_mismatches
      - quantity_mismatches
      - billed_before_received
      - duplicate_invoices
      - vendor_po_summary
      - discrepancies_summary

    Returns JSON with rows, cypher, and explanation.
    """
    driver = _driver()
    try:
        if template and template in cypher_module.TEMPLATES:
            rows = cypher_module.run_template(template, driver)
            _, cypher = cypher_module.TEMPLATES[template]
            return json.dumps({"rows": rows, "cypher": cypher.strip(), "error": None}, default=str)
        else:
            result = cypher_module.text_to_cypher(question, driver)
            return json.dumps(result, default=str)
    finally:
        driver.close()


@tool
def three_way_match_tool(po_number: str | None = None) -> str:
    """
    Run deterministic three-way match reconciliation.
    If po_number is provided, reconcile that specific PO only and return full detail.
    If None, reconcile ALL POs and return a summary report to keep the response concise.

    This tool does NOT use an LLM for the matching logic.
    Returns JSON: detail list for a single PO, or a summary dict for all POs.
    """
    driver = _driver()
    try:
        discrepancies = run_three_way_match(driver, po_number=po_number)

        if po_number:
            # Single-PO: return the full list (usually ≤ 5 items)
            return json.dumps(discrepancies, default=str)

        # Full run: summarise to avoid overwhelming the LLM context
        total = len(discrepancies)
        by_type: dict[str, int] = {}
        total_at_risk = 0.0
        for d in discrepancies:
            by_type[d["type"]] = by_type.get(d["type"], 0) + 1
            total_at_risk += d.get("amount_at_risk", 0.0)

        # Top 5 by amount_at_risk for the agent to highlight
        top5 = sorted(
            [d for d in discrepancies if d.get("amount_at_risk", 0) > 0],
            key=lambda d: d["amount_at_risk"],
            reverse=True,
        )[:5]

        summary = {
            "total_discrepancies": total,
            "by_type": by_type,
            "total_amount_at_risk": round(total_at_risk, 2),
            "top_5_by_amount": [
                {
                    "invoice_number": d.get("invoice_number", ""),
                    "type": d["type"],
                    "severity": d["severity"],
                    "amount_at_risk": d.get("amount_at_risk", 0),
                    "detail": d.get("detail", "")[:200],
                }
                for d in top5
            ],
            "note": (
                "All discrepancies have been written to the graph as Discrepancy nodes. "
                "Use graph_query_tool with template='discrepancies_summary' for the full list."
            ),
        }
        return json.dumps(summary, default=str)
    finally:
        driver.close()


@tool
def get_document_tool(doc_type: str, doc_id: str) -> str:
    """
    Fetch full details of a single document node and its line items.

    doc_type: "PurchaseOrder" | "GoodsReceipt" | "Invoice"
    doc_id:   the document's unique identifier (po_number, grn_number, or invoice_number)

    Returns JSON with node properties and connected line items.
    """
    id_prop = {
        "PurchaseOrder": "po_number",
        "GoodsReceipt":  "grn_number",
        "Invoice":       "invoice_number",
    }.get(doc_type)

    if not id_prop:
        return json.dumps({"error": f"Unknown doc_type: {doc_type}"})

    driver = _driver()
    try:
        with driver.session() as session:
            result = session.run(f"""
                MATCH (doc:{doc_type} {{{id_prop}: $doc_id}})
                OPTIONAL MATCH (doc)-[:HAS_LINE]->(li:LineItem)
                RETURN properties(doc) AS doc,
                       collect(properties(li)) AS line_items
            """, doc_id=doc_id).single()

            if not result:
                return json.dumps({"error": f"{doc_type} '{doc_id}' not found"})

            doc = dict(result["doc"])
            doc.pop("embedding", None)
            line_items = [
                {k: v for k, v in li.items() if k != "embedding"}
                for li in result["line_items"]
            ]
            return json.dumps({"doc": doc, "line_items": line_items}, default=str)
    finally:
        driver.close()


ALL_TOOLS = [vector_search_tool, graph_query_tool, three_way_match_tool, get_document_tool]
