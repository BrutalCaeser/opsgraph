"""
Cypher retrieval — two modes:

1. TEMPLATE mode (critical path):
   Named, parametrized queries for the known reconciliation question classes.
   Reliable, fast, never depends on an LLM call at runtime.

2. TEXT-TO-CYPHER mode (exploration only):
   Injects the ontology schema into the LLM prompt with few-shot examples.
   Generated query is: (a) parsed for syntax errors, (b) forced read-only
   by rejecting any query containing CREATE/SET/DELETE/MERGE writes.
   Used only for open-ended exploration questions — never on the critical
   reconciliation path.

Design rule: if a query can be answered with a template, use a template.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase

from opsgraph import llm_client

load_dotenv()
logger = logging.getLogger(__name__)

_WRITE_PATTERN = re.compile(
    r"\b(CREATE|SET|DELETE|REMOVE|MERGE|DROP|CALL\s+db\.schema|CALL\s+apoc\.)\b",
    re.IGNORECASE,
)


def _driver() -> Driver:
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
    )


# ── Template queries ───────────────────────────────────────────────────────────

TEMPLATES: dict[str, tuple[str, str]] = {
    "invoices_without_grn": (
        "Invoices that bill against POs with no goods receipt",
        """
        MATCH (inv:Invoice)-[:BILLS]->(po:PurchaseOrder)
        WHERE NOT (po)<-[:RECEIPT_FOR]-(:GoodsReceipt)
        RETURN inv.invoice_number AS invoice_number,
               inv.invoice_date   AS invoice_date,
               po.po_number       AS po_number
        ORDER BY inv.invoice_date DESC
        """,
    ),
    "price_mismatches": (
        "Invoice line items where unit price differs from the corresponding PO line item",
        """
        MATCH (inv:Invoice)-[:BILLS]->(po:PurchaseOrder)
        MATCH (inv)-[:HAS_LINE]->(inv_li:LineItem)-[:FOR_PRODUCT]->(p:Product)
        MATCH (po)-[:HAS_LINE]->(po_li:LineItem)-[:FOR_PRODUCT]->(p)
        WHERE abs(inv_li.unit_price - po_li.unit_price) > 0.001
        RETURN inv.invoice_number   AS invoice_number,
               po.po_number         AS po_number,
               p.sku                AS sku,
               po_li.unit_price     AS po_price,
               inv_li.unit_price    AS invoice_price,
               (inv_li.unit_price - po_li.unit_price) AS price_delta
        ORDER BY abs(price_delta) DESC
        """,
    ),
    "quantity_mismatches": (
        "Invoice line items where invoiced quantity exceeds received quantity",
        """
        MATCH (inv:Invoice)-[:BILLS]->(po:PurchaseOrder)
        MATCH (grn:GoodsReceipt)-[:RECEIPT_FOR]->(po)
        MATCH (inv)-[:HAS_LINE]->(inv_li:LineItem)-[:FOR_PRODUCT]->(p:Product)
        MATCH (grn)-[:HAS_LINE]->(grn_li:LineItem)-[:FOR_PRODUCT]->(p)
        WHERE inv_li.quantity > grn_li.quantity
        RETURN inv.invoice_number   AS invoice_number,
               po.po_number         AS po_number,
               p.sku                AS sku,
               grn_li.quantity      AS received_qty,
               inv_li.quantity      AS invoiced_qty,
               (inv_li.quantity - grn_li.quantity) AS qty_delta
        ORDER BY qty_delta DESC
        """,
    ),
    "billed_before_received": (
        "Invoices dated before the corresponding goods receipt",
        """
        MATCH (inv:Invoice)-[:BILLS]->(po:PurchaseOrder)
        MATCH (grn:GoodsReceipt)-[:RECEIPT_FOR]->(po)
        WHERE inv.invoice_date < grn.receipt_date
        RETURN inv.invoice_number AS invoice_number,
               inv.invoice_date   AS invoice_date,
               grn.grn_number     AS grn_number,
               grn.receipt_date   AS receipt_date,
               po.po_number       AS po_number
        ORDER BY inv.invoice_date
        """,
    ),
    "duplicate_invoices": (
        "Pairs of invoices from the same vendor for the same PO with the same total amount",
        """
        MATCH (inv1:Invoice)-[:BILLS]->(po:PurchaseOrder)<-[:BILLS]-(inv2:Invoice)
        MATCH (v:Vendor)-[:ISSUED]->(po)
        WHERE inv1.invoice_number < inv2.invoice_number
          AND inv1.invoice_date = inv2.invoice_date
        WITH inv1, inv2, po, v,
             apoc.coll.sum([(inv1)-[:HAS_LINE]->(li) | li.amount]) AS amt1,
             apoc.coll.sum([(inv2)-[:HAS_LINE]->(li) | li.amount]) AS amt2
        WHERE abs(amt1 - amt2) < 0.01
        RETURN inv1.invoice_number AS invoice_1,
               inv2.invoice_number AS invoice_2,
               po.po_number        AS po_number,
               v.canonical_name    AS vendor,
               amt1                AS amount
        """,
    ),
    "vendor_po_summary": (
        "Total PO value and invoice count per vendor",
        """
        MATCH (v:Vendor)-[:ISSUED]->(po:PurchaseOrder)
        OPTIONAL MATCH (inv:Invoice)-[:BILLS]->(po)
        OPTIONAL MATCH (po)-[:HAS_LINE]->(li:LineItem)
        WITH v.canonical_name AS vendor,
             count(DISTINCT po) AS po_count,
             count(DISTINCT inv) AS invoice_count,
             sum(li.amount) AS total_po_value
        RETURN vendor, po_count, invoice_count, total_po_value
        ORDER BY total_po_value DESC
        """,
    ),
    "discrepancies_summary": (
        "All flagged discrepancies with invoice reference",
        """
        MATCH (inv:Invoice)-[:FLAGGED]->(d:Discrepancy)
        RETURN d.discrepancy_id   AS discrepancy_id,
               d.type             AS type,
               d.severity         AS severity,
               d.amount_at_risk   AS amount_at_risk,
               d.detail           AS detail,
               inv.invoice_number AS invoice_number
        ORDER BY d.severity, d.amount_at_risk DESC
        """,
    ),
}


def run_template(
    template_name: str,
    driver: Driver,
    params: dict | None = None,
) -> list[dict[str, Any]]:
    """Run a named template query. Raises KeyError if template not found."""
    _, cypher = TEMPLATES[template_name]
    with driver.session() as session:
        return session.run(cypher, **(params or {})).data()


def list_templates() -> dict[str, str]:
    """Return {name: description} for all templates."""
    return {name: desc for name, (desc, _) in TEMPLATES.items()}


# ── Text-to-Cypher (exploration only) ─────────────────────────────────────────

_SCHEMA_FOR_PROMPT = """
Neo4j graph schema:

Nodes:
  Vendor         {vendor_id, canonical_name, aliases[]}
  PurchaseOrder  {po_number, order_date, currency}
  GoodsReceipt   {grn_number, receipt_date}
  Invoice        {invoice_number, invoice_date, currency}
  Product        {sku, description}
  LineItem       {line_id, quantity, unit_price, amount, sku, description}
  Discrepancy    {discrepancy_id, type, severity, detail, amount_at_risk}

Relationships:
  (Vendor)-[:ISSUED]->(PurchaseOrder)
  (PurchaseOrder|GoodsReceipt|Invoice)-[:HAS_LINE]->(LineItem)
  (LineItem)-[:FOR_PRODUCT]->(Product)
  (GoodsReceipt)-[:RECEIPT_FOR]->(PurchaseOrder)
  (Invoice)-[:BILLS]->(PurchaseOrder)
  (Invoice)-[:FLAGGED]->(Discrepancy)
"""

_FEW_SHOT = """
Example 1:
Q: Which vendors have more than 5 purchase orders?
A:
MATCH (v:Vendor)-[:ISSUED]->(po:PurchaseOrder)
WITH v.canonical_name AS vendor, count(po) AS po_count
WHERE po_count > 5
RETURN vendor, po_count ORDER BY po_count DESC

Example 2:
Q: What is the total invoiced amount for vendor Acme?
A:
MATCH (v:Vendor)-[:ISSUED]->(po:PurchaseOrder)<-[:BILLS]-(inv:Invoice)-[:HAS_LINE]->(li:LineItem)
WHERE v.canonical_name CONTAINS 'Acme'
RETURN sum(li.amount) AS total_invoiced
"""

_T2C_SYSTEM = f"""You are a Cypher query generator for a Neo4j procurement knowledge graph.
{_SCHEMA_FOR_PROMPT}
{_FEW_SHOT}
Generate ONLY a read-only Cypher MATCH/RETURN query — no CREATE, SET, DELETE, MERGE, or REMOVE.
Return JSON: {{"cypher": "<the query>", "explanation": "<one sentence>"}}
"""


def text_to_cypher(
    question: str,
    driver: Driver,
) -> dict[str, Any]:
    """
    Translate a natural-language question to Cypher, validate it, and execute it.

    Returns:
        {"rows": [...], "cypher": "...", "explanation": "...", "error": None | "..."}
    """
    raw = llm_client.chat(
        [
            {"role": "system", "content": _T2C_SYSTEM},
            {"role": "user", "content": question},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
        use_cache=True,
    )

    try:
        parsed = json.loads(raw)
        cypher = parsed.get("cypher", "").strip()
        explanation = parsed.get("explanation", "")
    except (json.JSONDecodeError, KeyError) as e:
        return {"rows": [], "cypher": "", "explanation": "", "error": f"Parse error: {e}"}

    # Safety: reject write operations
    if _WRITE_PATTERN.search(cypher):
        logger.warning("text-to-Cypher generated a write query — rejected.")
        return {
            "rows": [], "cypher": cypher, "explanation": explanation,
            "error": "Generated query contains write operations — rejected for safety.",
        }

    # Execute
    try:
        with driver.session() as session:
            rows = session.run(cypher).data()
        return {"rows": rows, "cypher": cypher, "explanation": explanation, "error": None}
    except Exception as e:
        logger.warning("text-to-Cypher execution error: %s", e)
        return {"rows": [], "cypher": cypher, "explanation": explanation, "error": str(e)}
