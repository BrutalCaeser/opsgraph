"""
Query classifier — routes each incoming question to the right pipeline.

Classes:
  - simple_lookup:    Single-fact semantic query (e.g. "What SKU is the M6 bolt?")
                      → vector_search
  - relational:       Multi-hop structural query (e.g. "Which invoices have no GRN?")
                      → graph_query (template or text-to-Cypher)
  - reconciliation:   Discrepancy / match question (e.g. "Run three-way match on PO-0001")
                      → three_way_match tool
  - hybrid:           Query that needs both semantic context and graph traversal
                      → hybrid_search

Classification is done by the LLM with a strict JSON response. The classifier
prompt includes clear examples so the model doesn't need to reason about the
categories — it just needs to pattern-match.
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from opsgraph import llm_client

logger = logging.getLogger(__name__)

QueryClass = Literal["simple_lookup", "relational", "reconciliation", "hybrid"]

_ROUTER_SYSTEM = """You are a query router for a procurement knowledge graph system.

Classify each user query into exactly one of these four categories:

  "simple_lookup"    — Looking up a single entity or fact by name/ID.
                       Use when the question asks about ONE specific node.
                       Examples:
                         "What is vendor Acme's vendor ID?"
                         "Show me the details of invoice INV-2024-0005."
                         "Which SKU is the M6 bolt?"

  "relational"       — Read-only multi-hop structural query answered by traversing
                       the graph. No discrepancy detection engine is triggered.
                       Use when the question asks WHICH documents match a condition.
                       Examples:
                         "Which invoices bill against POs with no goods receipt?"
                         "How many POs does vendor Bridgewater have?"
                         "Show me all invoices dated before their GRN."
                         "Are there any invoices where unit price is higher than PO price?"
                         "Show invoices where invoiced quantity exceeds received quantity."

  "reconciliation"   — Triggers the three-way match engine to detect and record
                       discrepancies. Use when the question asks to RUN a match,
                       detect discrepancies system-wide, OR requests any kind of
                       discrepancy / exception report.
                       Examples:
                         "Run three-way match on PO-2024-0001."
                         "Run full reconciliation."
                         "Show me all discrepancies flagged so far."
                         "Find duplicate invoices."
                         "What discrepancies exist in the system?"
                         "Give me a discrepancy report."
                         "Give me a full discrepancy report."
                         "What exceptions or mismatches have been detected?"
                         "How much money is at risk?"

  "hybrid"           — Requires BOTH semantic search (by description/category)
                       AND graph traversal. Use when the question names a product
                       category rather than a specific SKU or document ID.
                       Examples:
                         "Find invoices related to hydraulic components with price issues."
                         "Which safety equipment orders have billing discrepancies?"

KEY DISTINCTIONS:
  - "Are there price mismatches?" = relational (graph query, no engine triggered)
  - "Run three-way match" = reconciliation (engine triggered, discrepancies written)
  - "Show discrepancies already flagged" = reconciliation (reads existing Discrepancy nodes)

Return JSON: {"class": "<one of the four>", "reason": "<one sentence>"}
"""


def classify_query(question: str) -> tuple[QueryClass, str]:
    """
    Classify a natural-language query.

    Returns:
        (query_class, reason)
    """
    raw = llm_client.chat(
        [
            {"role": "system", "content": _ROUTER_SYSTEM},
            {"role": "user", "content": question},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
        use_cache=True,
    )

    try:
        parsed = json.loads(raw)
        cls = parsed.get("class", "simple_lookup")
        reason = parsed.get("reason", "")
        # Some models prepend/append stray punctuation (e.g., ":relational") — strip it.
        cls = cls.strip().strip('"\':,; ')
        if cls not in ("simple_lookup", "relational", "reconciliation", "hybrid"):
            logger.warning("Router returned unknown class '%s' — defaulting to simple_lookup", cls)
            cls = "simple_lookup"
        return cls, reason  # type: ignore[return-value]
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning("Router parse error: %s — defaulting to simple_lookup", e)
        return "simple_lookup", "fallback"
