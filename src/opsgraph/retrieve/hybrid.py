"""
Hybrid retrieval: fuse vector search results with graph (Cypher) results.

Strategy:
  - Run vector search and graph query in parallel (or sequentially if simple).
  - Deduplicate by node identity (unique property like invoice_number or line_id).
  - Merge scores: vector rerank score + presence in graph results → combined rank.
  - Return a unified result list with provenance (which pipeline contributed).

This module is called by the agent router when a query is classified as
'hybrid' — meaning it has both a semantic and a relational component.
"""

from __future__ import annotations

import logging
from typing import Any

from neo4j import Driver

from opsgraph.retrieve.vector import vector_search
from opsgraph.retrieve.cypher import text_to_cypher

logger = logging.getLogger(__name__)


def _identity_key(node: dict) -> str:
    """Stable key for deduplication across pipelines."""
    for prop in ("invoice_number", "po_number", "grn_number", "line_id", "vendor_id", "sku"):
        if prop in node:
            return f"{prop}:{node[prop]}"
    return str(sorted(node.items()))


def hybrid_search(
    query: str,
    driver: Driver,
    top_n: int = 8,
) -> dict[str, Any]:
    """
    Run both vector search and text-to-Cypher, merge results.

    Returns:
        {
          "results": [merged node dicts with _provenance],
          "vector_results": [...raw...],
          "cypher_result": {...raw...},
        }
    """
    # Vector path
    vec_results = vector_search(query, driver, top_k=20, top_n=top_n)

    # Graph path
    cypher_result = text_to_cypher(query, driver)
    graph_rows = cypher_result.get("rows", [])

    # Index vector results by identity key
    merged: dict[str, dict[str, Any]] = {}
    for node in vec_results:
        key = _identity_key(node)
        merged[key] = {**node, "_provenance": ["vector"]}

    # Merge in graph rows
    for row in graph_rows:
        key = _identity_key(row)
        if key in merged:
            merged[key]["_provenance"].append("graph")
            merged[key]["_graph_row"] = row
        else:
            merged[key] = {**row, "_provenance": ["graph"], "_rerank_score": 0.0}

    # Sort: items from both pipelines first, then by rerank score
    items = list(merged.values())
    items.sort(
        key=lambda x: (len(x["_provenance"]), x.get("_rerank_score", 0.0)),
        reverse=True,
    )

    return {
        "results": items[:top_n],
        "vector_results": vec_results,
        "cypher_result": cypher_result,
    }
