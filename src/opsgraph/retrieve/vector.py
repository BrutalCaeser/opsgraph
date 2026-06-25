"""
Vector search over Neo4j native vector indexes.

Steps:
  1. Embed the query with nomic-embed-text-v1.5 (same model used at load time).
  2. Run approximate nearest-neighbor search across the three indexed labels
     (Vendor, Product, LineItem) using Neo4j's db.index.vector.queryNodes.
  3. Rerank the top-k candidates with a cross-encoder (ms-marco-MiniLM-L-6-v2).
  4. Return top-n reranked results with node properties and scores.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv()
logger = logging.getLogger(__name__)

_EMBED_MODEL: SentenceTransformer | None = None
_RERANK_MODEL: CrossEncoder | None = None

VECTOR_INDEXES = {
    "Vendor":   "vec_vendor_embedding",
    "Product":  "vec_product_embedding",
    "LineItem": "vec_lineitem_embedding",
}


def _embedder() -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(
            "nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True
        )
    return _EMBED_MODEL


def _reranker() -> CrossEncoder:
    global _RERANK_MODEL
    if _RERANK_MODEL is None:
        logger.info("Loading reranker (ms-marco-MiniLM-L-6-v2) …")
        _RERANK_MODEL = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _RERANK_MODEL


def _neo4j_driver() -> Driver:
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
    )


def _node_to_text(node: dict) -> str:
    """Convert a node dict to a short string for the reranker."""
    label = node.get("_label", "")
    if label == "Vendor":
        return f"Vendor: {node.get('canonical_name', '')}"
    if label == "Product":
        return f"Product {node.get('sku', '')}: {node.get('description', '')}"
    if label == "LineItem":
        return (
            f"LineItem {node.get('line_id', '')} — SKU {node.get('sku', '')} "
            f"qty={node.get('quantity', '')} price={node.get('unit_price', '')}"
        )
    return str(node)


def vector_search(
    query: str,
    driver: Driver,
    top_k: int = 20,
    top_n: int = 5,
    labels: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Embed query, ANN search in Neo4j, rerank, return top_n.

    Args:
        query:   Natural-language query string.
        driver:  Neo4j driver instance.
        top_k:   Candidates to retrieve per label before reranking.
        top_n:   Final results to return after reranking.
        labels:  Which node labels to search. None = all three.

    Returns:
        List of dicts: node properties + _label + _vector_score + _rerank_score.
    """
    search_labels = labels or list(VECTOR_INDEXES.keys())
    emb = _embedder().encode(query, normalize_embeddings=True).tolist()

    candidates: list[dict[str, Any]] = []
    with driver.session() as session:
        for label in search_labels:
            idx = VECTOR_INDEXES.get(label)
            if not idx:
                continue
            rows = session.run(
                f"""
                CALL db.index.vector.queryNodes($idx, $top_k, $emb)
                YIELD node, score
                RETURN properties(node) AS props, score
                """,
                idx=idx, top_k=top_k, emb=emb,
            ).data()
            for row in rows:
                node = row["props"]
                node["_label"] = label
                node["_vector_score"] = row["score"]
                node.pop("embedding", None)  # don't carry the embedding vector into results
                candidates.append(node)

    if not candidates:
        return []

    # Rerank
    texts = [_node_to_text(n) for n in candidates]
    pairs = [(query, t) for t in texts]
    scores = _reranker().predict(pairs, show_progress_bar=False)

    for node, score in zip(candidates, scores):
        node["_rerank_score"] = float(score)

    candidates.sort(key=lambda n: n["_rerank_score"], reverse=True)
    return candidates[:top_n]
