"""
Apply the ontology to Neo4j: create uniqueness constraints and the vector index.

Idempotent — safe to run multiple times. Uses CREATE CONSTRAINT IF NOT EXISTS
and CREATE VECTOR INDEX ... IF NOT EXISTS (Neo4j 5.x syntax).

CLI: python -m opsgraph.graph.schema
"""

from __future__ import annotations

import logging
import os
import sys

from dotenv import load_dotenv
from neo4j import GraphDatabase, Driver

load_dotenv()
logger = logging.getLogger(__name__)

VECTOR_INDEX_NAME = "opsgraph_embeddings"
EMBEDDING_DIMS = 768  # nomic-embed-text-v1.5


def _driver() -> Driver:
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
    )


CONSTRAINTS = [
    ("Vendor",        "vendor_id",       "vendor_unique_id"),
    ("PurchaseOrder", "po_number",        "po_unique_number"),
    ("GoodsReceipt",  "grn_number",       "grn_unique_number"),
    ("Invoice",       "invoice_number",   "invoice_unique_number"),
    ("Product",       "sku",              "product_unique_sku"),
    ("LineItem",      "line_id",          "lineitem_unique_id"),
    ("Discrepancy",   "discrepancy_id",   "discrepancy_unique_id"),
]

VECTOR_INDEXED_LABELS = [
    ("Vendor",   "embedding"),
    ("Product",  "embedding"),
    ("LineItem", "embedding"),
]


def apply_schema(driver: Driver) -> None:
    with driver.session() as session:
        # ── Uniqueness constraints ─────────────────────────────────────────────
        for label, prop, name in CONSTRAINTS:
            cypher = (
                f"CREATE CONSTRAINT {name} IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
            )
            session.run(cypher)
            logger.info("Constraint: %s", name)

        # ── Vector index ───────────────────────────────────────────────────────
        # Neo4j 5.11+ supports multi-label vector indexes, but we keep it simple:
        # one index per label/property pair, queried independently and fused in hybrid.py.
        for label, prop in VECTOR_INDEXED_LABELS:
            idx_name = f"vec_{label.lower()}_{prop}"
            cypher = f"""
            CREATE VECTOR INDEX {idx_name} IF NOT EXISTS
            FOR (n:{label}) ON (n.{prop})
            OPTIONS {{
              indexConfig: {{
                `vector.dimensions`: {EMBEDDING_DIMS},
                `vector.similarity_function`: 'cosine'
              }}
            }}
            """
            session.run(cypher)
            logger.info("Vector index: %s", idx_name)

    logger.info("Schema applied successfully.")


def drop_all_data(driver: Driver) -> None:
    """Wipe all nodes and relationships. Use only during development rebuilds."""
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    logger.warning("All data dropped from Neo4j.")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    driver = _driver()
    try:
        apply_schema(driver)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
