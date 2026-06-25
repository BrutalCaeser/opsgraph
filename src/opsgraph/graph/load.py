"""
Load extracted + verified records into Neo4j.

Steps:
  1. Read all validated JSON files from data/extracted/
  2. Run entity resolution on all vendor names
  3. Upsert nodes (MERGE on unique property)
  4. Upsert edges
  5. Compute and store embeddings on Vendor, Product, LineItem nodes

Uses MERGE (not CREATE) throughout, so load.py is idempotent.

CLI: python -m opsgraph.graph.load
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase, Driver
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from opsgraph.graph.resolve import resolve_vendors
from opsgraph.ingest.verify import verify_record

load_dotenv()
logger = logging.getLogger(__name__)

_EMBED_MODEL: SentenceTransformer | None = None


def _driver() -> Driver:
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
    )


def _embedder() -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)
    return _EMBED_MODEL


# ── Node upserts ───────────────────────────────────────────────────────────────

def _upsert_vendor(session, vendor_id: str, canonical_name: str, alias: str) -> None:
    session.run("""
        MERGE (v:Vendor {vendor_id: $vendor_id})
        ON CREATE SET v.canonical_name = $canonical_name, v.aliases = [$alias]
        ON MATCH SET  v.canonical_name = $canonical_name,
                      v.aliases = CASE WHEN $alias IN v.aliases
                                       THEN v.aliases
                                       ELSE v.aliases + [$alias] END
    """, vendor_id=vendor_id, canonical_name=canonical_name, alias=alias)


def _upsert_po(session, rec: dict, vendor_id: str) -> None:
    session.run("""
        MERGE (po:PurchaseOrder {po_number: $po_number})
        SET po.order_date = $order_date, po.currency = $currency
        WITH po
        MATCH (v:Vendor {vendor_id: $vendor_id})
        MERGE (v)-[:ISSUED]->(po)
    """, po_number=rec["po_number"], order_date=rec["order_date"],
         currency=rec.get("currency", "USD"), vendor_id=vendor_id)


def _upsert_grn(session, rec: dict) -> None:
    # Node only — RECEIPT_FOR wired in the second-pass relationship step
    session.run("""
        MERGE (grn:GoodsReceipt {grn_number: $grn_number})
        SET grn.receipt_date = $receipt_date,
            grn._po_number   = $po_number
    """, grn_number=rec["grn_number"], receipt_date=rec["receipt_date"],
         po_number=rec["po_number"])


def _upsert_invoice(session, rec: dict) -> None:
    # Node only — BILLS wired in the second-pass relationship step
    session.run("""
        MERGE (inv:Invoice {invoice_number: $invoice_number})
        SET inv.invoice_date = $invoice_date,
            inv.currency     = $currency,
            inv._po_number   = $po_number
    """, invoice_number=rec["invoice_number"], invoice_date=rec["invoice_date"],
         currency=rec.get("currency", "USD"), po_number=rec["po_number"])


def _wire_cross_doc_relationships(session) -> None:
    """
    Second pass: create RECEIPT_FOR and BILLS after all nodes exist.
    Uses the staging properties (_po_number) written during the first pass.
    Runs as two bulk Cypher statements — no per-record calls needed.
    """
    # GoodsReceipt → PurchaseOrder
    result = session.run("""
        MATCH (grn:GoodsReceipt) WHERE grn._po_number IS NOT NULL
        MATCH (po:PurchaseOrder {po_number: grn._po_number})
        MERGE (grn)-[:RECEIPT_FOR]->(po)
        REMOVE grn._po_number
        RETURN count(*) AS n
    """)
    n = result.single()["n"]
    logger.info("RECEIPT_FOR wired: %d", n)

    # Invoice → PurchaseOrder
    result = session.run("""
        MATCH (inv:Invoice) WHERE inv._po_number IS NOT NULL
        MATCH (po:PurchaseOrder {po_number: inv._po_number})
        MERGE (inv)-[:BILLS]->(po)
        REMOVE inv._po_number
        RETURN count(*) AS n
    """)
    n = result.single()["n"]
    logger.info("BILLS wired: %d", n)


def _upsert_line_items(session, doc_type: str, doc_id_field: str, rec: dict) -> None:
    doc_id = rec[doc_id_field]
    parent_label = {"PurchaseOrder": "PurchaseOrder",
                    "GoodsReceipt": "GoodsReceipt",
                    "Invoice": "Invoice"}[doc_type]
    parent_prop = {"PurchaseOrder": "po_number",
                   "GoodsReceipt": "grn_number",
                   "Invoice": "invoice_number"}[doc_type]

    for i, li in enumerate(rec.get("line_items", []), 1):
        # Override LLM-extracted line_id with a deterministic canonical key
        # (LLM often emits SKU-prefixed IDs like "SKU-018-L1" which collide
        #  across documents containing the same SKU)
        line_id = f"{doc_id}-L{i}"

        # Upsert Product
        session.run("""
            MERGE (p:Product {sku: $sku})
            ON CREATE SET p.description = $description
        """, sku=li["sku"], description=li["description"])

        # Upsert LineItem
        session.run("""
            MERGE (li:LineItem {line_id: $line_id})
            SET li.quantity = $quantity,
                li.unit_price = $unit_price,
                li.amount = $amount,
                li.sku = $sku,
                li.description = $description
            WITH li
            MATCH (p:Product {sku: $sku})
            MERGE (li)-[:FOR_PRODUCT]->(p)
        """, line_id=line_id, quantity=li["quantity"],
             unit_price=li["unit_price"],
             amount=round(li["quantity"] * li["unit_price"], 2),
             sku=li["sku"], description=li["description"])

        # Connect LineItem to parent document
        session.run(f"""
            MATCH (parent:{parent_label} {{{parent_prop}: $doc_id}})
            MATCH (li:LineItem {{line_id: $line_id}})
            MERGE (parent)-[:HAS_LINE]->(li)
        """, doc_id=doc_id, line_id=line_id)


# ── Embedding pass ─────────────────────────────────────────────────────────────

def _embed_nodes(driver: Driver) -> None:
    model = _embedder()
    with driver.session() as session:
        for label, text_query in [
            ("Vendor",   "MATCH (n:Vendor) WHERE n.embedding IS NULL RETURN elementId(n) AS nid, n.canonical_name AS text"),
            ("Product",  "MATCH (n:Product) WHERE n.embedding IS NULL RETURN elementId(n) AS nid, (n.sku + ' ' + n.description) AS text"),
            ("LineItem", "MATCH (n:LineItem) WHERE n.embedding IS NULL RETURN elementId(n) AS nid, (n.sku + ' ' + n.description + ' qty:' + toString(n.quantity)) AS text"),
        ]:
            rows = session.run(text_query).data()
            if not rows:
                continue
            texts = [r["text"] for r in rows]
            nids = [r["nid"] for r in rows]
            logger.info("Embedding %d %s nodes …", len(texts), label)
            embeddings = model.encode(texts, normalize_embeddings=True,
                                      batch_size=64, show_progress_bar=False)
            for nid, emb in zip(nids, embeddings):
                session.run(
                    "MATCH (n) WHERE elementId(n) = $nid SET n.embedding = $emb",
                    nid=nid, emb=emb.tolist(),
                )
    logger.info("Embeddings written.")


# ── Main load logic ────────────────────────────────────────────────────────────

def load_records(extracted_dir: Path, driver: Driver) -> None:
    files = sorted(extracted_dir.glob("*.json"))
    # Exclude the cache subdirectory's files
    records = []
    for f in files:
        if "_cache" not in str(f):
            try:
                records.append(json.loads(f.read_text()))
            except Exception as e:
                logger.warning("Skipping %s: %s", f.name, e)

    logger.info("Loaded %d extraction records", len(records))

    # Collect all vendor names for entity resolution
    vendor_names = []
    for rec in records:
        vn = rec.get("vendor_name")
        if vn:
            vendor_names.append(vn)

    alias_map = resolve_vendors(vendor_names)

    # Assign deterministic vendor_ids based on canonical name ordering
    canonicals = sorted(set(alias_map.values()))
    canonical_to_id = {c: f"VND-{i+1:03d}" for i, c in enumerate(canonicals)}

    with driver.session() as session:
        # Upsert all canonical vendors
        for canonical, vendor_id in canonical_to_id.items():
            _upsert_vendor(session, vendor_id, canonical, canonical)

        for rec in tqdm(records, desc="Loading records"):
            doc_type = rec.get("doc_type")
            vendor_name = rec.get("vendor_name", "")
            canonical = alias_map.get(vendor_name, vendor_name)
            vendor_id = canonical_to_id.get(canonical, "VND-000")

            # Register alias
            _upsert_vendor(session, vendor_id, canonical, vendor_name)

            if doc_type == "PurchaseOrder":
                _upsert_po(session, rec, vendor_id)
                _upsert_line_items(session, "PurchaseOrder", "po_number", rec)
            elif doc_type == "GoodsReceipt":
                _upsert_grn(session, rec)
                _upsert_line_items(session, "GoodsReceipt", "grn_number", rec)
            elif doc_type == "Invoice":
                _upsert_invoice(session, rec)
                _upsert_line_items(session, "Invoice", "invoice_number", rec)

        # Second pass: wire cross-document relationships now that all nodes exist
        _wire_cross_doc_relationships(session)

    _embed_nodes(driver)
    logger.info("Graph load complete.")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    parser = argparse.ArgumentParser(description="Load extracted records into Neo4j.")
    parser.add_argument("--extracted-dir", default="data/extracted")
    args = parser.parse_args(argv)

    driver = _driver()
    try:
        load_records(Path(args.extracted_dir), driver)
    finally:
        driver.close()


if __name__ == "__main__":
    main(sys.argv[1:])
