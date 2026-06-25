"""
Deterministic three-way match engine.

This is PURE PYTHON — no LLM calls. The agent orchestrates and explains;
this module does the arithmetic and the matching.

For each PO:
  1. Load the PO line items.
  2. Load all GRN line items RECEIPT_FOR that PO.
  3. Load all Invoice line items BILLS that PO.
  4. Apply the five discrepancy rules (see below).
  5. Write Discrepancy nodes to Neo4j (idempotent — re-runs do not duplicate).
  6. Return a list of discrepancy dicts for the audit trail.

Discrepancy types:
  price_mismatch        invoice unit_price ≠ PO unit_price (same SKU)
  quantity_mismatch     invoice quantity > total GRN received quantity (same SKU)
  duplicate_invoice     two invoices for same PO, same SKU total, same date
  missing_grn           invoice exists, no GRN for the PO
  billed_before_received invoice_date < GRN receipt_date

Idempotency:
  Each Discrepancy node is identified by a content-derived SHA-1 key:
    DISC-{sha1(inv_number|type|sku)[:8].upper()}
  MERGE on this key means re-running the match never creates duplicate nodes;
  it only refreshes `detected_at` and other properties on the existing node.
  A full run first clears all Discrepancy nodes for the scope being run so that
  discrepancies that have been resolved are not left as stale ghost flags.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from typing import Any

from neo4j import Driver

logger = logging.getLogger(__name__)


# ── ID generation ──────────────────────────────────────────────────────────────

def _stable_disc_id(inv_number: str, disc_type: str, sku: str = "") -> str:
    """
    Deterministic, content-derived Discrepancy ID.

    The key is `{inv_number}|{disc_type}|{sku}` — unique for every
    (invoice × type × SKU) combination.  The same inputs always produce the
    same ID, so MERGE truly idempotent: re-running the engine updates existing
    nodes rather than creating duplicates.

    Format: DISC-{8 hex chars}  e.g. DISC-A3F8C921
    """
    raw = f"{inv_number}|{disc_type}|{sku}"
    short = hashlib.sha1(raw.encode()).hexdigest()[:8].upper()
    return f"DISC-{short}"


# ── Graph write helpers ────────────────────────────────────────────────────────

def _write_discrepancy(
    session,
    inv_number: str,
    disc: dict[str, Any],
    sku: str = "",
) -> None:
    """
    Upsert a Discrepancy node and wire the FLAGGED relationship.

    Uses MERGE on the content-derived ID so repeated runs are safe.
    `sku` is used only for ID generation (price_mismatch / quantity_mismatch);
    it is not stored as a separate property (it is already embedded in `detail`).
    """
    did = _stable_disc_id(inv_number, disc["type"], sku)
    disc["discrepancy_id"] = did
    disc["detected_at"] = datetime.utcnow().isoformat()
    disc["invoice_number"] = inv_number  # needed by the eval harness

    session.run(
        """
        MERGE (d:Discrepancy {discrepancy_id: $discrepancy_id})
        SET d.type           = $type,
            d.severity       = $severity,
            d.detail         = $detail,
            d.detected_at    = $detected_at,
            d.amount_at_risk = $amount_at_risk
        WITH d
        MATCH (inv:Invoice {invoice_number: $inv_number})
        MERGE (inv)-[:FLAGGED]->(d)
        """,
        **disc,
        inv_number=inv_number,
    )


def _clear_discrepancies(session, po_number: str | None = None) -> int:
    """
    Delete Discrepancy nodes (and their FLAGGED edges) before a fresh run.

    If `po_number` is provided, only clears discrepancies for invoices that
    bill that specific PO (used for single-PO re-runs so other POs are untouched).
    If `po_number` is None, clears every Discrepancy node in the graph.

    Returns the count of deleted nodes.
    """
    if po_number:
        result = session.run(
            "MATCH (inv:Invoice)-[:BILLS]->(po:PurchaseOrder {po_number: $po_number}) "
            "MATCH (inv)-[:FLAGGED]->(d:Discrepancy) "
            "RETURN count(d) AS n",
            po_number=po_number,
        ).single()
        n = result["n"] if result else 0
        session.run(
            "MATCH (inv:Invoice)-[:BILLS]->(po:PurchaseOrder {po_number: $po_number}) "
            "MATCH (inv)-[:FLAGGED]->(d:Discrepancy) "
            "DETACH DELETE d",
            po_number=po_number,
        )
    else:
        result = session.run("MATCH (d:Discrepancy) RETURN count(d) AS n").single()
        n = result["n"] if result else 0
        session.run("MATCH (d:Discrepancy) DETACH DELETE d")

    if n:
        logger.info("Cleared %d stale Discrepancy node(s) before fresh run.", n)
    return n


# ── Data loaders ───────────────────────────────────────────────────────────────

def _load_po_lines(session, po_number: str) -> dict[str, dict]:
    """Returns {sku: {quantity, unit_price, line_id}}"""
    rows = session.run(
        """
        MATCH (po:PurchaseOrder {po_number: $po_number})-[:HAS_LINE]->(li:LineItem)
        RETURN li.sku AS sku, li.quantity AS quantity, li.unit_price AS unit_price,
               li.line_id AS line_id
        """,
        po_number=po_number,
    ).data()
    return {r["sku"]: r for r in rows}


def _load_grn_lines(session, po_number: str) -> dict[str, dict]:
    """
    Sum quantities across all GRNs for this PO, by SKU.
    Returns {sku: {total_qty, receipt_dates[]}}
    """
    rows = session.run(
        """
        MATCH (grn:GoodsReceipt)-[:RECEIPT_FOR]->(po:PurchaseOrder {po_number: $po_number})
        MATCH (grn)-[:HAS_LINE]->(li:LineItem)
        RETURN li.sku AS sku, sum(li.quantity) AS total_qty,
               collect(grn.receipt_date) AS receipt_dates
        """,
        po_number=po_number,
    ).data()
    return {
        r["sku"]: {"total_qty": r["total_qty"], "receipt_dates": r["receipt_dates"]}
        for r in rows
    }


def _load_invoices_for_po(session, po_number: str) -> list[dict]:
    """Returns list of invoices with their line items."""
    rows = session.run(
        """
        MATCH (inv:Invoice)-[:BILLS]->(po:PurchaseOrder {po_number: $po_number})
        MATCH (inv)-[:HAS_LINE]->(li:LineItem)
        RETURN inv.invoice_number AS invoice_number,
               inv.invoice_date   AS invoice_date,
               li.sku             AS sku,
               li.quantity        AS quantity,
               li.unit_price      AS unit_price,
               li.amount          AS amount
        """,
        po_number=po_number,
    ).data()

    by_invoice: dict[str, dict] = {}
    for r in rows:
        inv_num = r["invoice_number"]
        if inv_num not in by_invoice:
            by_invoice[inv_num] = {
                "invoice_number": inv_num,
                "invoice_date": r["invoice_date"],
                "lines": {},
            }
        by_invoice[inv_num]["lines"][r["sku"]] = {
            "quantity": r["quantity"],
            "unit_price": r["unit_price"],
            "amount": r["amount"],
        }
    return list(by_invoice.values())


# ── Matching logic ─────────────────────────────────────────────────────────────

def _match_one_po(session, po_number: str) -> list[dict[str, Any]]:
    """Run three-way match for a single PO. Returns list of discrepancy dicts."""
    found: list[dict[str, Any]] = []

    po_lines = _load_po_lines(session, po_number)
    if not po_lines:
        return found

    grn_lines = _load_grn_lines(session, po_number)
    invoices = _load_invoices_for_po(session, po_number)

    if not invoices:
        return found

    # ── Rule: missing GRN ─────────────────────────────────────────────────────
    # Flag all invoices as missing_grn, but do NOT return early — duplicate
    # invoice detection still runs below (a PO can have both missing GRN AND
    # a duplicate invoice submitted against it).
    if not grn_lines:
        for inv in invoices:
            total = sum(li["amount"] for li in inv["lines"].values())
            disc = {
                "type": "missing_grn",
                "severity": "critical",
                "detail": (
                    f"Invoice {inv['invoice_number']} bills PO {po_number} "
                    f"but no GRN found."
                ),
                "amount_at_risk": round(total, 2),
            }
            _write_discrepancy(session, inv["invoice_number"], disc, sku="")
            found.append(disc)
        # Fall through to duplicate_invoice check

    for inv in invoices:
        if not grn_lines:
            continue  # skip GRN-dependent rules when no GRN exists

        inv_num = inv["invoice_number"]
        inv_date = inv["invoice_date"]

        # ── Rule: billed before received ──────────────────────────────────────
        all_receipt_dates = []
        for grn_data in grn_lines.values():
            all_receipt_dates.extend(grn_data["receipt_dates"])

        if all_receipt_dates:
            earliest_receipt = min(all_receipt_dates)
            if inv_date < earliest_receipt:
                disc = {
                    "type": "billed_before_received",
                    "severity": "medium",
                    "detail": (
                        f"Invoice {inv_num} dated {inv_date} is before "
                        f"earliest GRN receipt {earliest_receipt} for PO {po_number}."
                    ),
                    "amount_at_risk": 0.0,
                }
                _write_discrepancy(session, inv_num, disc, sku="")
                found.append(disc)

        for sku, inv_li in inv["lines"].items():
            po_li = po_lines.get(sku)
            grn_data = grn_lines.get(sku)

            # ── Rule: price mismatch ───────────────────────────────────────────
            if po_li and abs(inv_li["unit_price"] - po_li["unit_price"]) > 0.001:
                delta = inv_li["unit_price"] - po_li["unit_price"]
                amount_at_risk = round(abs(delta) * inv_li["quantity"], 2)
                disc = {
                    "type": "price_mismatch",
                    "severity": "high",
                    "detail": (
                        f"Invoice {inv_num} SKU {sku}: unit_price "
                        f"${inv_li['unit_price']:.4f} vs PO {po_number} "
                        f"${po_li['unit_price']:.4f} (delta ${delta:+.4f}/unit)."
                    ),
                    "amount_at_risk": amount_at_risk,
                }
                _write_discrepancy(session, inv_num, disc, sku=sku)
                found.append(disc)

            # ── Rule: quantity mismatch ────────────────────────────────────────
            if grn_data:
                total_received = grn_data["total_qty"]
                if inv_li["quantity"] > total_received + 0.001:
                    over_qty = inv_li["quantity"] - total_received
                    unit_price = inv_li["unit_price"]
                    amount_at_risk = round(over_qty * unit_price, 2)
                    disc = {
                        "type": "quantity_mismatch",
                        "severity": "high",
                        "detail": (
                            f"Invoice {inv_num} SKU {sku}: invoiced "
                            f"{inv_li['quantity']} units but only {total_received} "
                            f"received. Over-billed by {over_qty} units "
                            f"(${amount_at_risk})."
                        ),
                        "amount_at_risk": amount_at_risk,
                    }
                    _write_discrepancy(session, inv_num, disc, sku=sku)
                    found.append(disc)

    # ── Rule: duplicate invoices ───────────────────────────────────────────────
    # Group by (invoice_date, total_amount); flag the later invoice in each group.
    invoice_totals: dict[str, tuple[float, list[str]]] = {}
    for inv in invoices:
        total = round(sum(li["amount"] for li in inv["lines"].values()), 2)
        key = f"{inv['invoice_date']}:{total}"
        if key not in invoice_totals:
            invoice_totals[key] = (total, [])
        invoice_totals[key][1].append(inv["invoice_number"])

    for _, (total, inv_numbers) in invoice_totals.items():
        if len(inv_numbers) > 1:
            duplicate = inv_numbers[-1]  # flag the later one
            disc = {
                "type": "duplicate_invoice",
                "severity": "critical",
                "detail": (
                    f"Invoice {duplicate} appears to duplicate {inv_numbers[0]} "
                    f"(same PO, same date, same amount ${total})."
                ),
                "amount_at_risk": total,
            }
            _write_discrepancy(session, duplicate, disc, sku="")
            found.append(disc)

    return found


# ── Public interface ───────────────────────────────────────────────────────────

def run_three_way_match(
    driver: Driver,
    po_number: str | None = None,
) -> list[dict[str, Any]]:
    """
    Run three-way match on one or all POs.

    Idempotency guarantee:
      Before writing results, existing Discrepancy nodes for the scope are
      deleted.  Combined with content-derived IDs, this means:
        - Re-running a full match always produces exactly one Discrepancy node
          per detected issue — no accumulation of duplicates across sessions.
        - A single-PO re-run only clears discrepancies for that PO's invoices,
          leaving the rest of the graph untouched.

    Args:
        driver:    Neo4j driver.
        po_number: If provided, reconcile only this PO. If None, reconcile all.

    Returns:
        List of discrepancy dicts (also written to the graph as Discrepancy nodes).
    """
    all_discrepancies: list[dict[str, Any]] = []

    with driver.session() as session:
        # ── Idempotency: clear stale nodes for the scope being run ─────────────
        _clear_discrepancies(session, po_number=po_number)

        if po_number:
            po_numbers = [po_number]
        else:
            rows = session.run(
                "MATCH (po:PurchaseOrder) RETURN po.po_number AS n"
            ).data()
            po_numbers = [r["n"] for r in rows]

        logger.info("Running three-way match on %d PO(s) …", len(po_numbers))
        for pn in po_numbers:
            try:
                discs = _match_one_po(session, pn)
                all_discrepancies.extend(discs)
            except Exception as e:
                logger.error("Three-way match failed for %s: %s", pn, e)

    logger.info(
        "Three-way match complete: %d discrepancy event(s) across %d PO(s).",
        len(all_discrepancies),
        len(po_numbers),
    )
    return all_discrepancies
