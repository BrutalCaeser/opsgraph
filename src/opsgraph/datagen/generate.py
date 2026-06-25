"""
Synthetic dataset generator for OpsGraph.

Produces:
  - ~20 vendors (with intentional name variations for entity-resolution testing)
  - ~60 Purchase Orders
  - ~50 Goods Receipts
  - ~60 Invoices
  - ~170 total documents

Deliberately seeds the following discrepancy types (ground truth recorded in
data/ground_truth.json):
  - price_mismatch
  - quantity_mismatch
  - duplicate_invoice
  - missing_grn
  - billed_before_received

CLI: python -m opsgraph.datagen.generate [--seed N] [--out-dir data/raw]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import dataclass, field, asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ── Data models ────────────────────────────────────────────────────────────────

@dataclass
class Vendor:
    vendor_id: str
    canonical_name: str
    aliases: list[str]  # name variants seeded across documents
    address: str


@dataclass
class Product:
    sku: str
    description: str
    base_unit_price: float
    unit_of_measure: str = "each"


@dataclass
class LineItem:
    line_id: str
    sku: str
    description: str
    quantity: float
    unit_price: float

    @property
    def amount(self) -> float:
        return round(self.quantity * self.unit_price, 2)


@dataclass
class PurchaseOrder:
    po_number: str
    vendor_id: str
    vendor_name: str  # as written in this document (may be an alias)
    order_date: str
    currency: str
    line_items: list[LineItem]


@dataclass
class GoodsReceipt:
    grn_number: str
    po_number: str
    vendor_name: str
    receipt_date: str
    line_items: list[LineItem]


@dataclass
class Invoice:
    invoice_number: str
    vendor_name: str
    po_number: str
    invoice_date: str
    currency: str
    line_items: list[LineItem]
    discrepancy_type: str | None = None  # internal tag; not in the PDF


@dataclass
class GroundTruth:
    discrepancies: list[dict[str, Any]] = field(default_factory=list)
    vendor_identity_map: dict[str, str] = field(default_factory=dict)  # alias → canonical


# ── Synthetic masters ──────────────────────────────────────────────────────────

VENDOR_TEMPLATES = [
    ("Acme Industrial Supplies", ["Acme Corp", "ACME CORPORATION", "Acme Corp.", "Acme Industrial"]),
    ("Bridgewater Components Ltd", ["Bridgewater Components", "BRIDGEWATER COMPONENTS LTD", "Bridgewater Comp."]),
    ("Crestline Electronics", ["Crestline Electronics Inc", "CRESTLINE ELECTRONICS", "Crestline Elec"]),
    ("Delta Fabrications", ["Delta Fab", "DELTA FABRICATIONS", "Delta Fabrications Inc."]),
    ("Eastwood Logistics Group", ["Eastwood Logistics", "EASTWOOD LOGISTICS GROUP", "Eastwood Log."]),
    ("Franklin Precision Parts", ["Franklin Precision", "FRANKLIN PRECISION PARTS", "Franklin Prec. Parts"]),
    ("Greenfield Materials", ["Greenfield Materials Inc", "GREENFIELD MATERIALS", "Greenfield Mat."]),
    ("Harbor Bay Packaging", ["Harbor Bay Pack.", "HARBOR BAY PACKAGING", "Harbor Bay"]),
    ("Ironclad Tools Corp", ["Ironclad Tools", "IRONCLAD TOOLS CORP", "Ironclad"]),
    ("Jasper Valley Textiles", ["Jasper Valley", "JASPER VALLEY TEXTILES", "Jasper V. Textiles"]),
    ("Keystone Hardware Inc", ["Keystone Hardware", "KEYSTONE HARDWARE INC", "Keystone"]),
    ("Lakewood Chemical Supply", ["Lakewood Chemical", "LAKEWOOD CHEMICAL SUPPLY", "Lakewood Chem."]),
    ("Midland Rubber & Plastics", ["Midland Rubber", "MIDLAND RUBBER & PLASTICS", "Midland R&P"]),
    ("Northgate Fasteners", ["Northgate Fast.", "NORTHGATE FASTENERS", "Northgate"]),
    ("Omega Precision Engineering", ["Omega Precision", "OMEGA PRECISION ENGINEERING", "Omega Eng."]),
    ("Pinnacle Safety Systems", ["Pinnacle Safety", "PINNACLE SAFETY SYSTEMS", "Pinnacle"]),
    ("Quantum Sealing Solutions", ["Quantum Sealing", "QUANTUM SEALING SOLUTIONS", "Quantum"]),
    ("Ridgeline Structural Steel", ["Ridgeline Steel", "RIDGELINE STRUCTURAL STEEL", "Ridgeline"]),
    ("Summit Bearing Works", ["Summit Bearings", "SUMMIT BEARING WORKS", "Summit B.W."]),
    ("Titanium Alloy Technologies", ["Titanium Alloy Tech", "TITANIUM ALLOY TECHNOLOGIES", "TiAlloy Tech"]),
]

PRODUCT_CATALOG = [
    ("SKU-001", "M6 Hex Bolt (Stainless Steel, 25mm)", 0.45),
    ("SKU-002", "M6 Hex Nut (Stainless Steel)", 0.18),
    ("SKU-003", "Flat Washer 6mm", 0.08),
    ("SKU-004", "Allen Key Set (10-piece)", 12.50),
    ("SKU-005", "Industrial Safety Gloves (pair)", 8.75),
    ("SKU-006", "High-Visibility Vest", 14.20),
    ("SKU-007", "Steel Toe Cap Insert (pair)", 22.00),
    ("SKU-008", "Cutting Fluid 500ml", 9.60),
    ("SKU-009", "Drill Bit HSS 6mm", 3.15),
    ("SKU-010", "Drill Bit HSS 10mm", 4.20),
    ("SKU-011", "Abrasive Grinding Disc 115mm", 2.80),
    ("SKU-012", "Digital Caliper 150mm", 34.50),
    ("SKU-013", "Cable Tie 200mm (bag of 100)", 5.40),
    ("SKU-014", "Electrical Tape 19mm x 20m", 2.95),
    ("SKU-015", "Solvent Cleaner 1L", 7.80),
    ("SKU-016", "Bearing 6204-2RS", 5.60),
    ("SKU-017", "O-Ring Kit (150-piece)", 18.90),
    ("SKU-018", "Hydraulic Hose 1/4\" × 1m", 14.75),
    ("SKU-019", "Lubricating Grease 400g", 11.30),
    ("SKU-020", "Polycarbonate Sheet 500×500mm", 42.00),
]

ADDRESSES = [
    "1200 Commerce Blvd, Detroit, MI 48201",
    "45 Industrial Park Dr, Columbus, OH 43219",
    "880 Factory Lane, Houston, TX 77001",
    "3300 Supply Chain Ave, Memphis, TN 38103",
    "12 Warehouse Row, Charlotte, NC 28201",
    "600 Distribution Ct, Indianapolis, IN 46201",
    "2200 Trade Park, Phoenix, AZ 85001",
    "99 Logistics Way, Denver, CO 80201",
    "500 Harbor Dr, Baltimore, MD 21201",
    "750 Commerce St, St. Louis, MO 63101",
]


# ── Generator ──────────────────────────────────────────────────────────────────

class DatasetGenerator:
    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.vendors: list[Vendor] = []
        self.products: list[Product] = []
        self.pos: list[PurchaseOrder] = []
        self.grns: list[GoodsReceipt] = []
        self.invoices: list[Invoice] = []
        self.ground_truth = GroundTruth()
        self._disc_counter = 0

    def _disc_id(self) -> str:
        self._disc_counter += 1
        return f"DISC-{self._disc_counter:04d}"

    def _random_date(self, start: date, end: date) -> date:
        delta = (end - start).days
        return start + timedelta(days=self.rng.randint(0, delta))

    def _fmt(self, d: date) -> str:
        return d.isoformat()

    def build(self) -> None:
        self._build_masters()
        self._build_pos()
        self._build_grns_and_invoices()

    def _build_masters(self) -> None:
        for i, (canonical, aliases) in enumerate(VENDOR_TEMPLATES):
            v = Vendor(
                vendor_id=f"VND-{i+1:03d}",
                canonical_name=canonical,
                aliases=aliases,
                address=ADDRESSES[i % len(ADDRESSES)],
            )
            self.vendors.append(v)
            for alias in aliases:
                self.ground_truth.vendor_identity_map[alias] = canonical
            self.ground_truth.vendor_identity_map[canonical] = canonical

        for sku, desc, price in PRODUCT_CATALOG:
            self.products.append(Product(sku=sku, description=desc, base_unit_price=price))

    def _random_line_items(
        self,
        doc_prefix: str,
        n_lines: int,
        price_override: dict[str, float] | None = None,
        qty_override: dict[str, float] | None = None,
    ) -> list[LineItem]:
        items = []
        chosen = self.rng.sample(self.products, n_lines)
        for i, product in enumerate(chosen):
            qty = round(self.rng.uniform(5, 200), 0)
            price = product.base_unit_price
            if price_override and product.sku in price_override:
                price = price_override[product.sku]
            if qty_override and product.sku in qty_override:
                qty = qty_override[product.sku]
            items.append(LineItem(
                line_id=f"{doc_prefix}-L{i+1}",
                sku=product.sku,
                description=product.description,
                quantity=qty,
                unit_price=round(price, 4),
            ))
        return items

    def _build_pos(self) -> None:
        base_date = date(2024, 1, 1)
        end_date = date(2024, 12, 31)
        for i in range(60):
            vendor = self.rng.choice(self.vendors)
            order_date = self._random_date(base_date, end_date)
            n_lines = self.rng.randint(1, 4)
            po_number = f"PO-2024-{i+1:04d}"
            self.pos.append(PurchaseOrder(
                po_number=po_number,
                vendor_id=vendor.vendor_id,
                vendor_name=self.rng.choice(vendor.aliases),
                order_date=self._fmt(order_date),
                currency="USD",
                line_items=self._random_line_items(po_number, n_lines),
            ))

    def _build_grns_and_invoices(self) -> None:
        """
        For each PO, decide what happens:
          - Normal (matched):         GRN + matching Invoice
          - missing_grn:              Invoice only, no GRN  (10% of POs)
          - billed_before_received:   Invoice date < GRN date (5% of POs)
          - price_mismatch:           Invoice has inflated unit price (8% of POs)
          - quantity_mismatch:        Invoice qty > received qty (7% of POs)

        After the loop, inject 3 duplicate invoice pairs.
        """
        grn_counter = 0
        inv_counter = 0

        n = len(self.pos)
        # Pre-assign discrepancy types so totals are predictable
        indices = list(range(n))
        self.rng.shuffle(indices)
        missing_grn_set = set(indices[:6])
        billed_before_set = set(indices[6:9])
        price_mismatch_set = set(indices[9:14])
        qty_mismatch_set = set(indices[14:18])

        for i, po in enumerate(self.pos):
            po_date = date.fromisoformat(po.order_date)

            is_missing_grn = i in missing_grn_set
            is_billed_before = i in billed_before_set
            is_price_mismatch = i in price_mismatch_set
            is_qty_mismatch = i in qty_mismatch_set

            # ── GRN ────────────────────────────────────────────────────────────
            if not is_missing_grn:
                grn_counter += 1
                receipt_date = self._random_date(po_date, po_date + timedelta(days=30))
                grn_number = f"GRN-2024-{grn_counter:04d}"
                grn_lines = [
                    LineItem(
                        line_id=f"{grn_number}-L{j+1}",
                        sku=li.sku,
                        description=li.description,
                        quantity=li.quantity,
                        unit_price=li.unit_price,
                    )
                    for j, li in enumerate(po.line_items)
                ]
                self.grns.append(GoodsReceipt(
                    grn_number=grn_number,
                    po_number=po.po_number,
                    vendor_name=self.rng.choice(
                        next(v for v in self.vendors if v.vendor_id == po.vendor_id).aliases
                    ),
                    receipt_date=self._fmt(receipt_date),
                    line_items=grn_lines,
                ))
            else:
                receipt_date = po_date + timedelta(days=14)  # hypothetical; no GRN created

            # ── Invoice ────────────────────────────────────────────────────────
            inv_counter += 1
            inv_number = f"INV-2024-{inv_counter:04d}"
            vendor = next(v for v in self.vendors if v.vendor_id == po.vendor_id)

            price_overrides: dict[str, float] = {}
            qty_overrides: dict[str, float] = {}
            disc_type = None

            if is_price_mismatch:
                sku = po.line_items[0].sku
                inflated = round(po.line_items[0].unit_price * self.rng.uniform(1.10, 1.25), 4)
                price_overrides[sku] = inflated
                disc_type = "price_mismatch"
                self.ground_truth.discrepancies.append({
                    "discrepancy_id": self._disc_id(),
                    "type": "price_mismatch",
                    "invoice_number": inv_number,
                    "po_number": po.po_number,
                    "sku": sku,
                    "po_unit_price": po.line_items[0].unit_price,
                    "invoice_unit_price": inflated,
                    "severity": "high",
                })
            elif is_qty_mismatch:
                sku = po.line_items[0].sku
                po_qty = po.line_items[0].quantity
                inflated_qty = round(po_qty * self.rng.uniform(1.1, 1.3), 0)
                qty_overrides[sku] = inflated_qty
                disc_type = "quantity_mismatch"
                self.ground_truth.discrepancies.append({
                    "discrepancy_id": self._disc_id(),
                    "type": "quantity_mismatch",
                    "invoice_number": inv_number,
                    "po_number": po.po_number,
                    "sku": sku,
                    "received_qty": po_qty,
                    "invoiced_qty": inflated_qty,
                    "severity": "high",
                })
            elif is_missing_grn:
                disc_type = "missing_grn"
                self.ground_truth.discrepancies.append({
                    "discrepancy_id": self._disc_id(),
                    "type": "missing_grn",
                    "invoice_number": inv_number,
                    "po_number": po.po_number,
                    "severity": "critical",
                })
            elif is_billed_before:
                disc_type = "billed_before_received"

            # Invoice date
            if is_billed_before:
                # bill date before receipt date — the discrepancy
                invoice_date = self._random_date(po_date, receipt_date - timedelta(days=1))
                self.ground_truth.discrepancies.append({
                    "discrepancy_id": self._disc_id(),
                    "type": "billed_before_received",
                    "invoice_number": inv_number,
                    "po_number": po.po_number,
                    "invoice_date": self._fmt(invoice_date),
                    "receipt_date": self._fmt(receipt_date),
                    "severity": "medium",
                })
            else:
                earliest_inv = po_date + timedelta(days=1)
                invoice_date = self._random_date(earliest_inv, po_date + timedelta(days=45))

            inv_lines = self._random_line_items(
                inv_number, len(po.line_items),
                price_override=price_overrides if price_overrides else None,
                qty_override=qty_overrides if qty_overrides else None,
            )
            # Preserve SKUs from PO line items (only price/qty may differ)
            for j, (inv_li, po_li) in enumerate(zip(inv_lines, po.line_items)):
                inv_li.sku = po_li.sku
                inv_li.description = po_li.description
                if not price_overrides.get(po_li.sku):
                    inv_li.unit_price = po_li.unit_price
                if not qty_overrides.get(po_li.sku):
                    inv_li.quantity = po_li.quantity

            self.invoices.append(Invoice(
                invoice_number=inv_number,
                vendor_name=self.rng.choice(vendor.aliases),
                po_number=po.po_number,
                invoice_date=self._fmt(invoice_date),
                currency="USD",
                line_items=inv_lines,
                discrepancy_type=disc_type,
            ))

        # ── Inject 3 duplicate invoice pairs ──────────────────────────────────
        for k in range(3):
            original = self.invoices[self.rng.randint(0, len(self.invoices) - 1)]
            inv_counter += 1
            dup_number = f"INV-2024-{inv_counter:04d}"
            dup = Invoice(
                invoice_number=dup_number,
                vendor_name=original.vendor_name,
                po_number=original.po_number,
                invoice_date=original.invoice_date,
                currency=original.currency,
                line_items=[
                    LineItem(
                        line_id=f"{dup_number}-L{j+1}",
                        sku=li.sku,
                        description=li.description,
                        quantity=li.quantity,
                        unit_price=li.unit_price,
                    )
                    for j, li in enumerate(original.line_items)
                ],
                discrepancy_type="duplicate_invoice",
            )
            self.invoices.append(dup)
            self.ground_truth.discrepancies.append({
                "discrepancy_id": self._disc_id(),
                "type": "duplicate_invoice",
                "invoice_number": dup_number,
                "original_invoice_number": original.invoice_number,
                "vendor_name": original.vendor_name,
                "total_amount": sum(li.amount for li in original.line_items),
                "severity": "critical",
            })

    def to_dicts(self) -> dict[str, Any]:
        return {
            "vendors": [asdict(v) for v in self.vendors],
            "products": [asdict(p) for p in self.products],
            "purchase_orders": [asdict(po) for po in self.pos],
            "goods_receipts": [asdict(grn) for grn in self.grns],
            "invoices": [asdict(inv) for inv in self.invoices],
            "ground_truth": asdict(self.ground_truth),
        }


# ── Entry point ────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    parser = argparse.ArgumentParser(description="Generate OpsGraph synthetic dataset.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    parser.add_argument("--out-dir", default="data/raw", help="Output directory for PDFs")
    parser.add_argument("--json-only", action="store_true", help="Write JSON records only (skip PDFs)")
    args = parser.parse_args(argv)

    logger.info("Generating dataset (seed=%d) …", args.seed)
    gen = DatasetGenerator(seed=args.seed)
    gen.build()
    data = gen.to_dicts()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write ground truth
    gt_path = Path("data/ground_truth.json")
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.write_text(json.dumps(data["ground_truth"], indent=2))
    logger.info("Ground truth → %s", gt_path)

    # Write records JSON (for render_pdf)
    records_path = Path("data/records.json")
    records_path.write_text(json.dumps(data, indent=2))
    logger.info("Records → %s", records_path)

    if not args.json_only:
        from opsgraph.datagen.render_pdf import render_all
        render_all(data, out_dir)

    n_pos = len(data["purchase_orders"])
    n_grns = len(data["goods_receipts"])
    n_inv = len(data["invoices"])
    n_disc = len(data["ground_truth"]["discrepancies"])
    logger.info(
        "Done: %d POs | %d GRNs | %d Invoices | %d discrepancies seeded",
        n_pos, n_grns, n_inv, n_disc,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
