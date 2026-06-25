"""
Render synthetic JSON records as text-PDFs using reportlab.

All output is selectable text (not scanned images) so pymupdf can extract it
cleanly. OCR is explicitly out of scope — this is by design.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Table,
    TableStyle,
    Paragraph,
    Spacer,
)

logger = logging.getLogger(__name__)


# ── Shared style ───────────────────────────────────────────────────────────────

_STYLES = getSampleStyleSheet()
_HEADER = ParagraphStyle("header", parent=_STYLES["Heading1"], fontSize=14, spaceAfter=6)
_SUBHEADER = ParagraphStyle("sub", parent=_STYLES["Heading2"], fontSize=11, spaceAfter=4)
_NORMAL = _STYLES["Normal"]
_TABLE_HEADER_STYLE = TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2C3E50")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE", (0, 0), (-1, 0), 9),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F3F4")]),
    ("FONTSIZE", (0, 1), (-1, -1), 8),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BDC3C7")),
    ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
])


def _line_items_table(lines: list[dict]) -> Table:
    headers = ["SKU", "Description", "Qty", "Unit Price", "Amount"]
    rows = [headers]
    for li in lines:
        amt = round(li["quantity"] * li["unit_price"], 2)
        rows.append([
            li["sku"],
            li["description"][:40],
            str(li["quantity"]),
            f"${li['unit_price']:.4f}",
            f"${amt:.2f}",
        ])
    total = sum(round(li["quantity"] * li["unit_price"], 2) for li in lines)
    rows.append(["", "", "", "TOTAL", f"${total:.2f}"])
    tbl = Table(rows, colWidths=[0.8*inch, 2.5*inch, 0.6*inch, 0.9*inch, 0.9*inch])
    tbl.setStyle(_TABLE_HEADER_STYLE)
    return tbl


def _render_po(po: dict, out_path: Path) -> None:
    doc = SimpleDocTemplate(str(out_path), pagesize=letter,
                            rightMargin=0.75*inch, leftMargin=0.75*inch,
                            topMargin=1*inch, bottomMargin=1*inch)
    story = [
        Paragraph("PURCHASE ORDER", _HEADER),
        Spacer(1, 0.1*inch),
        Paragraph(f"<b>PO Number:</b> {po['po_number']}", _NORMAL),
        Paragraph(f"<b>Vendor:</b> {po['vendor_name']}", _NORMAL),
        Paragraph(f"<b>Order Date:</b> {po['order_date']}", _NORMAL),
        Paragraph(f"<b>Currency:</b> {po['currency']}", _NORMAL),
        Spacer(1, 0.15*inch),
        Paragraph("Line Items", _SUBHEADER),
        _line_items_table(po["line_items"]),
    ]
    doc.build(story)


def _render_grn(grn: dict, out_path: Path) -> None:
    doc = SimpleDocTemplate(str(out_path), pagesize=letter,
                            rightMargin=0.75*inch, leftMargin=0.75*inch,
                            topMargin=1*inch, bottomMargin=1*inch)
    story = [
        Paragraph("GOODS RECEIPT NOTE", _HEADER),
        Spacer(1, 0.1*inch),
        Paragraph(f"<b>GRN Number:</b> {grn['grn_number']}", _NORMAL),
        Paragraph(f"<b>PO Reference:</b> {grn['po_number']}", _NORMAL),
        Paragraph(f"<b>Vendor:</b> {grn['vendor_name']}", _NORMAL),
        Paragraph(f"<b>Receipt Date:</b> {grn['receipt_date']}", _NORMAL),
        Spacer(1, 0.15*inch),
        Paragraph("Items Received", _SUBHEADER),
        _line_items_table(grn["line_items"]),
    ]
    doc.build(story)


def _render_invoice(inv: dict, out_path: Path) -> None:
    doc = SimpleDocTemplate(str(out_path), pagesize=letter,
                            rightMargin=0.75*inch, leftMargin=0.75*inch,
                            topMargin=1*inch, bottomMargin=1*inch)
    story = [
        Paragraph("INVOICE", _HEADER),
        Spacer(1, 0.1*inch),
        Paragraph(f"<b>Invoice Number:</b> {inv['invoice_number']}", _NORMAL),
        Paragraph(f"<b>Vendor:</b> {inv['vendor_name']}", _NORMAL),
        Paragraph(f"<b>PO Reference:</b> {inv['po_number']}", _NORMAL),
        Paragraph(f"<b>Invoice Date:</b> {inv['invoice_date']}", _NORMAL),
        Paragraph(f"<b>Currency:</b> {inv['currency']}", _NORMAL),
        Spacer(1, 0.15*inch),
        Paragraph("Line Items", _SUBHEADER),
        _line_items_table(inv["line_items"]),
    ]
    doc.build(story)


def render_all(data: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    for po in data["purchase_orders"]:
        _render_po(po, out_dir / f"{po['po_number']}.pdf")
    logger.info("Rendered %d POs", len(data["purchase_orders"]))

    for grn in data["goods_receipts"]:
        _render_grn(grn, out_dir / f"{grn['grn_number']}.pdf")
    logger.info("Rendered %d GRNs", len(data["goods_receipts"]))

    for inv in data["invoices"]:
        _render_invoice(inv, out_dir / f"{inv['invoice_number']}.pdf")
    logger.info("Rendered %d Invoices", len(data["invoices"]))

    total = len(data["purchase_orders"]) + len(data["goods_receipts"]) + len(data["invoices"])
    logger.info("Total PDFs written: %d → %s", total, out_dir)
