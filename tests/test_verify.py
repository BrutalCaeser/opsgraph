"""
Tests for the verification pass.
All LLM calls are mocked.
"""

from __future__ import annotations

from unittest.mock import patch
from opsgraph.ingest.verify import verify_record


SAMPLE_PO_TEXT = """PURCHASE ORDER
PO Number: PO-2024-0001
Vendor: Acme Corp
Order Date: 2024-01-15
Currency: USD

Line Items:
SKU-001  M6 Hex Bolt  qty: 100  price: $0.4500  amount: $45.00
"""

SAMPLE_PO_RECORD = {
    "doc_type": "PurchaseOrder",
    "po_number": "PO-2024-0001",
    "vendor_name": "Acme Corp",
    "order_date": "2024-01-15",
    "currency": "USD",
    "line_items": [
        {
            "line_id": "PO-2024-0001-L1",
            "sku": "SKU-001",
            "description": "M6 Hex Bolt",
            "quantity": 100.0,
            "unit_price": 0.45,
            "amount": 45.0,
        }
    ],
}


class TestVerifyRecord:
    def test_valid_po_passes(self):
        result = verify_record(SAMPLE_PO_RECORD, SAMPLE_PO_TEXT)
        assert result.verified is True
        assert result.reasons == []

    def test_missing_po_number_fails(self):
        rec = {**SAMPLE_PO_RECORD, "po_number": ""}
        result = verify_record(rec, SAMPLE_PO_TEXT)
        assert result.verified is False
        assert any("po_number" in r for r in result.reasons)

    def test_invalid_date_format_fails(self):
        rec = {**SAMPLE_PO_RECORD, "order_date": "15-01-2024"}
        result = verify_record(rec, SAMPLE_PO_TEXT)
        assert result.verified is False
        assert any("date" in r.lower() for r in result.reasons)

    def test_amount_mismatch_fails(self):
        rec = dict(SAMPLE_PO_RECORD)
        rec["line_items"] = [{**SAMPLE_PO_RECORD["line_items"][0], "amount": 999.0}]
        result = verify_record(rec, SAMPLE_PO_TEXT)
        assert result.verified is False
        assert any("amount" in r for r in result.reasons)

    def test_zero_quantity_fails(self):
        rec = dict(SAMPLE_PO_RECORD)
        rec["line_items"] = [{**SAMPLE_PO_RECORD["line_items"][0], "quantity": 0.0}]
        result = verify_record(rec, SAMPLE_PO_TEXT)
        assert result.verified is False

    def test_hallucinated_po_number_fails(self):
        rec = {**SAMPLE_PO_RECORD, "po_number": "PO-DOES-NOT-EXIST"}
        result = verify_record(rec, SAMPLE_PO_TEXT)
        assert result.verified is False
        assert any("not found" in r for r in result.reasons)

    def test_unknown_doc_type_fails(self):
        rec = {**SAMPLE_PO_RECORD, "doc_type": "CreditNote"}
        result = verify_record(rec, SAMPLE_PO_TEXT)
        assert result.verified is False
