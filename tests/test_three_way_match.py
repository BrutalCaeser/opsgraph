"""
Unit tests for the three-way match engine.

Uses an in-memory Neo4j driver mock via pytest fixtures to avoid requiring
a running database for unit tests.

For integration tests (real Neo4j), use: pytest tests/ -m integration
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from opsgraph.reconcile.three_way_match import (
    _load_po_lines,
    _load_grn_lines,
    _load_invoices_for_po,
)


def _mock_session(run_return_values: dict):
    """Build a mock session where session.run(query) returns predefined data."""
    session = MagicMock()
    def side_effect(query, **kwargs):
        for key, val in run_return_values.items():
            if key in query:
                mock_result = MagicMock()
                mock_result.data.return_value = val
                mock_result.single.return_value = {"n": len(val)} if val else {"n": 0}
                return mock_result
        mock_result = MagicMock()
        mock_result.data.return_value = []
        mock_result.single.return_value = {"n": 0}
        return mock_result
    session.run.side_effect = side_effect
    return session


class TestLoadPoLines:
    def test_returns_sku_keyed_dict(self):
        session = _mock_session({
            "HAS_LINE": [
                {"sku": "SKU-001", "quantity": 100.0, "unit_price": 0.45, "line_id": "PO-001-L1"},
                {"sku": "SKU-002", "quantity": 50.0,  "unit_price": 0.18, "line_id": "PO-001-L2"},
            ]
        })
        result = _load_po_lines(session, "PO-2024-0001")
        assert "SKU-001" in result
        assert result["SKU-001"]["unit_price"] == 0.45

    def test_empty_po(self):
        session = _mock_session({"HAS_LINE": []})
        result = _load_po_lines(session, "PO-NONEXISTENT")
        assert result == {}


class TestLoadGrnLines:
    def test_sums_quantities_across_grns(self):
        session = _mock_session({
            "RECEIPT_FOR": [
                {"sku": "SKU-001", "total_qty": 150.0, "receipt_dates": ["2024-03-01"]},
            ]
        })
        result = _load_grn_lines(session, "PO-2024-0001")
        assert result["SKU-001"]["total_qty"] == 150.0

    def test_no_grn(self):
        session = _mock_session({"RECEIPT_FOR": []})
        result = _load_grn_lines(session, "PO-NO-GRN")
        assert result == {}


class TestDiscrepancyDetection:
    """Integration-style logic tests using mocked DB calls."""

    def test_missing_grn_detected(self):
        """An invoice with no GRN for the PO should be flagged as missing_grn."""
        from unittest.mock import patch, MagicMock
        import opsgraph.reconcile.three_way_match as twm

        # Patch the load functions to simulate missing GRN
        with patch.object(twm, "_load_po_lines", return_value={
                "SKU-001": {"quantity": 100.0, "unit_price": 0.45, "line_id": "PO-001-L1"}
            }), \
            patch.object(twm, "_load_grn_lines", return_value={}), \
            patch.object(twm, "_load_invoices_for_po", return_value=[{
                "invoice_number": "INV-001",
                "invoice_date": "2024-02-01",
                "lines": {"SKU-001": {"quantity": 100.0, "unit_price": 0.45, "amount": 45.0}},
            }]), \
            patch.object(twm, "_write_discrepancy") as mock_write, \
            patch.object(twm, "_next_disc_id", return_value="DISC-0001"):

            session = MagicMock()
            result = twm._match_one_po(session, "PO-2024-0001")

        assert any(d["type"] == "missing_grn" for d in result)

    def test_price_mismatch_detected(self):
        """Invoice unit price higher than PO → price_mismatch."""
        import opsgraph.reconcile.three_way_match as twm

        with patch.object(twm, "_load_po_lines", return_value={
                "SKU-001": {"quantity": 100.0, "unit_price": 0.45, "line_id": "PO-001-L1"}
            }), \
            patch.object(twm, "_load_grn_lines", return_value={
                "SKU-001": {"total_qty": 100.0, "receipt_dates": ["2024-01-20"]}
            }), \
            patch.object(twm, "_load_invoices_for_po", return_value=[{
                "invoice_number": "INV-001",
                "invoice_date": "2024-02-01",
                "lines": {"SKU-001": {"quantity": 100.0, "unit_price": 0.55, "amount": 55.0}},
            }]), \
            patch.object(twm, "_write_discrepancy"), \
            patch.object(twm, "_next_disc_id", return_value="DISC-0001"):

            session = MagicMock()
            result = twm._match_one_po(session, "PO-2024-0001")

        assert any(d["type"] == "price_mismatch" for d in result)
        mismatch = next(d for d in result if d["type"] == "price_mismatch")
        assert mismatch["amount_at_risk"] == pytest.approx(10.0, abs=0.01)

    def test_no_discrepancy_on_clean_match(self):
        """A perfectly matching PO/GRN/Invoice should produce no discrepancies."""
        import opsgraph.reconcile.three_way_match as twm

        with patch.object(twm, "_load_po_lines", return_value={
                "SKU-001": {"quantity": 100.0, "unit_price": 0.45, "line_id": "PO-001-L1"}
            }), \
            patch.object(twm, "_load_grn_lines", return_value={
                "SKU-001": {"total_qty": 100.0, "receipt_dates": ["2024-01-20"]}
            }), \
            patch.object(twm, "_load_invoices_for_po", return_value=[{
                "invoice_number": "INV-001",
                "invoice_date": "2024-02-01",
                "lines": {"SKU-001": {"quantity": 100.0, "unit_price": 0.45, "amount": 45.0}},
            }]), \
            patch.object(twm, "_write_discrepancy"), \
            patch.object(twm, "_next_disc_id", return_value="DISC-0001"):

            session = MagicMock()
            result = twm._match_one_po(session, "PO-2024-0001")

        assert result == []
