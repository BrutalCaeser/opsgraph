"""
Tests for the synthetic data generator.
These are pure Python — no external dependencies, no Neo4j, no LLM calls.
"""

from __future__ import annotations

from opsgraph.datagen.generate import DatasetGenerator


class TestDatasetGenerator:
    def setup_method(self):
        self.gen = DatasetGenerator(seed=42)
        self.gen.build()

    def test_vendor_count(self):
        assert len(self.gen.vendors) == 20

    def test_po_count(self):
        assert len(self.gen.pos) == 60

    def test_invoices_at_least_60(self):
        # 60 base + 3 duplicate pairs
        assert len(self.gen.invoices) >= 60

    def test_grns_fewer_than_pos(self):
        # Some POs have missing_grn seeded → fewer GRNs than POs
        assert len(self.gen.grns) < len(self.gen.pos)

    def test_ground_truth_has_discrepancies(self):
        disc = self.gen.ground_truth.discrepancies
        assert len(disc) > 0

    def test_all_discrepancy_types_seeded(self):
        types = {d["type"] for d in self.gen.ground_truth.discrepancies}
        assert "price_mismatch" in types
        assert "quantity_mismatch" in types
        assert "missing_grn" in types
        assert "duplicate_invoice" in types
        assert "billed_before_received" in types

    def test_reproducible_with_same_seed(self):
        gen2 = DatasetGenerator(seed=42)
        gen2.build()
        assert len(gen2.pos) == len(self.gen.pos)
        assert gen2.pos[0].po_number == self.gen.pos[0].po_number

    def test_different_seed_gives_different_data(self):
        gen2 = DatasetGenerator(seed=999)
        gen2.build()
        # Same structure, different assignments
        assert gen2.pos[0].vendor_id != self.gen.pos[0].vendor_id or \
               gen2.pos[0].order_date != self.gen.pos[0].order_date

    def test_vendor_identity_map_populated(self):
        vmap = self.gen.ground_truth.vendor_identity_map
        assert len(vmap) > 0
        # Every canonical name maps to itself
        for vendor in self.gen.vendors:
            assert vmap[vendor.canonical_name] == vendor.canonical_name

    def test_line_items_have_positive_amounts(self):
        for po in self.gen.pos:
            for li in po.line_items:
                assert li.amount > 0
                assert li.quantity > 0
                assert li.unit_price > 0
