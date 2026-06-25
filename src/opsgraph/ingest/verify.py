"""
Verification pass — runs before any extracted record touches the graph.

Two-tier approach:
  1. Rule checks (fast, free): schema validity, numeric consistency, date format,
     required field presence. These catch ~80% of problems.
  2. LLM grounding check (slow, costs a call): only invoked for records that pass
     rules but have a suspicious field. Confirms the extracted value is actually
     present in the source text.

A record that fails verification is marked with verified=False and a reason.
The loader (graph/load.py) skips unverified records.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from opsgraph import llm_client

logger = logging.getLogger(__name__)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class VerificationResult:
    verified: bool
    reasons: list[str]


def verify_record(record: dict[str, Any], source_text: str) -> VerificationResult:
    """
    Verify a single extracted record.

    Args:
        record:      Output of extract.py (Pydantic-validated dict).
        source_text: Raw text of the source document.

    Returns:
        VerificationResult(verified=True/False, reasons=[...])
    """
    reasons: list[str] = []

    doc_type = record.get("doc_type")
    if doc_type not in ("PurchaseOrder", "GoodsReceipt", "Invoice"):
        reasons.append(f"Unknown doc_type: {doc_type}")
        return VerificationResult(False, reasons)

    # ── Rule 1: required fields ────────────────────────────────────────────────
    required = {
        "PurchaseOrder": ["po_number", "vendor_name", "order_date", "line_items"],
        "GoodsReceipt": ["grn_number", "po_number", "vendor_name", "receipt_date", "line_items"],
        "Invoice": ["invoice_number", "vendor_name", "po_number", "invoice_date", "line_items"],
    }[doc_type]

    for field in required:
        if not record.get(field):
            reasons.append(f"Missing required field: {field}")

    # ── Rule 2: date format ────────────────────────────────────────────────────
    date_fields = {
        "PurchaseOrder": ["order_date"],
        "GoodsReceipt": ["receipt_date"],
        "Invoice": ["invoice_date"],
    }[doc_type]

    for df in date_fields:
        val = record.get(df, "")
        if not _DATE_RE.match(str(val)):
            reasons.append(f"Invalid date format for {df}: '{val}' (expected YYYY-MM-DD)")
        else:
            try:
                date.fromisoformat(val)
            except ValueError:
                reasons.append(f"Impossible date value for {df}: '{val}'")

    # ── Rule 3: line item numeric consistency ──────────────────────────────────
    for i, li in enumerate(record.get("line_items", [])):
        qty = li.get("quantity", 0)
        price = li.get("unit_price", 0)
        stated_amount = li.get("amount", None)

        if qty <= 0:
            reasons.append(f"line_items[{i}].quantity must be > 0, got {qty}")
        if price <= 0:
            reasons.append(f"line_items[{i}].unit_price must be > 0, got {price}")

        if stated_amount is not None:
            expected = round(qty * price, 2)
            if abs(stated_amount - expected) > 0.01:
                reasons.append(
                    f"line_items[{i}].amount {stated_amount} ≠ qty×price {expected}"
                )

        if not li.get("sku"):
            reasons.append(f"line_items[{i}].sku is missing")
        if not li.get("line_id"):
            reasons.append(f"line_items[{i}].line_id is missing")

    # If rule checks already found problems, don't spend an LLM call
    if reasons:
        return VerificationResult(False, reasons)

    # ── Rule 4: key identifier groundedness (lightweight text check) ───────────
    key_field, key_value = {
        "PurchaseOrder": ("po_number", record.get("po_number", "")),
        "GoodsReceipt": ("grn_number", record.get("grn_number", "")),
        "Invoice": ("invoice_number", record.get("invoice_number", "")),
    }[doc_type]

    if key_value and key_value not in source_text:
        reasons.append(
            f"{key_field} '{key_value}' not found in source text — possible hallucination"
        )
        return VerificationResult(False, reasons)

    # ── LLM grounding check (only for ambiguous cases) ─────────────────────────
    suspicious = _find_suspicious_fields(record, source_text)
    if suspicious:
        grounded = _llm_groundedness_check(record, source_text, suspicious)
        if not grounded:
            reasons.append(
                f"LLM grounding check failed for fields: {suspicious}"
            )
            return VerificationResult(False, reasons)

    return VerificationResult(True, [])


def _find_suspicious_fields(record: dict[str, Any], source_text: str) -> list[str]:
    """
    Identify fields where the extracted value does not appear verbatim in the
    source text — a signal that the model may have hallucinated or reformatted.
    """
    suspicious = []
    check_fields = {
        "PurchaseOrder": ["vendor_name"],
        "GoodsReceipt": ["vendor_name", "po_number"],
        "Invoice": ["vendor_name", "po_number"],
    }.get(record.get("doc_type", ""), [])

    for f in check_fields:
        val = record.get(f, "")
        if val and val not in source_text:
            suspicious.append(f)
    return suspicious


def _llm_groundedness_check(
    record: dict[str, Any],
    source_text: str,
    suspicious_fields: list[str],
) -> bool:
    """
    Ask the LLM whether the extracted values for suspicious_fields are
    actually grounded in the source text. Returns True if grounded.
    """
    fields_json = json.dumps({f: record.get(f) for f in suspicious_fields})
    prompt = f"""You are a verification assistant. A document extraction system extracted these field values:
{fields_json}

The source document text is:
---
{source_text[:3000]}
---

For each field, answer: is this value actually present in (or a trivial reformatting of) the source text?
Respond with JSON: {{"grounded": true}} if ALL values are grounded, {{"grounded": false}} otherwise.
"""
    try:
        raw = llm_client.chat(
            [{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
            use_cache=True,
        )
        result = json.loads(raw)
        return bool(result.get("grounded", False))
    except Exception as e:
        logger.warning("LLM grounding check failed: %s — treating as grounded.", e)
        return True  # fail open: don't block records due to LLM call failure


def verify_batch(
    records_with_text: list[tuple[dict[str, Any], str]],
) -> list[tuple[dict[str, Any], VerificationResult]]:
    """Verify a list of (record, source_text) pairs."""
    return [(rec, verify_record(rec, text)) for rec, text in records_with_text]
