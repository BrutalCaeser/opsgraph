"""
Schema-guided extraction pipeline.

For each parsed document:
  1. Detect document type (PO / GRN / Invoice) from the text header.
  2. Build a type-specific extraction prompt that embeds the ontology schema.
  3. Call the LLM in JSON mode (cached by file hash).
  4. Parse + Pydantic-validate the response.
  5. On validation failure: retry up to MAX_RETRIES with the validation error
     fed back into the prompt. If still failing, log and skip.
  6. Write validated JSON to data/extracted/<hash>.json.

CLI: python -m opsgraph.ingest.extract [--raw-dir data/raw] [--out-dir data/extracted]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, ValidationError

from opsgraph import llm_client
from opsgraph.llm_client import DailyLimitExhausted
from opsgraph.ingest.parse import parse_directory, ParsedDocument

logger = logging.getLogger(__name__)

MAX_RETRIES = 2


# ── Pydantic models matching the ontology ─────────────────────────────────────

class LineItemModel(BaseModel):
    line_id: str
    sku: str
    description: str
    quantity: float = Field(gt=0)
    unit_price: float = Field(gt=0)
    amount: float | None = None

    @field_validator("amount", mode="before")
    @classmethod
    def compute_amount(cls, v, info):
        qty = info.data.get("quantity")
        price = info.data.get("unit_price")
        if qty is not None and price is not None:
            return round(qty * price, 2)
        return v


class PurchaseOrderExtraction(BaseModel):
    doc_type: Literal["PurchaseOrder"]
    po_number: str
    vendor_name: str
    order_date: str  # YYYY-MM-DD
    currency: str = "USD"
    line_items: list[LineItemModel] = Field(min_length=1)


class GoodsReceiptExtraction(BaseModel):
    doc_type: Literal["GoodsReceipt"]
    grn_number: str
    po_number: str
    vendor_name: str
    receipt_date: str  # YYYY-MM-DD
    line_items: list[LineItemModel] = Field(min_length=1)


class InvoiceExtraction(BaseModel):
    doc_type: Literal["Invoice"]
    invoice_number: str
    vendor_name: str
    po_number: str
    invoice_date: str  # YYYY-MM-DD
    currency: str = "USD"
    line_items: list[LineItemModel] = Field(min_length=1)


ExtractionResult = PurchaseOrderExtraction | GoodsReceiptExtraction | InvoiceExtraction


# ── Document type detection ────────────────────────────────────────────────────

def _detect_doc_type(text: str) -> str | None:
    first_line = text[:200].upper()
    if "PURCHASE ORDER" in first_line:
        return "PurchaseOrder"
    if "GOODS RECEIPT" in first_line or "GRN" in first_line:
        return "GoodsReceipt"
    if "INVOICE" in first_line:
        return "Invoice"
    return None


# ── Extraction prompts ─────────────────────────────────────────────────────────

_SCHEMA_FRAGMENT = """
Ontology nodes you must extract:
- Vendor: { vendor_name (string) }
- PurchaseOrder: { po_number, vendor_name, order_date (YYYY-MM-DD), currency }
- GoodsReceipt: { grn_number, po_number, vendor_name, receipt_date (YYYY-MM-DD) }
- Invoice: { invoice_number, vendor_name, po_number, invoice_date (YYYY-MM-DD), currency }
- LineItem: { line_id, sku, description, quantity (float), unit_price (float) }
  line_id format: <doc_id>-L<n>  e.g. PO-2024-0001-L1

Rules:
- Extract ONLY information present in the document text. Do not invent values.
- vendor_name: copy exactly as written in the document (do not normalize).
- Dates must be YYYY-MM-DD.
- Quantities and prices must be numbers (not strings).
- amount = quantity × unit_price (compute it, do not guess).
"""

_PO_PROMPT = f"""You are an extraction engine for procurement documents.
Extract all fields from the Purchase Order below and return valid JSON.

{_SCHEMA_FRAGMENT}

Return JSON with this exact structure:
{{
  "doc_type": "PurchaseOrder",
  "po_number": "...",
  "vendor_name": "...",
  "order_date": "YYYY-MM-DD",
  "currency": "USD",
  "line_items": [
    {{ "line_id": "...", "sku": "...", "description": "...", "quantity": 0.0, "unit_price": 0.0, "amount": 0.0 }}
  ]
}}
"""

_GRN_PROMPT = f"""You are an extraction engine for procurement documents.
Extract all fields from the Goods Receipt Note below and return valid JSON.

{_SCHEMA_FRAGMENT}

Return JSON with this exact structure:
{{
  "doc_type": "GoodsReceipt",
  "grn_number": "...",
  "po_number": "...",
  "vendor_name": "...",
  "receipt_date": "YYYY-MM-DD",
  "line_items": [
    {{ "line_id": "...", "sku": "...", "description": "...", "quantity": 0.0, "unit_price": 0.0, "amount": 0.0 }}
  ]
}}
"""

_INV_PROMPT = f"""You are an extraction engine for procurement documents.
Extract all fields from the Invoice below and return valid JSON.

{_SCHEMA_FRAGMENT}

Return JSON with this exact structure:
{{
  "doc_type": "Invoice",
  "invoice_number": "...",
  "vendor_name": "...",
  "po_number": "...",
  "invoice_date": "YYYY-MM-DD",
  "currency": "USD",
  "line_items": [
    {{ "line_id": "...", "sku": "...", "description": "...", "quantity": 0.0, "unit_price": 0.0, "amount": 0.0 }}
  ]
}}
"""

_PROMPTS = {
    "PurchaseOrder": _PO_PROMPT,
    "GoodsReceipt": _GRN_PROMPT,
    "Invoice": _INV_PROMPT,
}

_MODELS = {
    "PurchaseOrder": PurchaseOrderExtraction,
    "GoodsReceipt": GoodsReceiptExtraction,
    "Invoice": InvoiceExtraction,
}


# ── Core extraction logic ──────────────────────────────────────────────────────

def extract_document(parsed: ParsedDocument) -> ExtractionResult | None:
    """
    Extract entities from one parsed document.
    Returns a validated Pydantic model, or None if all retries fail.
    """
    doc_type = _detect_doc_type(parsed["text"])
    if doc_type is None:
        logger.warning("Could not detect doc type for %s — skipping.", parsed["path"])
        return None

    system_prompt = _PROMPTS[doc_type]
    model_cls = _MODELS[doc_type]
    last_error: str | None = None

    for attempt in range(MAX_RETRIES + 1):
        user_content = parsed["text"]
        if last_error and attempt > 0:
            user_content = (
                f"Previous extraction attempt failed validation:\n{last_error}\n\n"
                f"Please correct the JSON. Document text:\n{parsed['text']}"
            )

        raw = llm_client.extract(
            document_text=user_content,
            system_prompt=system_prompt,
        )

        try:
            data = json.loads(raw)
            result = model_cls.model_validate(data)
            return result
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = str(e)
            logger.warning(
                "Extraction validation failed (attempt %d/%d) for %s: %s",
                attempt + 1, MAX_RETRIES + 1,
                Path(parsed["path"]).name,
                last_error[:200],
            )

    logger.error("All extraction retries failed for %s — skipping.", parsed["path"])
    return None


# ── Pipeline + persistence ─────────────────────────────────────────────────────

def run_extraction_pipeline(
    raw_dir: Path,
    out_dir: Path,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    parsed_docs = parse_directory(raw_dir)

    results = []
    skipped = 0

    for parsed in parsed_docs:
        out_file = out_dir / f"{parsed['file_hash']}.json"
        if out_file.exists():
            logger.debug("Cache hit (already extracted): %s", Path(parsed["path"]).name)
            results.append(json.loads(out_file.read_text()))
            continue

        try:
            result = extract_document(parsed)
        except DailyLimitExhausted as e:
            logger.error(
                "\n\n⚠️  Daily API limits exhausted — stopping cleanly.\n%s\n"
                "✓  %d docs already extracted and cached.\n"
                "→  Re-run tomorrow; cached docs will be skipped automatically.\n",
                e, len(results),
            )
            break

        if result is None:
            skipped += 1
            continue

        record = result.model_dump()
        record["_source_path"] = parsed["path"]
        record["_file_hash"] = parsed["file_hash"]

        out_file.write_text(json.dumps(record, indent=2))
        results.append(record)

    logger.info(
        "Extraction complete: %d extracted | %d skipped | %d total",
        len(results), skipped, len(parsed_docs),
    )
    return results


# ── Entry point ────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    parser = argparse.ArgumentParser(description="Run OpsGraph extraction pipeline.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/extracted")
    args = parser.parse_args(argv)
    run_extraction_pipeline(Path(args.raw_dir), Path(args.out_dir))


if __name__ == "__main__":
    main(sys.argv[1:])
