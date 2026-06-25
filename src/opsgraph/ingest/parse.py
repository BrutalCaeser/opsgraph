"""
PDF → text extraction via pymupdf (fitz).

Designed for text-PDFs only (no OCR). Each page's text is joined with newlines.
Returns a dict with the raw text and some basic metadata (page count, file hash).
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TypedDict

import fitz  # pymupdf

logger = logging.getLogger(__name__)


class ParsedDocument(TypedDict):
    path: str
    file_hash: str
    page_count: int
    text: str


def parse_pdf(path: Path) -> ParsedDocument:
    """Extract text from a text-PDF. Raises ValueError if the file is empty or unreadable."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    raw_bytes = path.read_bytes()
    file_hash = hashlib.sha256(raw_bytes).hexdigest()

    doc = fitz.open(str(path))
    pages = [page.get_text("text") for page in doc]
    doc.close()

    text = "\n".join(pages).strip()
    if not text:
        raise ValueError(f"No extractable text in {path.name}. Is this a scanned PDF?")

    return ParsedDocument(
        path=str(path),
        file_hash=file_hash,
        page_count=len(pages),
        text=text,
    )


def parse_directory(directory: Path) -> list[ParsedDocument]:
    """Parse all PDFs in a directory, sorted by filename."""
    directory = Path(directory)
    pdfs = sorted(directory.glob("*.pdf"))
    if not pdfs:
        logger.warning("No PDFs found in %s", directory)
        return []

    results = []
    for pdf in pdfs:
        try:
            results.append(parse_pdf(pdf))
        except Exception as exc:
            logger.error("Failed to parse %s: %s", pdf.name, exc)
    logger.info("Parsed %d / %d PDFs from %s", len(results), len(pdfs), directory)
    return results
