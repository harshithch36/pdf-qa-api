"""
PDF text extraction and chunking.

Text-based PDFs are parsed directly with pypdf. Pages that come back
(near) empty are assumed to be scanned images and are OCR'd with
pytesseract, so both text and scanned PDFs are supported as required
by the assignment.
"""
import io
import logging
from typing import List, Dict

from pypdf import PdfReader

logger = logging.getLogger(__name__)

# OCR deps are optional at import time so the app still runs if a user
# only ever uploads text-based PDFs and hasn't installed poppler/tesseract.
try:
    import pytesseract
    from pdf2image import convert_from_bytes
    OCR_AVAILABLE = True
except ImportError:  # pragma: no cover
    OCR_AVAILABLE = False


def extract_pages(file_bytes: bytes) -> List[Dict]:
    """Returns a list of {"page": int, "text": str} for every page in the PDF."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []

    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        pages.append({"page": i, "text": text})

    # OCR fallback for pages with little/no extractable text (scanned pages)
    needs_ocr = [p["page"] for p in pages if len(p["text"]) < 20]
    if needs_ocr and OCR_AVAILABLE:
        logger.info(f"Running OCR fallback on pages: {needs_ocr}")
        try:
            images = convert_from_bytes(file_bytes)
            for idx in needs_ocr:
                if idx - 1 < len(images):
                    ocr_text = pytesseract.image_to_string(images[idx - 1])
                    pages[idx - 1]["text"] = ocr_text.strip()
        except Exception as e:
            logger.warning(f"OCR fallback failed: {e}")
    elif needs_ocr and not OCR_AVAILABLE:
        logger.warning(
            "Some pages look scanned (little/no text) but OCR deps "
            "(pytesseract/pdf2image/poppler) are not installed — those "
            "pages will have empty text."
        )

    return pages


def chunk_pages(
    pages: List[Dict], chunk_size: int = 1000, chunk_overlap: int = 150
) -> List[Dict]:
    """
    Splits page text into overlapping character chunks, keeping the
    originating page number attached to every chunk so answers can cite
    a page (required by the API response spec).
    """
    chunks = []
    chunk_id = 0

    for page in pages:
        text = page["text"]
        if not text:
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "page": page["page"],
                    "text": chunk_text,
                }
            )
            chunk_id += 1
            if end >= len(text):
                break
            start = end - chunk_overlap  # overlap preserves context across chunk boundaries

    return chunks
