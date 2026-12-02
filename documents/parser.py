"""Text extraction for user-uploaded documents.

PDF: try direct text extraction (PyMuPDF); if a page yields ~no text,
fall back to OCR on that page's rendered image. DOCX: python-docx.
TXT: read directly. Images: OCR directly.

All extraction failures are raised, not swallowed -- silently returning
empty text would let the rest of the pipeline silently answer from nothing.
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

MIN_CHARS_PER_PAGE_BEFORE_OCR = 20


class ExtractionError(Exception):
    pass


def extract_txt(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def extract_docx(path: str | Path) -> str:
    try:
        from docx import Document
        from docx.table import Table
    except ImportError as e:
        raise ExtractionError("python-docx not installed") from e
    doc = Document(str(path))
    blocks = []
    for block in doc.iter_inner_content():
        if isinstance(block, Table):
            blocks.extend(" | ".join(cell.text for cell in row.cells) for row in block.rows)
        else:
            blocks.append(block.text)
    return "\n".join(blocks)


def extract_image(path: str | Path) -> str:
    return ocr_image(path)


def ocr_image(path_or_image) -> str:
    """OCR a single image using pytesseract (local, no cloud call)."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError as e:
        raise ExtractionError(
            "OCR dependencies missing (pytesseract + tesseract-ocr binary + Pillow)"
        ) from e

    try:
        if isinstance(path_or_image, Image.Image):
            return pytesseract.image_to_string(path_or_image.convert("RGB"))
        with Image.open(path_or_image) as img:
            return pytesseract.image_to_string(img.convert("RGB"))
    except pytesseract.TesseractNotFoundError as exc:
        raise ExtractionError("Install Tesseract OCR and make its executable available on PATH.") from exc


def extract_pdf(path: str | Path) -> tuple[str, list[int]]:
    """Returns (full_text, ocr_pages) where ocr_pages lists 1-indexed page
    numbers that required OCR fallback."""
    try:
        import pymupdf
    except ImportError as e:
        raise ExtractionError("PyMuPDF (pymupdf) not installed") from e

    pages_text: list[str] = []
    ocr_pages: list[int] = []

    with pymupdf.open(str(path)) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if len(text) < MIN_CHARS_PER_PAGE_BEFORE_OCR:
                try:
                    from PIL import Image

                    pix = page.get_pixmap(dpi=300, colorspace=pymupdf.csRGB, alpha=False)
                    with Image.frombytes("RGB", (pix.width, pix.height), pix.samples) as img:
                        scanned_text = ocr_image(img).strip()
                    if scanned_text:
                        text = scanned_text
                        ocr_pages.append(i)
                except ExtractionError as exc:
                    if not text:
                        raise ExtractionError(f"Page {i} needs OCR. {exc}") from exc
                    logger.warning("Page %d retained its embedded text. %s", i, exc)
            if text:
                pages_text.append(f"[PAGE {i}]\n{text}")

    return "\n\n".join(pages_text), ocr_pages


def extract(path: str | Path) -> tuple[str, dict]:
    """Dispatch by extension. Returns (text, extraction_meta)."""
    p = Path(path)
    suffix = p.suffix.lower()
    meta: dict = {"filename": p.name, "ocr_pages": []}

    if suffix == ".txt":
        return extract_txt(p), meta
    if suffix == ".docx":
        return extract_docx(p), meta
    if suffix in {".jpg", ".jpeg", ".png"}:
        meta["ocr_pages"] = [1]
        return extract_image(p), meta
    if suffix == ".pdf":
        text, ocr_pages = extract_pdf(p)
        meta["ocr_pages"] = ocr_pages
        return text, meta

    raise ExtractionError(f"Unsupported file type: {suffix}")
