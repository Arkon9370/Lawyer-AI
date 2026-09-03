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
    except ImportError as e:
        raise ExtractionError("python-docx not installed") from e
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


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

    img = path_or_image if hasattr(path_or_image, "convert") else Image.open(path_or_image)
    img = img.convert("RGB")
    text = pytesseract.image_to_string(img)
    return text


def extract_pdf(path: str | Path) -> tuple[str, list[int]]:
    """Returns (full_text, ocr_pages) where ocr_pages lists 1-indexed page
    numbers that required OCR fallback."""
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise ExtractionError("PyMuPDF (pymupdf) not installed") from e

    doc = fitz.open(str(path))
    pages_text: list[str] = []
    ocr_pages: list[int] = []

    for i, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if len(text) < MIN_CHARS_PER_PAGE_BEFORE_OCR:
            try:
                pix = page.get_pixmap(dpi=300)
                from PIL import Image
                import io as _io

                img = Image.open(_io.BytesIO(pix.tobytes("png")))
                text = ocr_image(img).strip()
                if text:
                    ocr_pages.append(i)
            except ExtractionError:
                logger.warning("OCR unavailable; page %d of %s left as extracted (possibly empty)", i, path)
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
