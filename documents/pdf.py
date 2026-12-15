"""Shared PDFium document lifetime and process-wide serialization."""
from contextlib import contextmanager
from threading import Lock

import pypdfium2

_PDFIUM_LOCK = Lock()


@contextmanager
def open_pdf(path):
    # PDFium requires serialized calls even when operating on different documents.
    with _PDFIUM_LOCK, pypdfium2.PdfDocument(path) as document:
        yield document
