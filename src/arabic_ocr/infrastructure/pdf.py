"""PDF validation (by content, never by client MIME type) and page rendering (PyMuPDF, as in the
notebook's `render_page`)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arabic_ocr.core.exceptions import ProcessingError, UnsupportedMediaError, ValidationError

PDF_MAGIC = b"%PDF-"


@dataclass
class PdfInfo:
    page_count: int
    sha256: str
    size_bytes: int


def _pymupdf():
    import pymupdf

    return pymupdf


def validate_pdf(path: Path, max_pages: int) -> PdfInfo:
    """Raises ValidationError / UnsupportedMediaError with a stable `code`."""
    size = path.stat().st_size
    if size == 0:
        raise ValidationError("The uploaded file is empty.", code="empty_file")
    with path.open("rb") as f:
        head = f.read(1024)
    if PDF_MAGIC not in head:
        raise UnsupportedMediaError("The uploaded file is not a PDF document.")
    pymupdf = _pymupdf()
    try:
        doc = pymupdf.open(str(path), filetype="pdf")
    except Exception:
        # Not chained on purpose: the failed open's traceback keeps MuPDF's file handle alive, and on
        # Windows the caller then cannot delete the rejected upload (PermissionError -> HTTP 500).
        doc = None
    if doc is None:
        raise ValidationError("The PDF could not be opened (corrupted or invalid).", code="invalid_pdf")
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise ValidationError("The PDF is password-protected.", code="encrypted_pdf")
        n = doc.page_count
        if n < 1:
            raise ValidationError("The PDF has no pages.", code="invalid_pdf")
        if n > max_pages:
            raise ValidationError(f"The PDF has {n} pages; the limit is {max_pages}.", code="too_many_pages")
        try:  # touch the first page so a broken page tree fails here, not hours later in a job
            doc[0].bound()
        except Exception as e:
            raise ValidationError("The PDF could not be opened (corrupted or invalid).", code="invalid_pdf") from e
    finally:
        doc.close()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return PdfInfo(page_count=n, sha256=h.hexdigest(), size_bytes=size)


class PdfDocument:
    """Opened PDF for rendering pages inside a job."""

    def __init__(self, path: Path):
        try:
            self._doc = _pymupdf().open(str(path), filetype="pdf")
        except Exception as e:
            raise ProcessingError("The stored PDF could not be opened.") from e

    @property
    def page_count(self) -> int:
        return self._doc.page_count

    def render_page(self, page_number: int, dpi: int = 300) -> np.ndarray:
        """1-based page -> RGB uint8 array (notebook `render_page`, unchanged)."""
        pymupdf = _pymupdf()
        page = self._doc[page_number - 1]
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        return img.copy()

    def close(self) -> None:
        self._doc.close()

    def __enter__(self) -> PdfDocument:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
