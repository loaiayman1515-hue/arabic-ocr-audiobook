"""Book lifecycle: validated upload, listing, deletion, progress."""

from __future__ import annotations

import uuid
from pathlib import Path

from arabic_ocr.core.exceptions import ConflictError, NotFoundError
from arabic_ocr.core.logging import get_logger
from arabic_ocr.core.metrics import METRICS
from arabic_ocr.domain.entities import Book, Job
from arabic_ocr.infrastructure.pdf import validate_pdf
from arabic_ocr.infrastructure.repositories import BookRepository, JobRepository, PageRepository
from arabic_ocr.infrastructure.storage import LocalStorage
from arabic_ocr.services.ocr_service import OCRService
from arabic_ocr.services.page_selection import parse_pages

log = get_logger(__name__)


class BookService:
    def __init__(
        self,
        books: BookRepository,
        pages: PageRepository,
        jobs: JobRepository,
        storage: LocalStorage,
        ocr: OCRService,
        max_pdf_pages: int,
        max_pages_per_job: int,
    ):
        self.books, self.pages, self.jobs, self.storage, self.ocr = books, pages, jobs, storage, ocr
        self.max_pdf_pages, self.max_pages_per_job = max_pdf_pages, max_pages_per_job

    def create(
        self,
        tmp_file: Path,
        filename: str,
        title: str | None,
        start_ocr: bool,
        pages_spec: str | None,
        printed_page_offset: int | None,
    ) -> tuple[Book, Job | None]:
        """`tmp_file` was streamed to disk by the API with the size limit already enforced."""
        try:
            info = validate_pdf(tmp_file, self.max_pdf_pages)
            parse_pages(pages_spec, info.page_count, self.max_pages_per_job)  # validate before storing anything
            if start_ocr:
                self.ocr.ensure_available()
        except Exception as e:
            METRICS.inc("upload_failures_total", {"code": getattr(e, "code", type(e).__name__)})
            tmp_file.unlink(missing_ok=True)
            raise
        book = Book(
            book_id=uuid.uuid4().hex,
            title=(title or Path(filename).stem or "untitled")[:300],
            filename=Path(filename).name[:255] or "upload.pdf",
            page_count=info.page_count,
            sha256=info.sha256,
            size_bytes=info.size_bytes,
            printed_page_offset=printed_page_offset,
        )
        self.storage.put_source(book.book_id, tmp_file)
        self.books.add(book)
        self.pages.ensure(book.book_id, list(range(1, info.page_count + 1)))
        log.info("book uploaded", extra={"book_id": book.book_id, "pages": info.page_count, "bytes": info.size_bytes})
        job = self.ocr.start(book.book_id, pages_spec, False) if start_ocr else None
        return self.get(book.book_id), job

    def get(self, book_id: str) -> Book:
        b = self.books.get(book_id)
        if not b:
            raise NotFoundError("Book not found.")
        return b

    def list(self, limit: int, offset: int) -> tuple[list[Book], int]:
        return self.books.list(limit, offset)

    def progress(self, book_id: str) -> dict:
        c = self.pages.counts(book_id)
        active = self.jobs.active_for_book(book_id)
        return {
            "pages_ocr_done": c["ocr_done"],
            "pages_ocr_failed": c["ocr_failed"],
            "quran_pending_review": c["quran_pending"],
            "pages_audio_complete": c["audio_complete"],
            "active_job_id": active.job_id if active else None,
        }

    def delete(self, book_id: str) -> None:
        self.get(book_id)
        if self.jobs.active_for_book(book_id):
            raise ConflictError("A job is running for this book; cancel it first.")
        self.books.delete(book_id)
        self.storage.delete_book(book_id)
