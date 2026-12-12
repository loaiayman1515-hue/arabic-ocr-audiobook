from __future__ import annotations

from pydantic import BaseModel

from arabic_ocr.api.schemas.jobs import JobResponse
from arabic_ocr.domain.enums import BookStatus


class BookProgress(BaseModel):
    pages_ocr_done: int
    pages_ocr_failed: int
    quran_pending_review: int
    pages_audio_complete: int


class BookResponse(BaseModel):
    book_id: str
    title: str
    filename: str
    page_count: int
    sha256: str
    size_bytes: int
    status: BookStatus
    printed_page_offset: int | None
    inferred_page_offset: int | None
    created_at: str
    updated_at: str
    progress: BookProgress
    active_job_id: str | None


class BookListResponse(BaseModel):
    items: list[BookResponse]
    total: int


class BookUploadResponse(BaseModel):
    book: BookResponse
    job: JobResponse | None
