"""Persisted domain records. Plain dataclasses; the repositories map them to SQLite."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from arabic_ocr.domain.enums import (
    BookStatus,
    JobKind,
    JobStage,
    JobStatus,
    PageAudioStatus,
    PageOCRStatus,
    PageQuranStatus,
    TextSource,
)


def utcnow() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Book:
    book_id: str
    title: str
    filename: str
    page_count: int
    sha256: str
    size_bytes: int
    status: BookStatus = BookStatus.UPLOADED
    printed_page_offset: int | None = None
    inferred_page_offset: int | None = None
    created_at: str = field(default_factory=utcnow)
    updated_at: str = field(default_factory=utcnow)

    @property
    def effective_page_offset(self) -> int | None:
        return self.printed_page_offset if self.printed_page_offset is not None else self.inferred_page_offset


@dataclass
class Page:
    book_id: str
    page_number: int
    ocr_status: PageOCRStatus = PageOCRStatus.PENDING
    quran_status: PageQuranStatus = PageQuranStatus.NONE
    audio_status: PageAudioStatus = PageAudioStatus.PENDING
    text_source: TextSource = TextSource.RAW_OCR
    raw_body: str = ""
    raw_footnotes: str = ""
    corrected_body: str | None = None
    corrected_footnotes: str | None = None
    verified_ground_truth: bool = False
    corrected_by: str | None = None
    corrected_at: str | None = None
    stale_against_ocr: bool = False
    layout: dict[str, Any] = field(default_factory=dict)
    ocr_meta: dict[str, Any] = field(default_factory=dict)
    analysis: dict[str, Any] = field(default_factory=dict)
    manifest: list[dict[str, Any]] = field(default_factory=list)
    audio_meta: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    error: str | None = None
    updated_at: str = field(default_factory=utcnow)

    @property
    def current_body(self) -> str:
        return self.corrected_body if self.corrected_body is not None else self.raw_body

    @property
    def current_footnotes(self) -> str:
        return self.corrected_footnotes if self.corrected_footnotes is not None else self.raw_footnotes


@dataclass
class Job:
    job_id: str
    book_id: str
    kind: JobKind
    status: JobStatus = JobStatus.QUEUED
    stage: JobStage | None = None
    pages: list[int] = field(default_factory=list)
    pages_done: int = 0
    pages_failed: int = 0
    current_page: int | None = None
    params: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    created_at: str = field(default_factory=utcnow)
    started_at: str | None = None
    finished_at: str | None = None

    @property
    def pages_total(self) -> int:
        return len(self.pages)


@dataclass
class QuranDecisionRecord:
    book_id: str
    passage_id: str
    decision: str
    reviewer: str
    expected_ayahs: str
    expected_start: str
    note: str | None = None
    created_at: str = field(default_factory=utcnow)
    id: int | None = None
