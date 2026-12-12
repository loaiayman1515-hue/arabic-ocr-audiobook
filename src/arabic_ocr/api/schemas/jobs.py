from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from arabic_ocr.domain.enums import JobKind, JobStage, JobStatus

PAGES_PATTERN = r"^\s*\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*\s*$"


class JobResponse(BaseModel):
    job_id: str
    book_id: str
    kind: JobKind
    status: JobStatus
    stage: JobStage | None
    pages_total: int
    pages_done: int
    pages_failed: int
    current_page: int | None
    error: str | None
    params: dict[str, Any]
    created_at: str
    started_at: str | None
    finished_at: str | None


class JobListResponse(BaseModel):
    items: list[JobResponse]


class OCRRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pages: str | None = Field(None, pattern=PAGES_PATTERN, max_length=2000, examples=["228-232"])
    force: bool = False


class AudiobookRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pages: str | None = Field(None, pattern=PAGES_PATTERN, max_length=2000, examples=["228-232"])
    force: bool = False
    include_incomplete_pages_in_book: bool = False
    voice_id: str | None = Field(None, min_length=1, max_length=64)
