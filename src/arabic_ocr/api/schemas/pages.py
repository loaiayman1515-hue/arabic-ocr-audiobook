from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from arabic_ocr.api.schemas.quran import QuranPassage
from arabic_ocr.domain.enums import PageAudioStatus, PageOCRStatus, PageQuranStatus, TextSource


class PageSummary(BaseModel):
    page_number: int
    ocr_status: PageOCRStatus
    quran_status: PageQuranStatus
    audio_status: PageAudioStatus
    text_source: TextSource
    verified_ground_truth: bool
    stale_against_ocr: bool
    printed_page_number: int | None
    flags: list[str]
    error: str | None


class PageListResponse(BaseModel):
    items: list[PageSummary]


class FootnoteOut(BaseModel):
    key: Any
    marker: str
    text: str
    status: str | None = None
    confidence: float | None = None


class ReferenceOut(BaseModel):
    key: Any
    marker: str
    status: str | None = None
    confidence: float | None = None


class LayoutOut(BaseModel):
    body_bbox: list[int] | None = None
    footnote_bbox: list[int] | None = None
    page_number_bbox: list[int] | None = None
    footnote_split_score: float | None = None


class Provenance(BaseModel):
    ocr_provider: str | None = None
    model_id: str | None = None
    model_revision: str | None = None
    is_fake: bool | None = None
    pipeline_config_sha256: str | None = None
    ocr_seconds: float | None = None
    processed_at: str | None = None
    app_version: str | None = None


class PageOCRResponse(PageSummary):
    body_text: str
    footnotes_text: str
    raw_ocr_body: str
    raw_ocr_footnotes: str
    corrected_by: str | None
    corrected_at: str | None
    footnotes: list[FootnoteOut]
    references: list[ReferenceOut]
    quran_passages: list[QuranPassage]
    layout: LayoutOut
    provenance: Provenance


class TextCorrectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    body_text: str = Field(min_length=1, max_length=200_000)
    footnotes_text: str = Field("", max_length=100_000)
    verified_ground_truth: bool = False
    reviewer: str = Field(min_length=1, max_length=100)


class BookTextPage(BaseModel):
    page_number: int
    text_source: TextSource
    body_text: str
    footnotes_text: str


class BookTextResponse(BaseModel):
    pages: list[BookTextPage]
