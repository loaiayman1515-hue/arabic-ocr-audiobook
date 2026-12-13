from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ProviderRef(BaseModel):
    provider: str | None
    model_id: str | None = None
    is_fake: bool = False


class PageAudio(BaseModel):
    page_number: int
    complete: bool
    blocking: dict[str, int]
    duration_sec: float | None
    audio_status: str
    audio_url: str | None


class SkippedPage(BaseModel):
    page_number: int
    reason: str


class AudiobookResponse(BaseModel):
    book_id: str
    status: str
    tts_provider: ProviderRef
    recitation_provider: ProviderRef
    pages: list[PageAudio]
    book_audio_url: str | None
    merged_pages: list[int]
    skipped_pages: list[SkippedPage]
    attributions: list[str]


class SegmentOut(BaseModel):
    segment_id: str
    order: int
    type: str
    source: str
    text_original: str
    tts_text: str
    quran: dict[str, Any] | None
    status: str
    review_status: str | None
    duration_sec: float | None
    tts_model: str | None
    recording: dict[str, Any] | None
    content_hash: str
    error: str | None
    voice_id: str | None = None
    tts_checks: list[dict[str, Any]] | None = None  # TTS quality guard per chunk (attempts, problems, CER)


class SegmentListResponse(BaseModel):
    items: list[SegmentOut]
