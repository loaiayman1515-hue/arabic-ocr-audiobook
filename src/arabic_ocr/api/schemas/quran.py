from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Alternative(BaseModel):
    ayahs: list[str]
    score: float
    word_from: int | None = None
    word_to: int | None = None


class QuranPassage(BaseModel):
    passage_id: str
    page_number: int
    region: str
    book_text: str
    detection_status: str
    classification: str
    classification_source: str
    auto_reason: str | None
    ayahs: list[str]
    sura_name: str | None
    word_from: int | None
    word_to: int | None
    quote_type: str | None
    confidence: float
    similarity: float | None
    coverage: float | None
    reasons: list[str]
    alternatives: list[Alternative]
    tanzil_quote_text: str
    review_status: str
    decision: str | None
    decision_ignored_reason: str | None


class QuranPassageList(BaseModel):
    items: list[QuranPassage]
    counts: dict[str, int]


class QuranDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: str = Field(min_length=1, max_length=40, examples=["approve", "reject", "57:7@1-8"])
    reviewer: str = Field(min_length=1, max_length=100)
    note: str | None = Field(None, max_length=2000)


class DecisionRecordOut(BaseModel):
    decision: str
    reviewer: str
    note: str | None
    expected_ayahs: str
    expected_start: str
    created_at: str


class DecisionHistoryResponse(BaseModel):
    items: list[DecisionRecordOut]
