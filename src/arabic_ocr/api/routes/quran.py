from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from arabic_ocr.api.dependencies import check_id, get_review_service
from arabic_ocr.api.mappers import passage_out
from arabic_ocr.api.schemas.common import error_responses
from arabic_ocr.api.schemas.quran import (
    DecisionHistoryResponse,
    DecisionRecordOut,
    QuranDecisionRequest,
    QuranPassage,
    QuranPassageList,
)
from arabic_ocr.services.review_service import ReviewService

router = APIRouter(prefix="/books/{book_id}/quran-passages", tags=["quran review"])


@router.get(
    "",
    response_model=QuranPassageList,
    responses=error_responses(404),
    summary="Reviewable Quran candidates (only text inside ﴿ ﴾)",
)
def list_passages(
    book_id: str,
    page: int | None = Query(None, ge=1),
    review_status: str | None = None,
    classification: str | None = None,
    svc: ReviewService = Depends(get_review_service),
):
    items = svc.passages(check_id(book_id, "Book"), page, review_status, classification)
    out = [passage_out(r, r["page_number"], r["region"]) for r in items]
    counts: dict[str, int] = {}
    for p in out:
        counts[p.classification] = counts.get(p.classification, 0) + 1
    counts["pending_review"] = sum(p.review_status in ("pending_human_review", "leave_uncertain") for p in out)
    return QuranPassageList(items=out, counts=counts)


@router.post(
    "/{passage_id}/decision",
    status_code=status.HTTP_201_CREATED,
    response_model=QuranPassage,
    responses=error_responses(404, 409, 422),
    summary="Record a human decision (no automatic approval exists)",
)
def decide(book_id: str, passage_id: str, req: QuranDecisionRequest, svc: ReviewService = Depends(get_review_service)):
    r = svc.decide(check_id(book_id, "Book"), passage_id, req.decision, req.reviewer, req.note)
    return passage_out(r, r["page_number"], r["region"])


@router.get(
    "/{passage_id}/decisions",
    response_model=DecisionHistoryResponse,
    responses=error_responses(404),
    summary="Decision history of a passage",
)
def history(book_id: str, passage_id: str, svc: ReviewService = Depends(get_review_service)):
    hist = svc.decision_history(check_id(book_id, "Book"), passage_id)
    return DecisionHistoryResponse(
        items=[
            DecisionRecordOut(
                decision=d.decision,
                reviewer=d.reviewer,
                note=d.note,
                expected_ayahs=d.expected_ayahs,
                expected_start=d.expected_start,
                created_at=d.created_at,
            )
            for d in hist
        ]
    )
