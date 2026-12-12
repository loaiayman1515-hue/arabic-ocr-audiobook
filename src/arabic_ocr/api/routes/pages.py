from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Path, Query
from fastapi.responses import FileResponse

from arabic_ocr.api.dependencies import check_id, get_book_service, get_container, get_review_service
from arabic_ocr.api.mappers import page_out, page_summary
from arabic_ocr.api.schemas.common import error_responses
from arabic_ocr.api.schemas.pages import PageListResponse, PageOCRResponse, TextCorrectionRequest
from arabic_ocr.container import Container
from arabic_ocr.core.exceptions import NotFoundError
from arabic_ocr.domain.enums import PageOCRStatus
from arabic_ocr.services.book_service import BookService
from arabic_ocr.services.review_service import ReviewService

router = APIRouter(prefix="/books/{book_id}/pages", tags=["pages"])
PageNo = Path(ge=1, le=100000)


@router.get("", response_model=PageListResponse, responses=error_responses(404), summary="Page statuses")
def list_pages(
    book_id: str,
    limit: int = Query(500, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    status: PageOCRStatus | None = None,
    books: BookService = Depends(get_book_service),
    c: Container = Depends(get_container),
):
    books.get(check_id(book_id, "Book"))
    pages = c.services["pages_repo"].list(book_id, limit, offset, str(status) if status else None)
    return PageListResponse(items=[page_summary(p) for p in pages])


@router.get(
    "/{page_number}",
    response_model=PageOCRResponse,
    responses=error_responses(404, 409),
    summary="Page text, footnotes, Quran passages, layout and provenance",
)
def get_page(book_id: str, page_number: int = PageNo, svc: ReviewService = Depends(get_review_service)):
    return page_out(svc.page(check_id(book_id, "Book"), page_number))


@router.put(
    "/{page_number}/text",
    response_model=PageOCRResponse,
    responses=error_responses(404, 409, 422),
    summary="Human correction of a page's text (raw OCR is kept)",
)
def correct_text(
    req: TextCorrectionRequest,
    book_id: str,
    page_number: int = PageNo,
    svc: ReviewService = Depends(get_review_service),
):
    p = svc.correct_text(
        check_id(book_id, "Book"),
        page_number,
        req.body_text,
        req.footnotes_text,
        req.verified_ground_truth,
        req.reviewer,
    )
    return page_out(svc.page(book_id, p.page_number))


@router.get(
    "/{page_number}/image",
    response_class=FileResponse,
    responses=error_responses(404),
    summary="Rendered page image (PNG)",
)
def page_image(
    book_id: str,
    page_number: int = PageNo,
    variant: Literal["original", "preprocessed", "layout"] = "original",
    books: BookService = Depends(get_book_service),
    c: Container = Depends(get_container),
):
    books.get(check_id(book_id, "Book"))
    name = {"original": "page.png", "preprocessed": "preprocessed.png", "layout": "layout.png"}[variant]
    f = c.storage.book_dir(book_id) / "pages" / f"{page_number:04d}" / name
    if not f.exists():
        raise NotFoundError("Image not available for this page yet.")
    return FileResponse(f, media_type="image/png")
