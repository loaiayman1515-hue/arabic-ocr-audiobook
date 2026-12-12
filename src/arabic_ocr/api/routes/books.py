from __future__ import annotations

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse, PlainTextResponse

from arabic_ocr.api.dependencies import check_id, get_book_service, get_container
from arabic_ocr.api.mappers import book_out, job_out
from arabic_ocr.api.schemas.books import BookListResponse, BookResponse, BookUploadResponse
from arabic_ocr.api.schemas.common import error_responses
from arabic_ocr.api.schemas.jobs import PAGES_PATTERN
from arabic_ocr.api.schemas.pages import BookTextPage, BookTextResponse
from arabic_ocr.container import Container
from arabic_ocr.core.exceptions import PayloadTooLargeError
from arabic_ocr.core.metrics import METRICS
from arabic_ocr.domain.enums import PageOCRStatus
from arabic_ocr.services.book_service import BookService

router = APIRouter(prefix="/books", tags=["books"])


def _book(svc: BookService, book_id: str) -> BookResponse:
    b = svc.get(book_id)
    return book_out(b, svc.progress(book_id))


async def _stream_to_disk(upload: UploadFile, c: Container):
    """Copy the upload in chunks, enforcing the size limit while copying."""
    limit = c.settings.max_upload_bytes
    tmp = c.storage.tmp_dir() / f"upload_{uuid.uuid4().hex}.pdf"
    size = 0
    with tmp.open("wb") as f:
        while chunk := await upload.read(1 << 20):
            size += len(chunk)
            if size > limit:
                f.close()
                tmp.unlink(missing_ok=True)
                METRICS.inc("upload_failures_total", {"code": "payload_too_large"})
                raise PayloadTooLargeError(f"The file is larger than {c.settings.max_upload_mb} MB.")
            f.write(chunk)
    return tmp


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=BookUploadResponse,
    summary="Upload a scanned PDF (validated by content) and start OCR",
    responses={
        201: {"model": BookUploadResponse, "description": "Stored; OCR not started (start_ocr=false)"},
        **error_responses(413, 415, 422, 503),
    },
)
async def upload_book(
    request: Request,
    file: Annotated[UploadFile, File(description="Scanned Arabic book (PDF)")],
    title: Annotated[str | None, Form(min_length=1, max_length=300)] = None,
    start_ocr: Annotated[bool, Form()] = True,
    pages: Annotated[str | None, Form(pattern=PAGES_PATTERN, max_length=2000, examples=["228-232"])] = None,
    printed_page_offset: Annotated[int | None, Form(ge=-2000, le=2000)] = None,
    c: Container = Depends(get_container),
    svc: BookService = Depends(get_book_service),
):
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > c.settings.max_upload_bytes + 1024 * 1024:
        METRICS.inc("upload_failures_total", {"code": "payload_too_large"})
        raise PayloadTooLargeError(f"The file is larger than {c.settings.max_upload_mb} MB.")
    tmp = await _stream_to_disk(file, c)
    book, job = svc.create(tmp, file.filename or "upload.pdf", title, start_ocr, pages, printed_page_offset)
    body = BookUploadResponse(book=book_out(book, svc.progress(book.book_id)), job=job_out(job) if job else None)
    return JSONResponse(status_code=202 if job else 201, content=body.model_dump(mode="json"))


@router.get("", response_model=BookListResponse, summary="List books")
def list_books(
    limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0), svc: BookService = Depends(get_book_service)
):
    items, total = svc.list(limit, offset)
    return BookListResponse(items=[book_out(b, svc.progress(b.book_id)) for b in items], total=total)


@router.get(
    "/{book_id}", response_model=BookResponse, responses=error_responses(404), summary="Book metadata and status"
)
def get_book(book_id: str, svc: BookService = Depends(get_book_service)):
    return _book(svc, check_id(book_id, "Book"))


@router.delete(
    "/{book_id}", status_code=204, responses=error_responses(404, 409), summary="Delete a book and its files"
)
def delete_book(book_id: str, svc: BookService = Depends(get_book_service)):
    svc.delete(check_id(book_id, "Book"))
    return Response(status_code=204)


@router.get(
    "/{book_id}/text",
    response_model=BookTextResponse,
    responses=error_responses(404),
    summary="Extracted text of all OCR'd pages",
)
def book_text(
    book_id: str,
    format: Literal["json", "txt"] = "json",
    source: Literal["current", "raw"] = "current",
    c: Container = Depends(get_container),
    svc: BookService = Depends(get_book_service),
):
    svc.get(check_id(book_id, "Book"))
    pages = [p for p in c.services["pages_repo"].list(book_id) if p.ocr_status == PageOCRStatus.DONE]
    items = []
    for p in pages:
        a = p.analysis or {}
        if source == "raw":
            body, foot = p.raw_body, p.raw_footnotes
        else:
            body, foot = a.get("body", p.current_body), a.get("footnotes_text", p.current_footnotes)
        items.append(
            BookTextPage(
                page_number=p.page_number,
                text_source="raw_ocr" if source == "raw" else p.text_source,
                body_text=body,
                footnotes_text=foot,
            )
        )
    if format == "txt":
        parts = [
            f"=== صفحة {i.page_number} ===\n{i.body_text}" + (f"\n---\n{i.footnotes_text}" if i.footnotes_text else "")
            for i in items
        ]
        return PlainTextResponse("\n\n".join(parts), media_type="text/plain; charset=utf-8")
    return BookTextResponse(pages=items)
