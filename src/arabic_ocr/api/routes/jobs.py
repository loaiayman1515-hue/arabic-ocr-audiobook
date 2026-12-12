from __future__ import annotations

from fastapi import APIRouter, Body, Depends, status

from arabic_ocr.api.dependencies import (
    check_id,
    get_audiobook_service,
    get_book_service,
    get_job_manager,
    get_ocr_service,
)
from arabic_ocr.api.mappers import job_out
from arabic_ocr.api.schemas.common import error_responses
from arabic_ocr.api.schemas.jobs import AudiobookRequest, JobListResponse, JobResponse, OCRRequest
from arabic_ocr.services.audiobook_service import AudiobookService
from arabic_ocr.services.book_service import BookService
from arabic_ocr.services.job_manager import JobManager
from arabic_ocr.services.ocr_service import OCRService

router = APIRouter(tags=["jobs"])


@router.post(
    "/books/{book_id}/ocr",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobResponse,
    responses=error_responses(404, 409, 422, 503),
    summary="Start or resume OCR (job)",
)
def start_ocr(
    book_id: str, req: OCRRequest = Body(default_factory=OCRRequest), svc: OCRService = Depends(get_ocr_service)
):
    return job_out(svc.start(check_id(book_id, "Book"), req.pages, req.force))


@router.post(
    "/books/{book_id}/audiobook",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobResponse,
    responses=error_responses(404, 409, 422, 503),
    summary="Generate audio from approved text (job)",
)
def start_audiobook(
    book_id: str,
    req: AudiobookRequest = Body(default_factory=AudiobookRequest),
    svc: AudiobookService = Depends(get_audiobook_service),
):
    return job_out(
        svc.start(
            check_id(book_id, "Book"), req.pages, req.force, req.include_incomplete_pages_in_book, req.voice_id
        )
    )


@router.post(
    "/books/{book_id}/segments/{segment_id}/regenerate",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobResponse,
    responses=error_responses(404, 409, 503),
    summary="Re-render one segment (job)",
)
def regenerate_segment(book_id: str, segment_id: str, svc: AudiobookService = Depends(get_audiobook_service)):
    return job_out(svc.start_regenerate(check_id(book_id, "Book"), segment_id))


@router.get(
    "/jobs/{job_id}", response_model=JobResponse, responses=error_responses(404), summary="Job status and progress"
)
def get_job(job_id: str, jm: JobManager = Depends(get_job_manager)):
    return job_out(jm.get(check_id(job_id, "Job")))


@router.post(
    "/jobs/{job_id}/cancel",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobResponse,
    responses=error_responses(404, 409),
    summary="Cancel after the current page",
)
def cancel_job(job_id: str, jm: JobManager = Depends(get_job_manager)):
    return job_out(jm.cancel(check_id(job_id, "Job")))


@router.get(
    "/books/{book_id}/jobs",
    response_model=JobListResponse,
    responses=error_responses(404),
    summary="Jobs of a book (newest first)",
)
def list_jobs(book_id: str, books: BookService = Depends(get_book_service), jm: JobManager = Depends(get_job_manager)):
    books.get(check_id(book_id, "Book"))
    return JobListResponse(items=[job_out(j) for j in jm.repo.list_for_book(book_id)])
