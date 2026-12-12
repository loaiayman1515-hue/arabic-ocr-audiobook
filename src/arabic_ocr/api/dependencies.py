"""FastAPI dependency providers. Routes ask for services; tests replace the container."""

from __future__ import annotations

from fastapi import Request

from arabic_ocr.container import Container
from arabic_ocr.core.exceptions import NotFoundError
from arabic_ocr.services.audiobook_service import AudiobookService
from arabic_ocr.services.book_service import BookService
from arabic_ocr.services.job_manager import JobManager
from arabic_ocr.services.ocr_service import OCRService
from arabic_ocr.services.review_service import ReviewService

HEX32 = r"^[0-9a-f]{32}$"


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_book_service(request: Request) -> BookService:
    return get_container(request).services["books"]


def get_ocr_service(request: Request) -> OCRService:
    return get_container(request).services["ocr"]


def get_review_service(request: Request) -> ReviewService:
    return get_container(request).services["review"]


def get_audiobook_service(request: Request) -> AudiobookService:
    return get_container(request).services["audiobook"]


def get_job_manager(request: Request) -> JobManager:
    return get_container(request).services["jobs"]


def check_id(value: str, what: str) -> str:
    """Malformed IDs are a plain 404 and are never echoed back."""
    import re

    if not re.fullmatch(HEX32, value):
        raise NotFoundError(f"{what} not found.")
    return value
