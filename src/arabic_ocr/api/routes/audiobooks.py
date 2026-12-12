from __future__ import annotations

from fastapi import APIRouter, Depends, Path
from fastapi.responses import FileResponse

from arabic_ocr.api.dependencies import check_id, get_audiobook_service, get_container
from arabic_ocr.api.schemas.audiobooks import (
    AudiobookResponse,
    PageAudio,
    ProviderRef,
    SegmentListResponse,
    SegmentOut,
    SkippedPage,
)
from arabic_ocr.api.schemas.common import error_responses
from arabic_ocr.container import Container
from arabic_ocr.services.audiobook_service import AudiobookService

router = APIRouter(prefix="/books/{book_id}", tags=["audiobook"])
API = "/api/v1"


def _media(f) -> str:
    return "audio/mpeg" if f.suffix == ".mp3" else "audio/wav"


def _ref(slot) -> ProviderRef:
    m = slot.metadata()
    return ProviderRef(
        provider=m.provider if m else None, model_id=m.model_id if m else None, is_fake=bool(m.is_fake) if m else False
    )


@router.get(
    "/audiobook",
    response_model=AudiobookResponse,
    responses=error_responses(404),
    summary="Audiobook status, per-page completeness and attributions",
)
def audiobook(
    book_id: str, svc: AudiobookService = Depends(get_audiobook_service), c: Container = Depends(get_container)
):
    s = svc.summary(check_id(book_id, "Book"))
    merge = s["merge"] or {}
    pages = [
        PageAudio(
            page_number=p.page_number,
            complete=bool(p.audio_meta.get("complete")),
            blocking=p.audio_meta.get("blocking", {}),
            duration_sec=p.audio_meta.get("duration_sec"),
            audio_status=str(p.audio_status),
            audio_url=f"{API}/books/{book_id}/pages/{p.page_number}/audio",
        )
        for p in s["pages"]
    ]
    return AudiobookResponse(
        book_id=book_id,
        status=s["status"],
        tts_provider=_ref(c.tts),
        recitation_provider=_ref(c.recitation),
        pages=pages,
        book_audio_url=f"{API}/books/{book_id}/audiobook/file" if merge.get("file") else None,
        merged_pages=[t["page_number"] for t in merge.get("tracks", [])],
        skipped_pages=[SkippedPage(**x) for x in merge.get("skipped", [])],
        attributions=s["attributions"],
    )


@router.get("/audiobook/file", response_class=FileResponse, responses=error_responses(404), summary="Merged audiobook")
def audiobook_file(book_id: str, svc: AudiobookService = Depends(get_audiobook_service)):
    f = svc.book_audio_file(check_id(book_id, "Book"))
    return FileResponse(f, media_type=_media(f), filename=f"audiobook_{book_id[:8]}{f.suffix}")


@router.get(
    "/pages/{page_number}/audio",
    response_class=FileResponse,
    responses=error_responses(404),
    summary="Audio of one page",
)
def page_audio(book_id: str, page_number: int = Path(ge=1), svc: AudiobookService = Depends(get_audiobook_service)):
    f = svc.page_audio_file(check_id(book_id, "Book"), page_number)
    return FileResponse(f, media_type=_media(f))


@router.get(
    "/pages/{page_number}/segments",
    response_model=SegmentListResponse,
    responses=error_responses(404, 409),
    summary="Audio <-> text mapping for one page",
)
def segments(book_id: str, page_number: int = Path(ge=1), svc: AudiobookService = Depends(get_audiobook_service)):
    segs = svc.segments(check_id(book_id, "Book"), page_number)
    return SegmentListResponse(items=[SegmentOut(**{k: s.get(k) for k in SegmentOut.model_fields}) for s in segs])
