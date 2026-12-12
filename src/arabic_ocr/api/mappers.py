"""Domain records -> response schemas (kept out of the routes)."""

from __future__ import annotations

from arabic_ocr.api.schemas.books import BookProgress, BookResponse
from arabic_ocr.api.schemas.jobs import JobResponse
from arabic_ocr.api.schemas.pages import (
    FootnoteOut,
    LayoutOut,
    PageOCRResponse,
    PageSummary,
    Provenance,
    ReferenceOut,
)
from arabic_ocr.api.schemas.quran import Alternative, QuranPassage
from arabic_ocr.domain.entities import Book, Job, Page
from arabic_ocr.pipelines.ocr.page_pipeline import all_quran_records
from arabic_ocr.services.analysis_service import REVIEWABLE


def job_out(j: Job) -> JobResponse:
    return JobResponse(
        job_id=j.job_id,
        book_id=j.book_id,
        kind=j.kind,
        status=j.status,
        stage=j.stage,
        pages_total=j.pages_total,
        pages_done=j.pages_done,
        pages_failed=j.pages_failed,
        current_page=j.current_page,
        error=j.error,
        params=j.params,
        created_at=j.created_at,
        started_at=j.started_at,
        finished_at=j.finished_at,
    )


def book_out(b: Book, progress: dict) -> BookResponse:
    active = progress.pop("active_job_id", None)
    return BookResponse(
        book_id=b.book_id,
        title=b.title,
        filename=b.filename,
        page_count=b.page_count,
        sha256=b.sha256,
        size_bytes=b.size_bytes,
        status=b.status,
        printed_page_offset=b.printed_page_offset,
        inferred_page_offset=b.inferred_page_offset,
        created_at=b.created_at,
        updated_at=b.updated_at,
        progress=BookProgress(**progress),
        active_job_id=active,
    )


def page_summary(p: Page) -> PageSummary:
    return PageSummary(
        page_number=p.page_number,
        ocr_status=p.ocr_status,
        quran_status=p.quran_status,
        audio_status=p.audio_status,
        text_source=p.text_source,
        verified_ground_truth=p.verified_ground_truth,
        stale_against_ocr=p.stale_against_ocr,
        printed_page_number=(p.analysis or {}).get("printed_page_number"),
        flags=list(p.flags) + list((p.analysis or {}).get("flags", [])),
        error=p.error,
    )


def passage_out(r: dict, page_number: int, region: str) -> QuranPassage:
    return QuranPassage(
        passage_id=r["passage_id"],
        page_number=page_number,
        region=region,
        book_text=r["text"],
        detection_status=r["status"],
        classification=r.get("classification", ""),
        classification_source=r.get("classification_source", "auto"),
        auto_reason=r.get("auto_reason"),
        ayahs=r.get("ayahs") or [],
        sura_name=r.get("sura_name"),
        word_from=r.get("word_from"),
        word_to=r.get("word_to"),
        quote_type=r.get("quote_type"),
        confidence=r.get("confidence", 0.0),
        similarity=r.get("similarity"),
        coverage=r.get("coverage"),
        reasons=r.get("reasons", []),
        alternatives=[
            Alternative(
                ayahs=a["ayahs"], score=a["score"], word_from=a.get("word_from"), word_to=a.get("word_to")
            )
            for a in r.get("alternatives", [])
        ],
        tanzil_quote_text=r.get("tanzil_quote_text", ""),
        review_status=r.get("review_status", "pending_human_review"),
        decision=r.get("decision"),
        decision_ignored_reason=r.get("decision_ignored_reason"),
    )


def page_out(p: Page) -> PageOCRResponse:
    a = p.analysis or {}
    passages = (
        [
            passage_out(r, p.page_number, region)
            for region, r, _ in all_quran_records(a)
            if r.get("classification") in REVIEWABLE or r.get("decision")
        ]
        if a
        else []
    )
    lay = p.layout or {}
    split = lay.get("footnote_split") or {}
    meta = p.ocr_meta or {}
    return PageOCRResponse(
        **page_summary(p).model_dump(),
        body_text=a.get("body", p.current_body),
        footnotes_text=a.get("footnotes_text", p.current_footnotes),
        raw_ocr_body=p.raw_body,
        raw_ocr_footnotes=p.raw_footnotes,
        corrected_by=p.corrected_by,
        corrected_at=p.corrected_at,
        footnotes=[
            FootnoteOut(
                key=n["key"], marker=n["marker"], text=n["text"], status=n.get("status"), confidence=n.get("confidence")
            )
            for n in a.get("notes", [])
        ],
        references=[
            ReferenceOut(key=r["key"], marker=r["marker"], status=r.get("status"), confidence=r.get("confidence"))
            for r in a.get("refs", [])
        ],
        quran_passages=passages,
        layout=LayoutOut(
            body_bbox=lay.get("body_bbox"),
            footnote_bbox=lay.get("footnote_bbox"),
            page_number_bbox=lay.get("page_number_bbox"),
            footnote_split_score=None if split.get("rejected") else split.get("score"),
        ),
        provenance=Provenance(
            ocr_provider=meta.get("ocr_provider"),
            model_id=meta.get("model_id"),
            model_revision=meta.get("model_revision"),
            is_fake=meta.get("is_fake"),
            pipeline_config_sha256=meta.get("pipeline_config_sha256"),
            ocr_seconds=meta.get("seconds"),
            processed_at=meta.get("processed_at"),
            app_version=meta.get("app_version"),
        ),
    )
