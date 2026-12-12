"""Composition root: settings -> infrastructure -> providers -> services.

Built once in the FastAPI lifespan. Providers are created (cheap) and then loaded once; a failed
load is recorded, the app stays alive, `/ready` reports 503 and the dependent endpoints return
503 provider_unavailable. Tests pass `overrides` to inject fakes without loading real models."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from arabic_ocr.core.config import Settings
from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.core.logging import get_logger
from arabic_ocr.core.metrics import METRICS
from arabic_ocr.domain.enums import BookStatus, PageAudioStatus
from arabic_ocr.domain.quran.index import QuranIndex
from arabic_ocr.infrastructure.db import Database
from arabic_ocr.infrastructure.jobs import InlineJobRunner, JobRunner, ThreadJobRunner
from arabic_ocr.infrastructure.quran_text import QuranTextError, load_quran_index
from arabic_ocr.infrastructure.repositories import BookRepository, DecisionRepository, JobRepository, PageRepository
from arabic_ocr.infrastructure.storage import LocalStorage
from arabic_ocr.mlops.model_metadata import ModelMetadata, load_registry
from arabic_ocr.pipelines.audiobook.text_prep import load_lexicon
from arabic_ocr.pipelines.config import PipelineConfig, load_pipeline_config
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.ocr.factory import create_ocr_provider
from arabic_ocr.providers.recitation.factory import create_recitation_source
from arabic_ocr.providers.tts.factory import create_tts_provider
from arabic_ocr.services.analysis_service import AnalysisService
from arabic_ocr.services.audiobook_service import AudiobookService
from arabic_ocr.services.book_service import BookService
from arabic_ocr.services.job_manager import JobManager
from arabic_ocr.services.ocr_service import OCRService
from arabic_ocr.services.review_service import ReviewService

log = get_logger(__name__)


@dataclass
class ProviderSlot:
    family: str
    provider: Any = None
    loaded: bool = False
    error: str | None = None
    load_seconds: float | None = None

    def require(self):
        if self.provider is None or not self.loaded:
            raise ProviderUnavailableError(f"The {self.family} provider is currently unavailable.", self.family)
        return self.provider

    def health(self) -> ProviderHealth:
        if self.provider is None:
            return ProviderHealth(False, self.error or "not configured")
        if not self.loaded:
            return ProviderHealth(False, self.error or "not loaded")
        try:
            return self.provider.health()
        except Exception as e:
            return ProviderHealth(False, type(e).__name__)

    def metadata(self) -> ModelMetadata | None:
        try:
            return self.provider.metadata() if self.provider is not None else None
        except Exception:
            return None


@dataclass
class Container:
    settings: Settings
    pipeline: PipelineConfig
    db: Database
    storage: LocalStorage
    runner: JobRunner
    ocr: ProviderSlot
    tts: ProviderSlot
    recitation: ProviderSlot
    registry: list[ModelMetadata]
    quran: QuranIndex | None = None
    quran_error: str | None = None
    services: dict[str, Any] = field(default_factory=dict)

    # repositories
    @property
    def books_repo(self) -> BookRepository:
        return self.services["books_repo"]

    def close(self) -> None:
        self.runner.shutdown()
        for slot in (self.ocr, self.tts, self.recitation):
            try:
                if slot.provider is not None:
                    slot.provider.close()
            except Exception:
                log.warning("provider close failed", extra={"family": slot.family})
        self.db.close()


def _load(slot: ProviderSlot, factory, preload: bool) -> None:
    try:
        slot.provider = factory()
    except Exception as e:
        slot.error = f"cannot create provider ({type(e).__name__}: {str(e)[:200]})"
        METRICS.inc("model_load_failures_total", {"family": slot.family})
        log.error("provider creation failed", extra={"family": slot.family, "error_type": type(e).__name__})
        return
    if not preload:
        slot.error = "not loaded (PRELOAD_MODELS=false)"
        return
    t0 = time.time()
    try:
        slot.provider.load()
        slot.loaded, slot.error = True, None
        slot.load_seconds = round(time.time() - t0, 2)
        log.info("provider loaded", extra={"family": slot.family, "seconds": slot.load_seconds})
    except ProviderUnavailableError as e:
        slot.error = e.message
        METRICS.inc("model_load_failures_total", {"family": slot.family})
        log.error("provider unavailable", extra={"family": slot.family, "reason": e.message})
    except Exception as e:
        slot.error = f"load failed ({type(e).__name__})"
        METRICS.inc("model_load_failures_total", {"family": slot.family})
        log.error("provider load failed", extra={"family": slot.family, "error_type": type(e).__name__})


def build_container(settings: Settings, overrides: dict[str, Any] | None = None) -> Container:
    ov = overrides or {}
    pipeline = ov.get("pipeline") or load_pipeline_config(settings.pipeline_config_path)
    storage = LocalStorage(settings.data_dir)
    db = Database(settings.database_path)
    runner: JobRunner = ov.get("runner") or (
        InlineJobRunner() if settings.job_runner == "inline" else ThreadJobRunner()
    )
    c = Container(
        settings=settings,
        pipeline=pipeline,
        db=db,
        storage=storage,
        runner=runner,
        ocr=ProviderSlot("ocr"),
        tts=ProviderSlot("tts"),
        recitation=ProviderSlot("recitation"),
        registry=load_registry(settings.models_registry_path),
    )

    # Quran text (required for verification). Failure -> not ready, OCR/audio endpoints 503.
    if "quran" in ov:
        c.quran = ov["quran"]
    else:
        try:
            c.quran = load_quran_index(
                settings.resolved_quran_text_path,
                settings.quran_download_url,
                settings.quran_allow_download,
                settings.quran_allow_partial_for_tests,
            )
        except QuranTextError as e:
            c.quran_error = str(e)
            log.error("Quran text unavailable", extra={"error": str(e)[:200]})

    _load(c.ocr, lambda: ov.get("ocr") or create_ocr_provider(settings), settings.preload_models)
    _load(c.tts, lambda: ov.get("tts") or create_tts_provider(settings), settings.preload_models)
    _load(
        c.recitation,
        lambda: ov.get("recitation") or create_recitation_source(settings, storage.cache_dir("recitation")),
        settings.preload_models,
    )

    books, pages, jobs_repo, decisions = (
        BookRepository(db),
        PageRepository(db),
        JobRepository(db),
        DecisionRepository(db),
    )
    interrupted = jobs_repo.mark_interrupted()
    if interrupted:
        _recover_book_statuses(books, pages)
        log.warning("jobs interrupted by restart", extra={"count": interrupted})
    jm = JobManager(jobs_repo, runner)
    analysis = AnalysisService(books, pages, decisions, pipeline, lambda: c.quran)
    ocr = OCRService(books, pages, storage, jm, analysis, pipeline, c.ocr.require, settings.max_pages_per_job)
    audio = AudiobookService(
        books,
        pages,
        storage,
        jm,
        analysis,
        pipeline,
        load_lexicon(pipeline.text_prep.lexicon_csv),
        c.tts.require,
        c.recitation.require,
        settings.max_pages_per_job,
    )
    c.services = {
        "books_repo": books,
        "pages_repo": pages,
        "jobs_repo": jobs_repo,
        "decisions_repo": decisions,
        "jobs": jm,
        "analysis": analysis,
        "ocr": ocr,
        "audiobook": audio,
        "books": BookService(books, pages, jobs_repo, storage, ocr, settings.max_pdf_pages, settings.max_pages_per_job),
        "review": ReviewService(books, pages, decisions, jobs_repo, analysis),
    }
    return c


def _recover_book_statuses(books: BookRepository, pages: PageRepository) -> None:
    all_books, _ = books.list(10**9, 0)
    for b in all_books:
        if b.status not in (BookStatus.OCR_RUNNING, BookStatus.AUDIO_RUNNING):
            continue
        c = pages.counts(b.book_id)
        if b.status == BookStatus.OCR_RUNNING:
            b.status = BookStatus.OCR_COMPLETED if c["ocr_done"] else BookStatus.UPLOADED
        else:
            audio = [p for p in pages.list(b.book_id) if p.audio_meta]
            b.status = (
                BookStatus.AUDIO_PARTIAL
                if audio and any(p.audio_status != PageAudioStatus.COMPLETE for p in audio)
                else (BookStatus.AUDIO_COMPLETED if audio else BookStatus.OCR_COMPLETED)
            )
        books.update(b)
