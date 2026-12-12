"""OCR workflow: start/resume a per-page OCR job (render -> preprocess -> layout -> OCR ->
post-processing -> Quran verification), with page-level status and provenance."""

from __future__ import annotations

import time
from collections.abc import Callable

from PIL import Image

from arabic_ocr import __version__
from arabic_ocr.core.exceptions import NotFoundError, ProviderUnavailableError
from arabic_ocr.core.logging import get_logger
from arabic_ocr.core.metrics import METRICS
from arabic_ocr.domain.entities import Job, utcnow
from arabic_ocr.domain.enums import BookStatus, JobKind, JobStage, JobStatus, PageAudioStatus, PageOCRStatus, TextSource
from arabic_ocr.infrastructure.pdf import PdfDocument
from arabic_ocr.infrastructure.repositories import BookRepository, PageRepository
from arabic_ocr.infrastructure.storage import LocalStorage
from arabic_ocr.pipelines.config import PipelineConfig
from arabic_ocr.pipelines.ocr.page_pipeline import ocr_page
from arabic_ocr.providers.ocr.base import OCRProvider
from arabic_ocr.services.analysis_service import AnalysisService
from arabic_ocr.services.job_manager import JobContext, JobManager, final_status, safe_error
from arabic_ocr.services.page_selection import parse_pages

log = get_logger(__name__)


class OCRService:
    def __init__(
        self,
        books: BookRepository,
        pages: PageRepository,
        storage: LocalStorage,
        jobs: JobManager,
        analysis: AnalysisService,
        cfg: PipelineConfig,
        ocr_provider: Callable[[], OCRProvider],
        max_pages_per_job: int,
    ):
        self.books, self.pages, self.storage, self.jobs = books, pages, storage, jobs
        self.analysis, self.cfg, self._ocr = analysis, cfg, ocr_provider
        self.max_pages_per_job = max_pages_per_job

    def ensure_available(self) -> OCRProvider:
        """Raises ProviderUnavailableError (503) when OCR or the Quran text cannot be used."""
        provider = self._ocr()
        _ = self.analysis.qi
        return provider

    def start(self, book_id: str, pages_spec: str | None, force: bool = False) -> Job:
        book = self.books.get(book_id)
        if not book:
            raise NotFoundError("Book not found.")
        pages = parse_pages(pages_spec, book.page_count, self.max_pages_per_job)
        provider = self.ensure_available()  # 503 before a job is created
        self.pages.ensure(book_id, pages)
        params = {"pages": pages_spec, "force": force, "ocr_provider": provider.metadata().provider}

        def body(ctx: JobContext) -> JobStatus:
            return self._run(book_id, pages, force, ctx)

        prev_status = book.status
        book.status = BookStatus.OCR_RUNNING
        self.books.update(book)
        try:
            return self.jobs.create_and_submit(book_id, JobKind.OCR, pages, params, body, self._on_finish)
        except Exception:
            book.status = prev_status
            self.books.update(book)
            raise

    # --- job body -------------------------------------------------------------------------------
    def _run(self, book_id: str, pages: list[int], force: bool, ctx: JobContext) -> JobStatus:
        book = self.books.get(book_id)
        provider = self._ocr()
        meta = provider.metadata()
        with PdfDocument(self.storage.source_pdf(book_id)) as pdf:
            for n in pages:
                if ctx.cancelled:
                    break
                page = self.pages.get(book_id, n)
                if page.ocr_status == PageOCRStatus.DONE and not force:
                    ctx.page_done(True)  # resume: already done
                    continue
                t0 = time.time()
                stage = JobStage.RENDER
                try:
                    ctx.stage(stage, n)
                    img = pdf.render_page(n, self.cfg.render.dpi)
                    pdir = self.storage.page_dir(book_id, n)
                    Image.fromarray(img).save(pdir / "page.png")

                    def on_stage(s: str, _n=n) -> None:
                        nonlocal stage
                        stage = JobStage(s)
                        ctx.stage(stage, _n)

                    res = ocr_page(img, provider, self.cfg, n, on_stage)
                    Image.fromarray(res.preprocessed).save(pdir / "preprocessed.png")
                    Image.fromarray(res.layout_image).save(pdir / "layout.png")
                    stage = JobStage.QURAN_VERIFICATION
                    ctx.stage(stage, n)
                    had_correction = page.corrected_body is not None
                    page.raw_body, page.raw_footnotes = res.raw_body, res.raw_footnotes
                    page.layout = res.layout
                    page.flags = res.flags
                    page.stale_against_ocr = had_correction  # a human correction is kept, but flagged
                    page.text_source = TextSource.HUMAN_CORRECTED if had_correction else TextSource.RAW_OCR
                    page.ocr_meta = {
                        "ocr_provider": meta.provider,
                        "model_id": meta.model_id,
                        "model_revision": meta.revision,
                        "is_fake": meta.is_fake,
                        "pipeline_config_sha256": self.cfg.sha256(),
                        "app_version": __version__,
                        "processed_at": utcnow(),
                        "page_seconds": round(time.time() - t0, 2),
                        **res.ocr_meta,
                    }
                    self.analysis.analyze(page, book)
                    page.ocr_status, page.error = PageOCRStatus.DONE, None
                    if page.audio_status != PageAudioStatus.PENDING:
                        page.audio_status = PageAudioStatus.STALE
                    self.pages.save(page)
                    METRICS.observe("ocr_page_seconds", res.ocr_meta.get("seconds", 0.0))
                    ctx.page_done(True)
                except ProviderUnavailableError:
                    page.ocr_status, page.error = PageOCRStatus.FAILED, f"{stage}: provider unavailable"
                    self.pages.save(page)
                    METRICS.inc("page_failures_total", {"stage": str(stage)})
                    raise  # the engine is gone: stop the job instead of failing every page
                except Exception as e:
                    log.warning(
                        "page failed",
                        extra={"book_id": book_id, "page": n, "stage": str(stage), "error_type": type(e).__name__},
                    )
                    page.ocr_status, page.error = PageOCRStatus.FAILED, f"{stage}: {safe_error(e)}"
                    self.pages.save(page)
                    METRICS.inc("page_failures_total", {"stage": str(stage)})
                    ctx.page_done(False)
        self.analysis.infer_page_offset(self.books.get(book_id))
        return final_status(ctx.job.pages_done, ctx.job.pages_failed, len(pages))

    def _on_finish(self, job: Job) -> None:
        book = self.books.get(job.book_id)
        if not book:
            return
        c = self.pages.counts(job.book_id)
        if c["ocr_done"]:
            book.status = BookStatus.OCR_COMPLETED
        elif job.status == JobStatus.FAILED or c["ocr_failed"]:
            book.status = BookStatus.OCR_FAILED
        else:
            book.status = BookStatus.UPLOADED
        self.books.update(book)
