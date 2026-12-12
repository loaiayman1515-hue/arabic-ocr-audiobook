"""Job bookkeeping shared by OCR and audiobook services: one active job per book, persisted status
and progress, cooperative cancellation, sanitized errors."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable

from arabic_ocr.core.exceptions import AppError, ConflictError, NotFoundError
from arabic_ocr.core.logging import get_logger
from arabic_ocr.core.metrics import METRICS
from arabic_ocr.domain.entities import Job, utcnow
from arabic_ocr.domain.enums import JobKind, JobStage, JobStatus
from arabic_ocr.infrastructure.jobs import JobRunner
from arabic_ocr.infrastructure.repositories import JobRepository

log = get_logger(__name__)


def safe_error(e: BaseException) -> str:
    """Client-safe description: application messages are safe by construction; anything else is
    reduced to its exception type (no paths, no document text)."""
    if isinstance(e, AppError):
        return f"{e.code}: {e.message}"
    return f"{type(e).__name__}"


class JobContext:
    """Handed to a running job: progress updates and cancellation."""

    def __init__(self, job: Job, repo: JobRepository, cancel: threading.Event):
        self.job, self.repo, self.cancel = job, repo, cancel

    @property
    def cancelled(self) -> bool:
        return self.cancel.is_set()

    def stage(self, stage: JobStage | str, page: int | None = None) -> None:
        self.job.stage = JobStage(stage)
        if page is not None:
            self.job.current_page = page
        self.repo.save(self.job)

    def page_done(self, ok: bool) -> None:
        if ok:
            self.job.pages_done += 1
        else:
            self.job.pages_failed += 1
        self.repo.save(self.job)


class JobManager:
    def __init__(self, repo: JobRepository, runner: JobRunner):
        self.repo, self.runner = repo, runner
        self._submit_lock = threading.Lock()

    def create_and_submit(
        self,
        book_id: str,
        kind: JobKind,
        pages: list[int],
        params: dict,
        body: Callable[[JobContext], JobStatus],
        on_finish: Callable[[Job], None] | None = None,
    ) -> Job:
        with self._submit_lock:
            active = self.repo.active_for_book(book_id)
            if active:
                raise ConflictError(f"Job {active.job_id} ({active.kind}) is still {active.status} for this book.")
            job = Job(job_id=uuid.uuid4().hex, book_id=book_id, kind=kind, pages=pages, params=params)
            self.repo.add(job)

        def run(cancel: threading.Event) -> None:
            job.status, job.started_at = JobStatus.RUNNING, utcnow()
            self.repo.save(job)
            ctx = JobContext(job, self.repo, cancel)
            log.info(
                "job started", extra={"job_id": job.job_id, "book_id": book_id, "kind": str(kind), "pages": len(pages)}
            )
            try:
                status = body(ctx)
                job.status = JobStatus.CANCELLED if ctx.cancelled and status != JobStatus.FAILED else status
            except Exception as e:
                log.exception("job failed", extra={"job_id": job.job_id, "kind": str(kind)})
                job.status, job.error = JobStatus.FAILED, safe_error(e)
            if job.status == JobStatus.FAILED:
                METRICS.inc("job_failures_total", {"kind": str(kind)})
            job.finished_at = utcnow()
            self.repo.save(job)
            if on_finish:
                try:
                    on_finish(job)
                except Exception:
                    log.exception("job finish hook failed", extra={"job_id": job.job_id})
            log.info(
                "job finished",
                extra={
                    "job_id": job.job_id,
                    "status": str(job.status),
                    "pages_done": job.pages_done,
                    "pages_failed": job.pages_failed,
                },
            )

        self.runner.submit(job.job_id, run)
        return self.repo.get(job.job_id) or job

    def get(self, job_id: str) -> Job:
        job = self.repo.get(job_id)
        if not job:
            raise NotFoundError("Job not found.")
        return job

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if not job.status.is_active:
            raise ConflictError(f"Job is already {job.status}.")
        self.runner.cancel(job_id)
        return self.get(job_id)


def final_status(done: int, failed: int, total: int) -> JobStatus:
    if total == 0 or failed == 0:
        return JobStatus.SUCCEEDED
    return JobStatus.FAILED if done == 0 else JobStatus.PARTIALLY_SUCCEEDED
