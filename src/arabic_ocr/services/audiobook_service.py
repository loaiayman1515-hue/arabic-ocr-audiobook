"""Audiobook workflow: consumes the CURRENT approved text and decisions, independent of which OCR
model produced the text. Per page: segments -> narration (TTS) / recitation (approved only) ->
page assembly; then the book merge (complete pages only by default)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from arabic_ocr.core.exceptions import ConflictError, NotFoundError, ProviderUnavailableError
from arabic_ocr.core.logging import get_logger
from arabic_ocr.domain.entities import Job
from arabic_ocr.domain.enums import BookStatus, JobKind, JobStage, JobStatus, PageAudioStatus, PageOCRStatus
from arabic_ocr.infrastructure.repositories import BookRepository, PageRepository
from arabic_ocr.infrastructure.storage import LocalStorage
from arabic_ocr.pipelines.audiobook.render import (
    PLAYABLE,
    READY,
    RenderContext,
    assemble_page,
    merge_book,
    render_segment,
)
from arabic_ocr.pipelines.audiobook.segments import ManifestBuilder
from arabic_ocr.pipelines.audiobook.text_prep import prepare_tts_text
from arabic_ocr.pipelines.config import PipelineConfig
from arabic_ocr.providers.recitation.base import RecitationSource
from arabic_ocr.providers.tts.base import TTSProvider
from arabic_ocr.services.analysis_service import AnalysisService
from arabic_ocr.services.job_manager import JobContext, JobManager, final_status, safe_error
from arabic_ocr.services.page_selection import parse_pages

log = get_logger(__name__)


class AudiobookService:
    def __init__(
        self,
        books: BookRepository,
        pages: PageRepository,
        storage: LocalStorage,
        jobs: JobManager,
        analysis: AnalysisService,
        cfg: PipelineConfig,
        lexicon: dict[str, str],
        tts: Callable[[], TTSProvider],
        recitation: Callable[[], RecitationSource],
        max_pages_per_job: int,
    ):
        self.books, self.pages, self.storage, self.jobs = books, pages, storage, jobs
        self.analysis, self.cfg, self.lexicon = analysis, cfg, lexicon
        self._tts, self._rec = tts, recitation
        self.max_pages_per_job = max_pages_per_job

    # --- helpers -----------------------------------------------------------------------------------
    def _ctx(self, book_id: str, voice_id: str | None = None) -> RenderContext:
        return RenderContext(
            self.storage.audio_dir(book_id),
            self._tts(),
            self._rec(),
            self.analysis.qi,
            self.cfg.audio,
            self.cfg.text_prep.tts_max_chars,
            voice_id,
            self.cfg.tts_guard,
        )

    def _prep(self, text: str):
        return prepare_tts_text(text, self.lexicon, self.cfg.text_prep.numbers_to_words)

    def _book(self, book_id: str):
        b = self.books.get(book_id)
        if not b:
            raise NotFoundError("Book not found.")
        return b

    # --- start jobs -----------------------------------------------------------------------------------
    def start(
        self, book_id: str, pages_spec: str | None, force: bool, include_incomplete: bool, voice_id: str | None = None
    ) -> Job:
        book = self._book(book_id)
        requested = parse_pages(pages_spec, book.page_count, self.max_pages_per_job)
        done = {p.page_number for p in self.pages.list(book_id, ocr_status=str(PageOCRStatus.DONE))}
        pages = [p for p in requested if p in done]
        if not pages:
            raise ConflictError("No selected page has finished OCR yet.")
        tts_provider = self._tts()
        available_voices = tts_provider.available_voices()
        if not voice_id and available_voices:
            voice_id = available_voices[0]["id"]
        if voice_id and available_voices and voice_id not in {voice["id"] for voice in available_voices}:
            raise ConflictError("Unknown voice selection for the configured TTS provider.")
        self._rec()
        _ = self.analysis.qi
        params = {
            "pages": pages_spec,
            "force": force,
            "include_incomplete_pages_in_book": include_incomplete,
            "voice_id": voice_id,
            "skipped_not_ocr": [p for p in requested if p not in done][:50],
        }
        prev = book.status
        book.status = BookStatus.AUDIO_RUNNING
        self.books.update(book)
        try:
            return self.jobs.create_and_submit(
                book_id,
                JobKind.AUDIOBOOK,
                pages,
                params,
                lambda ctx: self._run(book_id, pages, force, include_incomplete, ctx, voice_id),
                self._on_finish,
            )
        except Exception:
            book.status = prev
            self.books.update(book)
            raise

    def start_regenerate(self, book_id: str, segment_id: str) -> Job:
        self._book(book_id)
        page_no = self._segment_page(segment_id)
        page = self.pages.get(book_id, page_no)
        if not page or not any(s["segment_id"] == segment_id for s in page.manifest):
            raise NotFoundError("Segment not found.")
        tts = self._tts()
        self._rec()

        def body(ctx: JobContext) -> JobStatus:
            ctx.stage(JobStage.NARRATION, page_no)
            p = self.pages.get(book_id, page_no)
            seg = next(s for s in p.manifest if s["segment_id"] == segment_id)
            # Same narrator as the rest of the book: a regenerated segment must not switch voice.
            rctx = self._ctx(book_id, segment_voice(seg, tts))
            render_segment(seg, rctx, force=True)
            self._assemble(p, rctx, ctx)
            ctx.page_done(p.audio_status != PageAudioStatus.FAILED)
            self._merge(book_id, False, ctx)
            return JobStatus.SUCCEEDED if seg["status"] in (*PLAYABLE, "needs_review") else JobStatus.FAILED

        return self.jobs.create_and_submit(
            book_id, JobKind.REGENERATE_SEGMENT, [page_no], {"segment_id": segment_id}, body, self._on_finish
        )

    @staticmethod
    def _segment_page(segment_id: str) -> int:
        try:
            return int(segment_id[1:5])
        except ValueError as e:
            raise NotFoundError("Segment not found.") from e

    # --- job body ---------------------------------------------------------------------------------------
    def _run(
        self,
        book_id: str,
        pages: list[int],
        force: bool,
        include_incomplete: bool,
        ctx: JobContext,
        voice_id: str | None = None,
    ) -> JobStatus:
        analyses = self.analysis.classified_book_analyses(book_id)
        builder = ManifestBuilder(self.cfg, self.analysis.qi, self._prep)
        rctx = self._ctx(book_id, voice_id)
        for n in pages:
            if ctx.cancelled:
                break
            page = self.pages.get(book_id, n)
            try:
                ctx.stage(JobStage.SEGMENTS, n)
                segs = builder.build_page_manifest(analyses[n])
                if page.manifest and not force:  # keep rendered audio of unchanged segments (resume)
                    prev = {s["content_hash"]: s for s in page.manifest if s.get("content_hash")}
                    for s in segs:
                        o = prev.get(s["content_hash"])
                        if (
                            o
                            and o.get("status") in READY  # suspect / failed takes are generated again
                            and o.get("audio_file")
                            and s["type"] != "quran"
                            and o.get("tts_model") == rctx.tts_label
                            and (rctx.audio_dir / "segments" / o["audio_file"]).exists()
                        ):
                            s.update(
                                {
                                    k: o.get(k)
                                    for k in (
                                        "status",
                                        "audio_file",
                                        "duration_sec",
                                        "tts_model",
                                        "voice_id",
                                        "tts_checks",
                                        "rendered_at",
                                    )
                                }
                            )
                page.manifest = segs
                self.pages.save(page)
                for s in segs:
                    if ctx.cancelled:
                        break
                    ctx.stage(JobStage.RECITATION if s["type"] == "quran" else JobStage.NARRATION, n)
                    render_segment(s, rctx, force=force)
                    self.pages.save(page)  # checkpoint after every segment
                if ctx.cancelled:
                    break
                self._assemble(page, rctx, ctx)
                ctx.page_done(page.audio_status != PageAudioStatus.FAILED)
            except ProviderUnavailableError:
                page.audio_status, page.error = PageAudioStatus.FAILED, "provider unavailable"
                self.pages.save(page)
                raise
            except Exception as e:
                log.warning("audio page failed", extra={"book_id": book_id, "page": n, "error_type": type(e).__name__})
                page.audio_status, page.error = PageAudioStatus.FAILED, f"audio: {safe_error(e)}"
                self.pages.save(page)
                ctx.page_done(False)
        self._merge(book_id, include_incomplete, ctx)
        return final_status(ctx.job.pages_done, ctx.job.pages_failed, len(pages))

    def _assemble(self, page, rctx: RenderContext, ctx: JobContext) -> None:
        ctx.stage(JobStage.ASSEMBLY, page.page_number)
        st = assemble_page(page.page_number, page.manifest, rctx)
        page.audio_meta = st
        rendered = any(s["status"] in PLAYABLE for s in page.manifest)
        page.audio_status = (
            PageAudioStatus.COMPLETE
            if st["complete"]
            else (PageAudioStatus.INCOMPLETE if rendered or not page.manifest else PageAudioStatus.FAILED)
        )
        page.error = None
        self.pages.save(page)

    def _merge(self, book_id: str, include_incomplete: bool, ctx: JobContext) -> None:
        ctx.stage(JobStage.MERGE)
        nums = [p.page_number for p in self.pages.list(book_id) if p.audio_meta]
        res = merge_book(nums, self.storage.audio_dir(book_id), self.cfg.audio, include_incomplete)
        res["include_incomplete"] = include_incomplete
        (self.storage.audio_dir(book_id) / "merge.json").write_text(
            json.dumps(res, ensure_ascii=False), encoding="utf-8"
        )

    def _on_finish(self, job: Job) -> None:
        book = self.books.get(job.book_id)
        if not book:
            return
        pages = [p for p in self.pages.list(job.book_id) if p.audio_meta or p.audio_status == PageAudioStatus.FAILED]
        if not pages or all(p.audio_status == PageAudioStatus.FAILED for p in pages):
            book.status = BookStatus.AUDIO_FAILED if pages else BookStatus.OCR_COMPLETED
        elif all(p.audio_status == PageAudioStatus.COMPLETE for p in pages):
            book.status = BookStatus.AUDIO_COMPLETED
        else:
            book.status = BookStatus.AUDIO_PARTIAL
        self.books.update(book)

    # --- read side -------------------------------------------------------------------------------------
    def summary(self, book_id: str) -> dict:
        book = self._book(book_id)
        adir = self.storage.audio_dir(book_id)
        merge = (
            json.loads((adir / "merge.json").read_text(encoding="utf-8")) if (adir / "merge.json").exists() else None
        )
        pages = [p for p in self.pages.list(book_id) if p.audio_meta]
        attributions = sorted(
            {
                pl.get("attribution")
                for p in pages
                for s in p.manifest
                if s["type"] == "quran"
                for pl in ((s.get("recording") or {}).get("played") or [])
                if pl.get("attribution")
            }
        )
        status = {
            "audio_completed": "completed",
            "audio_partial": "partial",
            "audio_running": "running",
            "audio_failed": "failed",
        }.get(str(book.status), "not_started" if not pages else "partial")
        return {"book_id": book_id, "status": status, "pages": pages, "merge": merge, "attributions": attributions}

    def page_audio_file(self, book_id: str, page_number: int) -> Path:
        self._book(book_id)
        p = self.pages.get(book_id, page_number)
        if not p or not p.audio_meta:
            raise NotFoundError("No audio for this page yet.")
        adir = self.storage.audio_dir(book_id)
        f = adir / (p.audio_meta.get("mp3") or p.audio_meta["wav"])
        if not f.exists():
            raise NotFoundError("No audio for this page yet.")
        return f

    def book_audio_file(self, book_id: str) -> Path:
        self._book(book_id)
        adir = self.storage.audio_dir(book_id)
        m = adir / "merge.json"
        name = json.loads(m.read_text(encoding="utf-8")).get("file") if m.exists() else None
        if not name or not (adir / name).exists():
            raise NotFoundError("The audiobook has not been merged yet.")
        return adir / name

    def segments(self, book_id: str, page_number: int) -> list[dict]:
        self._book(book_id)
        p = self.pages.get(book_id, page_number)
        if not p:
            raise NotFoundError("Page not found.")
        if not p.manifest:
            raise ConflictError("Audio has not been built for this page yet.")
        return p.manifest


def segment_voice(seg: dict, tts: TTSProvider) -> str | None:
    """The voice a segment was rendered with. Newer segments store it; older ones only carry it at
    the end of their `tts_model` label ("provider:model:voice")."""
    if seg.get("voice_id"):
        return seg["voice_id"]
    voices = {v["id"] for v in tts.available_voices()}
    tail = (seg.get("tts_model") or "").rsplit(":", 1)[-1]
    return tail if tail in voices else None
