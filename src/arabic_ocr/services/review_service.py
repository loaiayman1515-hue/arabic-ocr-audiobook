"""Human review: Quran decisions (persisted, guarded, never automatic) and page-text corrections
(raw OCR kept; analysis re-run; audio marked stale; optional ground-truth flag for evaluation)."""

from __future__ import annotations

from arabic_ocr.core.exceptions import ConflictError, NotFoundError
from arabic_ocr.domain.entities import Book, Page, QuranDecisionRecord, utcnow
from arabic_ocr.domain.enums import PageAudioStatus, PageOCRStatus, TextSource
from arabic_ocr.domain.quran.classifier import expectation_for, normalize_decision
from arabic_ocr.infrastructure.repositories import BookRepository, DecisionRepository, JobRepository, PageRepository
from arabic_ocr.pipelines.ocr.page_pipeline import all_quran_records
from arabic_ocr.services.analysis_service import REVIEWABLE, AnalysisService


class ReviewService:
    def __init__(
        self,
        books: BookRepository,
        pages: PageRepository,
        decisions: DecisionRepository,
        jobs: JobRepository,
        analysis: AnalysisService,
    ):
        self.books, self.pages, self.decisions, self.jobs, self.analysis = books, pages, decisions, jobs, analysis

    # --- helpers --------------------------------------------------------------------------------
    def _book(self, book_id: str) -> Book:
        b = self.books.get(book_id)
        if not b:
            raise NotFoundError("Book not found.")
        return b

    def _page(self, book_id: str, page_number: int, need_ocr: bool = True) -> Page:
        p = self.pages.get(book_id, page_number)
        if not p:
            b = self._book(book_id)
            if 1 <= page_number <= b.page_count:
                if need_ocr:
                    raise ConflictError("This page has not been processed by OCR yet.")
                self.pages.ensure(book_id, [page_number])
                return self.pages.get(book_id, page_number)
            raise NotFoundError("Page not found.")
        if need_ocr and p.ocr_status != PageOCRStatus.DONE:
            raise ConflictError("This page has not been processed by OCR yet.")
        return p

    def _no_active_job(self, book_id: str) -> None:
        j = self.jobs.active_for_book(book_id)
        if j:
            raise ConflictError(f"A {j.kind} job is running for this book; try again when it finishes.")

    # --- Quran passages ---------------------------------------------------------------------------
    def passages(
        self, book_id: str, page: int | None = None, review_status: str | None = None, classification: str | None = None
    ) -> list[dict]:
        self._book(book_id)
        analyses = self.analysis.classified_book_analyses(book_id)
        items = []
        for p in sorted(analyses):
            if page is not None and p != page:
                continue
            for region, r, _ in all_quran_records(analyses[p]):
                if r.get("classification") not in REVIEWABLE and not r.get("decision"):
                    continue  # only reviewable ﴿ ﴾ candidates (or ones a human already decided)
                if review_status and r.get("review_status") != review_status:
                    continue
                if classification and r.get("classification") != classification:
                    continue
                items.append({**r, "page_number": p, "region": region})
        return items

    def passage(self, book_id: str, passage_id: str) -> dict:
        for item in self.passages(book_id):
            if item["passage_id"] == passage_id:
                return item
        # a passage that is not reviewable (e.g. unbracketed / not found) cannot receive decisions
        raise NotFoundError("Quran passage not found.")

    def decide(self, book_id: str, passage_id: str, decision: str, reviewer: str, note: str | None) -> dict:
        self._no_active_job(book_id)
        current = self.passage(book_id, passage_id)
        d = normalize_decision(decision, self.analysis.qi)
        exp_ayahs, exp_start = expectation_for(current)
        self.decisions.add(
            QuranDecisionRecord(
                book_id=book_id,
                passage_id=passage_id,
                decision=d,
                reviewer=reviewer.strip(),
                note=note,
                expected_ayahs=exp_ayahs,
                expected_start=exp_start,
            )
        )
        page = self._page(book_id, current["page_number"])
        self.analysis.refresh_quran_status(page, self.analysis.active_decisions(book_id))
        if page.audio_status in (PageAudioStatus.COMPLETE, PageAudioStatus.INCOMPLETE):
            page.audio_status = PageAudioStatus.STALE
        self.pages.save(page)
        return self.passage(book_id, passage_id)

    def decision_history(self, book_id: str, passage_id: str) -> list[QuranDecisionRecord]:
        self._book(book_id)
        hist = self.decisions.history(book_id, passage_id)
        if not hist:
            self.passage(book_id, passage_id)  # 404 if the passage does not exist either
        return hist

    # --- pages / text -------------------------------------------------------------------------------
    def page(self, book_id: str, page_number: int) -> Page:
        p = self._page(book_id, page_number)
        self.analysis.refresh_quran_status(p, self.analysis.active_decisions(book_id))
        return p

    def correct_text(
        self, book_id: str, page_number: int, body: str, footnotes: str, verified: bool, reviewer: str
    ) -> Page:
        self._no_active_job(book_id)
        book = self._book(book_id)
        p = self._page(book_id, page_number)
        p.corrected_body, p.corrected_footnotes = body, footnotes
        p.text_source = TextSource.HUMAN_CORRECTED
        p.verified_ground_truth = verified
        p.corrected_by, p.corrected_at = reviewer.strip(), utcnow()
        p.stale_against_ocr = False
        self.analysis.analyze(p, book)
        if p.audio_status != PageAudioStatus.PENDING:
            p.audio_status = PageAudioStatus.STALE
        self.pages.save(p)
        return p
