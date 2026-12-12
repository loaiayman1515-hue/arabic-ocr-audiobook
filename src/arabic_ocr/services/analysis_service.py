"""Page text analysis on stored pages: run the domain analysis on the CURRENT text (human
correction if present, raw OCR otherwise), apply persisted decisions, derive the page's Quran
review status, and infer the book's printed-page offset (audit D1)."""

from __future__ import annotations

from collections.abc import Callable

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.domain.entities import Book, Page
from arabic_ocr.domain.enums import PageOCRStatus, PageQuranStatus, QuranClass
from arabic_ocr.domain.page_numbers import infer_offset
from arabic_ocr.domain.quran.classifier import ActiveDecision
from arabic_ocr.domain.quran.index import QuranIndex
from arabic_ocr.infrastructure.repositories import BookRepository, DecisionRepository, PageRepository
from arabic_ocr.pipelines.config import PipelineConfig
from arabic_ocr.pipelines.ocr.page_pipeline import all_quran_records, analyze_page, classify_page, link_continuations

REVIEWABLE = (QuranClass.CONFIRMED, QuranClass.UNCERTAIN)


class AnalysisService:
    def __init__(
        self,
        books: BookRepository,
        pages: PageRepository,
        decisions: DecisionRepository,
        cfg: PipelineConfig,
        quran_index: Callable[[], QuranIndex | None],
    ):
        self.books, self.pages, self.decisions, self.cfg = books, pages, decisions, cfg
        self._qi = quran_index

    @property
    def qi(self) -> QuranIndex:
        qi = self._qi()
        if qi is None:
            raise ProviderUnavailableError("The Quran text (Tanzil) is not loaded.", "quran_text")
        return qi

    def active_decisions(self, book_id: str) -> dict[str, ActiveDecision]:
        return {
            pid: ActiveDecision(d.decision, d.expected_ayahs, d.expected_start)
            for pid, d in self.decisions.active(book_id).items()
        }

    def analyze(self, page: Page, book: Book) -> None:
        """Re-run analysis on the current text and refresh the Quran status (mutates `page`)."""
        a = analyze_page(
            page.current_body, page.current_footnotes, page.page_number, book.effective_page_offset, self.qi, self.cfg
        )
        page.analysis = a
        self.refresh_quran_status(page, self.active_decisions(book.book_id))

    def refresh_quran_status(self, page: Page, decisions: dict[str, ActiveDecision]) -> None:
        if not page.analysis:
            page.quran_status = PageQuranStatus.NONE
            return
        a = classify_page(page.analysis, decisions, self.cfg)
        recs = [r for _, r, _ in all_quran_records(a) if r.get("classification") in REVIEWABLE or r.get("decision")]
        if not recs:
            page.quran_status = PageQuranStatus.NONE
        elif any(r["review_status"] in ("pending_human_review", "leave_uncertain") for r in recs):
            page.quran_status = PageQuranStatus.PENDING_REVIEW
        else:
            page.quran_status = PageQuranStatus.REVIEWED

    def classified_book_analyses(self, book_id: str) -> dict[int, dict]:
        """All OCR'd pages, continuations linked across pages, decisions applied."""
        decisions = self.active_decisions(book_id)
        raw = {
            p.page_number: p.analysis
            for p in self.pages.list(book_id, ocr_status=str(PageOCRStatus.DONE))
            if p.analysis
        }
        linked = link_continuations(raw)
        for a in linked.values():
            classify_page(a, decisions, self.cfg)
        return linked

    def infer_page_offset(self, book: Book) -> bool:
        """If the uploader gave no offset, infer it from page-edge numbers on several pages and
        re-analyze pages where a number was kept. Returns True when something changed."""
        if book.printed_page_offset is not None:
            return False
        done = [p for p in self.pages.list(book.book_id, ocr_status=str(PageOCRStatus.DONE)) if p.analysis]
        obs = []
        for p in done:
            seen = list(p.analysis.get("page_number_candidates", []))
            if p.analysis.get("printed_page_number") is not None:
                seen.append(p.analysis["printed_page_number"])
            obs += [(p.page_number, n) for n in seen]
        off = infer_offset(obs, self.cfg.page_numbers.infer_offset_min_pages)
        if off is None or off == book.inferred_page_offset:
            return False
        book.inferred_page_offset = off
        self.books.update(book)
        for p in done:
            if p.analysis.get("page_number_candidates"):
                self.analyze(p, book)
                self.pages.save(p)
        return True
