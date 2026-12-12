"""Repositories over SQLite. They hide storage details from the services."""

from __future__ import annotations

import json
from dataclasses import fields

from arabic_ocr.domain.entities import Book, Job, Page, QuranDecisionRecord, utcnow
from arabic_ocr.domain.enums import (
    BookStatus,
    JobKind,
    JobStage,
    JobStatus,
    PageAudioStatus,
    PageOCRStatus,
    PageQuranStatus,
    TextSource,
)
from arabic_ocr.infrastructure.db import Database


def _dumps(o) -> str:
    return json.dumps(o, ensure_ascii=False, default=str)


class BookRepository:
    def __init__(self, db: Database):
        self.db = db

    def add(self, b: Book) -> None:
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO books VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    b.book_id,
                    b.title,
                    b.filename,
                    b.page_count,
                    b.sha256,
                    b.size_bytes,
                    str(b.status),
                    b.printed_page_offset,
                    b.inferred_page_offset,
                    b.created_at,
                    b.updated_at,
                ),
            )

    def get(self, book_id: str) -> Book | None:
        rows = self.db.query("SELECT * FROM books WHERE book_id=?", (book_id,))
        return self._row(rows[0]) if rows else None

    def list(self, limit: int, offset: int) -> tuple[list[Book], int]:
        rows = self.db.query("SELECT * FROM books ORDER BY created_at DESC, book_id LIMIT ? OFFSET ?", (limit, offset))
        total = self.db.query("SELECT COUNT(*) AS n FROM books")[0]["n"]
        return [self._row(r) for r in rows], int(total)

    def update(self, b: Book) -> None:
        b.updated_at = utcnow()
        with self.db.tx() as c:
            c.execute(
                "UPDATE books SET title=?, status=?, printed_page_offset=?, inferred_page_offset=?, updated_at=? "
                "WHERE book_id=?",
                (b.title, str(b.status), b.printed_page_offset, b.inferred_page_offset, b.updated_at, b.book_id),
            )

    def delete(self, book_id: str) -> None:
        with self.db.tx() as c:
            c.execute("DELETE FROM books WHERE book_id=?", (book_id,))

    @staticmethod
    def _row(r) -> Book:
        return Book(
            book_id=r["book_id"],
            title=r["title"],
            filename=r["filename"],
            page_count=r["page_count"],
            sha256=r["sha256"],
            size_bytes=r["size_bytes"],
            status=BookStatus(r["status"]),
            printed_page_offset=r["printed_page_offset"],
            inferred_page_offset=r["inferred_page_offset"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )


_PAGE_JSON = {
    "layout": "layout_json",
    "ocr_meta": "ocr_meta_json",
    "analysis": "analysis_json",
    "manifest": "manifest_json",
    "audio_meta": "audio_meta_json",
    "flags": "flags_json",
}


class PageRepository:
    def __init__(self, db: Database):
        self.db = db

    def ensure(self, book_id: str, page_numbers: list[int]) -> None:
        now = utcnow()
        with self.db.tx() as c:
            c.executemany(
                "INSERT OR IGNORE INTO pages (book_id, page_number, ocr_status, quran_status, audio_status, "
                "text_source, updated_at) VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        book_id,
                        p,
                        str(PageOCRStatus.PENDING),
                        str(PageQuranStatus.NONE),
                        str(PageAudioStatus.PENDING),
                        str(TextSource.RAW_OCR),
                        now,
                    )
                    for p in page_numbers
                ],
            )

    def get(self, book_id: str, page_number: int) -> Page | None:
        rows = self.db.query("SELECT * FROM pages WHERE book_id=? AND page_number=?", (book_id, page_number))
        return self._row(rows[0]) if rows else None

    def list(self, book_id: str, limit: int = 100000, offset: int = 0, ocr_status: str | None = None) -> list[Page]:
        sql, params = "SELECT * FROM pages WHERE book_id=?", [book_id]
        if ocr_status:
            sql += " AND ocr_status=?"
            params.append(ocr_status)
        sql += " ORDER BY page_number LIMIT ? OFFSET ?"
        params += [limit, offset]
        return [self._row(r) for r in self.db.query(sql, tuple(params))]

    def save(self, p: Page) -> None:
        p.updated_at = utcnow()
        cols = [f.name for f in fields(Page) if f.name not in ("book_id", "page_number")]
        values, names = [], []
        for name in cols:
            v = getattr(p, name)
            if name in _PAGE_JSON:
                names.append(_PAGE_JSON[name])
                values.append(_dumps(v))
            else:
                names.append(name)
                values.append(int(v) if isinstance(v, bool) else (str(v) if hasattr(v, "value") else v))
        with self.db.tx() as c:
            c.execute(
                f"UPDATE pages SET {', '.join(f'{n}=?' for n in names)} WHERE book_id=? AND page_number=?",
                (*values, p.book_id, p.page_number),
            )

    def counts(self, book_id: str) -> dict[str, int]:
        r = self.db.query(
            "SELECT SUM(ocr_status='done') AS ocr_done, SUM(ocr_status='failed') AS ocr_failed, "
            "SUM(quran_status='pending_review') AS quran_pending, SUM(audio_status='complete') AS audio_complete, "
            "COUNT(*) AS n FROM pages WHERE book_id=?",
            (book_id,),
        )[0]
        return {k: int(r[k] or 0) for k in r.keys()}  # noqa: SIM118 (sqlite3.Row iterates values)

    @staticmethod
    def _row(r) -> Page:
        kw = {}
        for f in fields(Page):
            if f.name in _PAGE_JSON:
                kw[f.name] = json.loads(r[_PAGE_JSON[f.name]])
            else:
                kw[f.name] = r[f.name]
        kw["ocr_status"] = PageOCRStatus(kw["ocr_status"])
        kw["quran_status"] = PageQuranStatus(kw["quran_status"])
        kw["audio_status"] = PageAudioStatus(kw["audio_status"])
        kw["text_source"] = TextSource(kw["text_source"])
        kw["verified_ground_truth"] = bool(kw["verified_ground_truth"])
        kw["stale_against_ocr"] = bool(kw["stale_against_ocr"])
        return Page(**kw)


class JobRepository:
    def __init__(self, db: Database):
        self.db = db

    def add(self, j: Job) -> None:
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    j.job_id,
                    j.book_id,
                    str(j.kind),
                    str(j.status),
                    j.stage and str(j.stage),
                    _dumps(j.pages),
                    j.pages_done,
                    j.pages_failed,
                    j.current_page,
                    _dumps(j.params),
                    j.error,
                    j.created_at,
                    j.started_at,
                    j.finished_at,
                ),
            )

    def save(self, j: Job) -> None:
        with self.db.tx() as c:
            c.execute(
                "UPDATE jobs SET status=?, stage=?, pages_done=?, pages_failed=?, current_page=?, error=?, "
                "started_at=?, finished_at=? WHERE job_id=?",
                (
                    str(j.status),
                    j.stage and str(j.stage),
                    j.pages_done,
                    j.pages_failed,
                    j.current_page,
                    j.error,
                    j.started_at,
                    j.finished_at,
                    j.job_id,
                ),
            )

    def get(self, job_id: str) -> Job | None:
        rows = self.db.query("SELECT * FROM jobs WHERE job_id=?", (job_id,))
        return self._row(rows[0]) if rows else None

    def list_for_book(self, book_id: str) -> list[Job]:
        return [
            self._row(r)
            for r in self.db.query(
                "SELECT * FROM jobs WHERE book_id=? ORDER BY created_at DESC, rowid DESC", (book_id,)
            )
        ]

    def active_for_book(self, book_id: str) -> Job | None:
        rows = self.db.query(
            "SELECT * FROM jobs WHERE book_id=? AND status IN ('queued','running') ORDER BY created_at DESC LIMIT 1",
            (book_id,),
        )
        return self._row(rows[0]) if rows else None

    def mark_interrupted(self) -> int:
        """Called at startup: jobs that were running when the process stopped."""
        with self.db.tx() as c:
            cur = c.execute(
                "UPDATE jobs SET status='interrupted', finished_at=?, "
                "error=COALESCE(error, 'process stopped before the job finished; re-submit to resume') "
                "WHERE status IN ('queued','running')",
                (utcnow(),),
            )
            return cur.rowcount

    @staticmethod
    def _row(r) -> Job:
        return Job(
            job_id=r["job_id"],
            book_id=r["book_id"],
            kind=JobKind(r["kind"]),
            status=JobStatus(r["status"]),
            stage=JobStage(r["stage"]) if r["stage"] else None,
            pages=json.loads(r["pages_json"]),
            pages_done=r["pages_done"],
            pages_failed=r["pages_failed"],
            current_page=r["current_page"],
            params=json.loads(r["params_json"]),
            error=r["error"],
            created_at=r["created_at"],
            started_at=r["started_at"],
            finished_at=r["finished_at"],
        )


class DecisionRepository:
    """Append-only history; the newest row per passage is the active decision."""

    def __init__(self, db: Database):
        self.db = db

    def add(self, d: QuranDecisionRecord) -> QuranDecisionRecord:
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO quran_decisions (book_id, passage_id, decision, reviewer, note, expected_ayahs, "
                "expected_start, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    d.book_id,
                    d.passage_id,
                    d.decision,
                    d.reviewer,
                    d.note,
                    d.expected_ayahs,
                    d.expected_start,
                    d.created_at,
                ),
            )
            d.id = cur.lastrowid
        return d

    def active(self, book_id: str) -> dict[str, QuranDecisionRecord]:
        rows = self.db.query(
            "SELECT * FROM quran_decisions WHERE id IN (SELECT MAX(id) FROM quran_decisions WHERE book_id=? "
            "GROUP BY passage_id)",
            (book_id,),
        )
        return {r["passage_id"]: self._row(r) for r in rows}

    def history(self, book_id: str, passage_id: str) -> list[QuranDecisionRecord]:
        return [
            self._row(r)
            for r in self.db.query(
                "SELECT * FROM quran_decisions WHERE book_id=? AND passage_id=? ORDER BY id DESC", (book_id, passage_id)
            )
        ]

    @staticmethod
    def _row(r) -> QuranDecisionRecord:
        return QuranDecisionRecord(
            id=r["id"],
            book_id=r["book_id"],
            passage_id=r["passage_id"],
            decision=r["decision"],
            reviewer=r["reviewer"],
            note=r["note"],
            expected_ayahs=r["expected_ayahs"],
            expected_start=r["expected_start"],
            created_at=r["created_at"],
        )
