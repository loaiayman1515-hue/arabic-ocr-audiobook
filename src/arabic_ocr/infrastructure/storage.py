"""File storage for binary artifacts (source PDF, page images, audio). Paths never leave the
service layer: the API streams files, it never reveals server paths."""

from __future__ import annotations

import shutil
from pathlib import Path


class LocalStorage:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # --- layout ---------------------------------------------------------------------------
    def book_dir(self, book_id: str) -> Path:
        return self.root / "books" / book_id

    def source_pdf(self, book_id: str) -> Path:
        return self.book_dir(book_id) / "source.pdf"

    def page_dir(self, book_id: str, page: int) -> Path:
        d = self.book_dir(book_id) / "pages" / f"{page:04d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def audio_dir(self, book_id: str) -> Path:
        d = self.book_dir(book_id) / "audio"
        (d / "segments").mkdir(parents=True, exist_ok=True)
        return d

    def cache_dir(self, name: str) -> Path:
        d = self.root / "cache" / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def tmp_dir(self) -> Path:
        d = self.root / "tmp"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # --- operations -------------------------------------------------------------------------
    def put_source(self, book_id: str, tmp_file: Path) -> Path:
        dest = self.source_pdf(book_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_file), dest)
        return dest

    def delete_book(self, book_id: str) -> None:
        shutil.rmtree(self.book_dir(book_id), ignore_errors=True)

    def writable(self) -> bool:
        try:
            probe = self.tmp_dir() / ".probe"
            probe.write_text("ok")
            probe.unlink()
            return True
        except OSError:
            return False
