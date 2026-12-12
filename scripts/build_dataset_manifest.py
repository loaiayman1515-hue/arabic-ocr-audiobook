"""Export human-VERIFIED pages of one book from the backend database into a versioned dataset:
data/datasets/<name>/<version>/{images,texts}/ + data/manifests/<name>-<version>.json.

    python scripts/build_dataset_manifest.py --data-dir var/data --book-id <id> --name uyun-gt --version v1

Only pages with `verified_ground_truth = true` are exported; the reference text is the human-corrected
body text of the page (what CER/WER compare the OCR output against)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from arabic_ocr.domain.entities import utcnow
from arabic_ocr.infrastructure.db import Database
from arabic_ocr.infrastructure.repositories import BookRepository, PageRepository
from arabic_ocr.mlops.datasets import DatasetManifest, ManifestItem, assign_split, sha256_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--book-id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()

    db = Database(a.data_dir / "app.db")
    book = BookRepository(db).get(a.book_id)
    if not book:
        print("book not found")
        return 1
    pages = [p for p in PageRepository(db).list(a.book_id) if p.verified_ground_truth and p.corrected_body]
    if not pages:
        print("no verified pages: mark corrected pages with verified_ground_truth=true first")
        return 2
    ds_dir = a.out / "datasets" / a.name / a.version
    manifest_path = a.out / "manifests" / f"{a.name}-{a.version}.json"
    if manifest_path.exists():
        print(f"{manifest_path} exists: versions are immutable, choose a new --version")
        return 3
    (ds_dir / "images").mkdir(parents=True, exist_ok=True)
    (ds_dir / "texts").mkdir(parents=True, exist_ok=True)
    items = []
    for p in pages:
        src = a.data_dir / "books" / a.book_id / "pages" / f"{p.page_number:04d}" / "page.png"
        if not src.exists():
            print(f"page {p.page_number}: image missing, skipped")
            continue
        img = ds_dir / "images" / f"page_{p.page_number:04d}.png"
        txt = ds_dir / "texts" / f"page_{p.page_number:04d}.txt"
        shutil.copyfile(src, img)
        txt.write_text(p.corrected_body, encoding="utf-8")
        rel = Path("..") / "datasets" / a.name / a.version
        items.append(
            ManifestItem(
                page_number=p.page_number,
                split=assign_split(book.sha256, p.page_number),
                image=str(rel / "images" / img.name),
                image_sha256=sha256_file(img),
                text=str(rel / "texts" / txt.name),
                text_sha256=sha256_file(txt),
                reviewer=p.corrected_by,
                verified_at=p.corrected_at,
            )
        )
    m = DatasetManifest(
        name=a.name,
        version=a.version,
        created_at=utcnow(),
        source_book_sha256=book.sha256,
        source_title=book.title,
        items=items,
    )
    m.manifest_sha256 = m.compute_hash()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(m.model_dump_json(indent=1), encoding="utf-8")
    print(f"wrote {manifest_path} with {len(items)} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
