"""Dataset manifests with content hashes (initial alternative to DVC; see docs/MLOPS.md).

Split assignment is deterministic: a seeded hash of `book_sha256:page`, so re-exporting never moves
a page between train / validation / test."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field

SPLITS = (("train", 0.7), ("validation", 0.15), ("test", 0.15))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def assign_split(book_sha256: str, page: int, seed: str = "v1") -> str:
    x = int(hashlib.sha256(f"{seed}:{book_sha256}:{page}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in SPLITS:
        acc += frac
        if x <= acc:
            return name
    return SPLITS[-1][0]


class ManifestItem(BaseModel):
    page_number: int
    split: str
    image: str
    image_sha256: str
    text: str
    text_sha256: str
    reviewer: str | None = None
    verified_at: str | None = None


class DatasetManifest(BaseModel):
    name: str
    version: str
    created_at: str
    source_book_sha256: str
    source_title: str | None = None
    split_seed: str = "v1"
    items: list[ManifestItem] = Field(default_factory=list)
    manifest_sha256: str = ""

    def compute_hash(self) -> str:
        payload = json.dumps(
            [i.model_dump() for i in sorted(self.items, key=lambda i: i.page_number)],
            sort_keys=True,
            ensure_ascii=False,
        )
        return sha256_text(payload)


def verify_manifest(manifest_path: Path) -> list[str]:
    """Returns a list of problems (empty = OK)."""
    m = DatasetManifest.model_validate_json(Path(manifest_path).read_text(encoding="utf-8"))
    base = Path(manifest_path).parent
    problems = []
    if m.compute_hash() != m.manifest_sha256:
        problems.append("manifest_sha256 does not match its items")
    for it in m.items:
        for rel, expected in ((it.image, it.image_sha256), (it.text, it.text_sha256)):
            f = base / rel
            if not f.exists():
                problems.append(f"missing file: {rel}")
            elif sha256_file(f) != expected:
                problems.append(f"hash mismatch: {rel}")
    return problems
