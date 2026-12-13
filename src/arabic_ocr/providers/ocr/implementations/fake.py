"""Fake OCR for tests and demos. Returns prepared text per (page, region); metadata says it is
fake so its output can never be mistaken for a real OCR result."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.ocr.base import OCRLine, OCROutput, OCRProvider


class FakeOCR(OCRProvider):
    name = "fake"

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(texts_dir=settings.fake_ocr_texts_dir)

    def __init__(
        self,
        texts: dict[tuple[int, str], str] | None = None,
        texts_dir: Path | None = None,
        default_text: str = "",
        healthy: bool = True,
        fail_pages: set[int] | None = None,
    ):
        self.texts = dict(texts or {})
        if texts_dir:  # files page_0012_body.txt / page_0012_footnotes.txt
            for f in Path(texts_dir).glob("page_*_*.txt"):
                _, num, region = f.stem.split("_", 2)
                self.texts[(int(num), region)] = f.read_text(encoding="utf-8")
        self.default_text = default_text
        self.healthy = healthy
        self.fail_pages = set(fail_pages or ())
        self.calls: list[tuple[int | None, str]] = []

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="Fake OCR (tests only)",
            family="ocr",
            provider=self.name,
            model_id="fake",
            is_fake=True,
            notes="Returns prepared text; not a model.",
        )

    def health(self) -> ProviderHealth:
        return ProviderHealth(self.healthy, "fake provider" if self.healthy else "fake provider set unhealthy")

    def load(self) -> None:
        if not self.healthy:
            raise ProviderUnavailableError("Fake OCR set unhealthy.", "ocr")

    def recognize(self, image_rgb: np.ndarray, *, page_number: int | None = None, region: str = "body") -> OCROutput:
        self.calls.append((page_number, region))
        if not self.healthy:
            raise ProviderUnavailableError("Fake OCR set unhealthy.", "ocr")
        if page_number in self.fail_pages:
            raise RuntimeError("simulated OCR crash")
        text = self.texts.get((page_number, region), self.default_text if region == "body" else "")
        return OCROutput(text=text, lines=[OCRLine(ln) for ln in text.split("\n")], seconds=0.0)
