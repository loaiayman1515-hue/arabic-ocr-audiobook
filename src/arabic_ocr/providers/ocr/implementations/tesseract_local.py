"""Tesseract (CPU) baseline. NOT part of the audited notebook and NOT evaluated: it exists so the
pipeline can be run end-to-end on a machine without a GPU. Expect much lower quality than Nuqta,
especially on diacritized classical text. Never report its output as the project's OCR quality."""

from __future__ import annotations

import shutil
import time

import numpy as np

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.ocr.base import OCRLine, OCROutput, OCRProvider


class TesseractLocalOCR(OCRProvider):
    name = "tesseract_local"

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(settings.tesseract_lang)

    def __init__(self, lang: str = "ara"):
        self.lang = lang
        self._ok: bool | None = None
        self._detail = ""
        self._version = None

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="Tesseract (CPU baseline)",
            family="ocr",
            provider=self.name,
            model_id=f"tesseract:{self.lang}",
            version=self._version,
            runtime="tesseract binary + pytesseract, CPU",
            input_format="RGB image",
            config={"lang": self.lang, "psm": 6},
            notes="Development baseline; not evaluated; not from the notebook.",
        )

    def load(self) -> None:
        h = self.health()
        if not h.ok:
            raise ProviderUnavailableError("Tesseract is not available.", "ocr")

    def health(self) -> ProviderHealth:
        if self._ok is None:
            try:
                import pytesseract

                if not shutil.which("tesseract"):
                    raise RuntimeError("tesseract binary not found")
                if self.lang not in pytesseract.get_languages(config=""):
                    raise RuntimeError(f"language data '{self.lang}' not installed")
                self._version = str(pytesseract.get_tesseract_version())
                self._ok, self._detail = True, f"tesseract {self._version}"
            except Exception as e:
                self._ok, self._detail = False, f"{type(e).__name__}: {e}"
        return ProviderHealth(bool(self._ok), self._detail)

    def recognize(self, image_rgb: np.ndarray, *, page_number: int | None = None, region: str = "body") -> OCROutput:
        if not self.health().ok:
            raise ProviderUnavailableError("Tesseract is not available.", "ocr")
        import pytesseract

        t0 = time.time()
        text = pytesseract.image_to_string(image_rgb, lang=self.lang, config="--psm 6").strip()
        return OCROutput(
            text=text,
            lines=[OCRLine(ln) for ln in text.split("\n")],
            flags=["baseline_engine_not_evaluated"],
            seconds=round(time.time() - t0, 1),
        )
