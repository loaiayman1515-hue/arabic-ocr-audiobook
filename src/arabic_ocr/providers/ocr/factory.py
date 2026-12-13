"""OCR provider selection. Names live in `providers/catalog.py`; each class builds itself from the
settings (`from_settings`). A plugin "package.module:ClassName" is also accepted."""

from __future__ import annotations

from arabic_ocr.core.config import Settings
from arabic_ocr.providers.common import create_provider
from arabic_ocr.providers.ocr.base import OCRProvider


def create_ocr_provider(settings: Settings) -> OCRProvider:
    return create_provider("ocr", settings.ocr_provider, OCRProvider, settings)
