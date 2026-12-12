"""OCR provider selection from settings. Built-in names or a plugin 'package.module:ClassName'
(the plugin class receives the Settings object)."""

from __future__ import annotations

from arabic_ocr.core.config import Settings
from arabic_ocr.providers.common import load_plugin_class
from arabic_ocr.providers.ocr.base import OCRProvider


def create_ocr_provider(settings: Settings) -> OCRProvider:
    name = settings.ocr_provider
    if name == "nuqta_local":
        from arabic_ocr.providers.ocr.implementations.nuqta_local import NuqtaLocalOCR

        return NuqtaLocalOCR(
            settings.ocr_model_id,
            settings.ocr_model_revision,
            settings.ocr_device,
            settings.ocr_dtype,
            settings.ocr_max_new_tokens,
            settings.ocr_prompt,
        )
    if name == "remote_http":
        from arabic_ocr.providers.ocr.implementations.remote_http import RemoteHttpOCR

        token = settings.ocr_remote_token.get_secret_value() if settings.ocr_remote_token else None
        return RemoteHttpOCR(settings.ocr_remote_url or "", token, settings.ocr_remote_timeout_sec)
    if name == "gemini_api":
        from arabic_ocr.providers.ocr.implementations.gemini_api import GeminiAPI

        return GeminiAPI(
            settings.ocr_gemini_model_id,
            settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
            settings.ocr_prompt,
            settings.gemini_timeout_sec,
        )
    if name == "tesseract_local":
        from arabic_ocr.providers.ocr.implementations.tesseract_local import TesseractLocalOCR

        return TesseractLocalOCR(settings.tesseract_lang)
    if name == "fake":
        from arabic_ocr.providers.ocr.implementations.fake import FakeOCR

        return FakeOCR(texts_dir=settings.fake_ocr_texts_dir)
    cls = load_plugin_class(name)
    provider = cls(settings)
    if not isinstance(provider, OCRProvider):
        raise TypeError(f"{name} is not an OCRProvider")
    return provider
