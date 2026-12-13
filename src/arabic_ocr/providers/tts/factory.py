"""TTS provider selection (narration only). Names live in `providers/catalog.py`; each class builds
itself from the settings (`from_settings`). A plugin "package.module:ClassName" is also accepted."""

from __future__ import annotations

from arabic_ocr.core.config import Settings
from arabic_ocr.providers.common import create_provider
from arabic_ocr.providers.tts.base import TTSProvider


def create_tts_provider(settings: Settings) -> TTSProvider:
    return create_provider("tts", settings.tts_provider, TTSProvider, settings)
