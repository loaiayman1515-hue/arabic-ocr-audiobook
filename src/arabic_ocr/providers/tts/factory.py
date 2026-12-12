from __future__ import annotations

from arabic_ocr.core.config import Settings
from arabic_ocr.providers.common import load_plugin_class
from arabic_ocr.providers.tts.base import TTSProvider


def create_tts_provider(settings: Settings) -> TTSProvider:
    name = settings.tts_provider
    if name == "mms_local":
        from arabic_ocr.providers.tts.implementations.mms_local import MMSLocalTTS

        return MMSLocalTTS(settings.tts_model_id, settings.tts_device, settings.tts_seed)
    if name == "fake":
        from arabic_ocr.providers.tts.implementations.fake import FakeTTS

        return FakeTTS()
    cls = load_plugin_class(name)  # e.g. a future 3arab-TTS provider
    provider = cls(settings)
    if not isinstance(provider, TTSProvider):
        raise TypeError(f"{name} is not a TTSProvider")
    return provider
