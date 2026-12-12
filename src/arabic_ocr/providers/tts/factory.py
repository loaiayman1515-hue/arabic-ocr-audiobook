from __future__ import annotations

from arabic_ocr.core.config import Settings
from arabic_ocr.providers.common import load_plugin_class
from arabic_ocr.providers.tts.base import TTSProvider


def create_tts_provider(settings: Settings) -> TTSProvider:
    name = settings.tts_provider
    if name == "mms_local":
        from arabic_ocr.providers.tts.implementations.mms_local import MMSLocalTTS

        return MMSLocalTTS(settings.tts_model_id, settings.tts_device, settings.tts_seed)
    if name == "gemini_api":
        from arabic_ocr.providers.tts.implementations.gemini_api import GeminiAPITTS

        return GeminiAPITTS(
            model_id=settings.tts_model_id,
            api_key=settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
            voice=settings.gemini_tts_voice,
            style=settings.gemini_tts_style,
            timeout_sec=settings.gemini_timeout_sec,
            min_request_interval_sec=settings.gemini_tts_min_interval_sec,
        )
    if name == "sonex_api":
        from arabic_ocr.providers.tts.implementations.sonex_api import SonexTTS

        return SonexTTS(
            api_key=settings.sonex_api_key.get_secret_value() if settings.sonex_api_key else None,
            voice_id=settings.sonex_voice_id,
            timeout_sec=settings.sonex_timeout_sec,
        )
    if name == "voxcpm_kaggle":
        from arabic_ocr.providers.tts.implementations.voxcpm_kaggle import VoxCPMKaggleTTS

        return VoxCPMKaggleTTS(
            base_url=settings.voxcpm_kaggle_url,
            api_token=settings.voxcpm_kaggle_token.get_secret_value() if settings.voxcpm_kaggle_token else None,
            timeout_sec=settings.voxcpm_kaggle_timeout_sec,
        )
    if name == "fake":
        from arabic_ocr.providers.tts.implementations.fake import FakeTTS

        return FakeTTS()
    cls = load_plugin_class(name)  # e.g. a future 3arab-TTS provider
    provider = cls(settings)
    if not isinstance(provider, TTSProvider):
        raise TypeError(f"{name} is not a TTSProvider")
    return provider
