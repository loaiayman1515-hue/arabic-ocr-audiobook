"""The provider catalog: every built-in engine, by family and name, in ONE place.

Each entry maps the name used in configuration (`OCR_PROVIDER`, `TTS_PROVIDER`,
`RECITATION_PROVIDER`) to the class that implements it, as a lazy "module:Class" string, so heavy
dependencies (torch, transformers ...) are imported only when that engine is selected.

To add an engine:
  1. write a class that subclasses the family's base interface (`providers/<family>/base.py`)
     and implements `from_settings(settings, **context)`;
  2. add one line below.
Nothing else changes: settings validation, the factories, `/models` and the services all read this
table. An engine that lives outside this package needs no entry at all: configure it as
"package.module:ClassName" (see `docs/EXTENDING.md`).

This module holds data only (no imports), so `core.config` can validate names against it without
an import cycle."""

from __future__ import annotations

_PKG = "arabic_ocr.providers"

OCR_PROVIDERS: dict[str, str] = {
    "gemini_api": f"{_PKG}.ocr.implementations.gemini_api:GeminiAPI",
    "nuqta_local": f"{_PKG}.ocr.implementations.nuqta_local:NuqtaLocalOCR",
    "remote_http": f"{_PKG}.ocr.implementations.remote_http:RemoteHttpOCR",
    "tesseract_local": f"{_PKG}.ocr.implementations.tesseract_local:TesseractLocalOCR",
    "fake": f"{_PKG}.ocr.implementations.fake:FakeOCR",
}

TTS_PROVIDERS: dict[str, str] = {
    "voxcpm_kaggle": f"{_PKG}.tts.implementations.voxcpm_kaggle:VoxCPMKaggleTTS",
    "gemini_api": f"{_PKG}.tts.implementations.gemini_api:GeminiAPITTS",
    "sonex_api": f"{_PKG}.tts.implementations.sonex_api:SonexTTS",
    "mms_local": f"{_PKG}.tts.implementations.mms_local:MMSLocalTTS",
    "fake": f"{_PKG}.tts.implementations.fake:FakeTTS",
}

RECITATION_PROVIDERS: dict[str, str] = {
    "everyayah": f"{_PKG}.recitation.implementations.everyayah:EveryAyahRecitation",
    "local_directory": f"{_PKG}.recitation.implementations.local_directory:LocalDirectoryRecitation",
    "fake": f"{_PKG}.recitation.implementations.fake:FakeRecitation",
}

CATALOG: dict[str, dict[str, str]] = {
    "ocr": OCR_PROVIDERS,
    "tts": TTS_PROVIDERS,
    "recitation": RECITATION_PROVIDERS,
}
