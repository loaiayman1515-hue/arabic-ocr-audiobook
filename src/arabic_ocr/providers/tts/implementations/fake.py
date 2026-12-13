"""Fake TTS for tests: a quiet tone whose length grows with the text. Metadata marks it as fake;
it is not speech and must never be presented as narration quality."""

from __future__ import annotations

import numpy as np

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.tts.base import AudioClip, TTSProvider


class FakeTTS(TTSProvider):
    name = "fake"
    max_chars = 200

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls()

    def __init__(self, sample_rate: int = 16000, healthy: bool = True, sec_per_char: float = 0.02):
        self.sr, self.healthy, self.sec_per_char = sample_rate, healthy, sec_per_char
        self.calls: list[str] = []

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="Fake TTS (tests only)",
            family="tts",
            provider=self.name,
            model_id="fake",
            is_fake=True,
            notes="Sine tone, not speech.",
        )

    def health(self) -> ProviderHealth:
        return ProviderHealth(self.healthy, "fake provider")

    def load(self) -> None:
        if not self.healthy:
            raise ProviderUnavailableError("Fake TTS set unhealthy.", "tts")

    def synthesize(self, text: str) -> AudioClip | None:
        if not self.healthy:
            raise ProviderUnavailableError("Fake TTS set unhealthy.", "tts")
        self.calls.append(text)
        if not text.strip():
            return None
        n = max(1, int(self.sr * max(0.2, len(text) * self.sec_per_char)))
        t = np.arange(n) / self.sr
        return AudioClip((0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), self.sr)
