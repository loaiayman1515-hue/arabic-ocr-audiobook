"""Fake recitation for tests: generated tones with SYNTHETIC word timings. Marked fake; never used
outside tests (it is not a recitation)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.recitation.base import RecitationAudio, RecitationSource, RecitationUnavailable

WORD_MS, GAP_MS, SR = 400, 100, 16000


class FakeRecitation(RecitationSource):
    name = "fake"
    reciter = "fake reciter (tests)"

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(_context["cache_dir"])

    def __init__(
        self,
        cache_dir: Path,
        n_words: Callable[[int, int], int] | None = None,
        missing: set[str] | None = None,
        timing_word_delta: int = 0,
    ):
        self.cache_dir = Path(cache_dir)
        self.n_words = n_words or (lambda s, a: 5)
        self.missing = set(missing or ())
        self.timing_word_delta = timing_word_delta  # != 0 simulates a Uthmani/simple word-count mismatch

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="Fake recitation (tests only)",
            family="recitation",
            provider=self.name,
            is_fake=True,
            notes="Sine tones with synthetic timings; not a recitation.",
        )

    def health(self) -> ProviderHealth:
        return ProviderHealth(True, "fake provider")

    def fetch_ayah(self, sura: int, ayah: int) -> RecitationAudio:
        if f"{sura}:{ayah}" in self.missing:
            raise RecitationUnavailable("failed_download", f"simulated download failure for {sura}:{ayah}")
        n = self.n_words(sura, ayah) + self.timing_word_delta
        f = self.cache_dir / f"fake_{sura:03d}{ayah:03d}.wav"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            t = np.arange(int(SR * n * (WORD_MS + GAP_MS) / 1000)) / SR
            wavfile.write(str(f), SR, (0.2 * np.sin(2 * np.pi * 330 * t) * 32767).astype(np.int16))
        return RecitationAudio(f, "fake", "fake attribution (tests)", None, timing_compatible=True)

    def word_timings(self, sura: int, ayah: int) -> tuple[list[dict] | None, str]:
        n = self.n_words(sura, ayah) + self.timing_word_delta
        segs = [
            {"word_position": i + 1, "start_ms": i * (WORD_MS + GAP_MS), "end_ms": i * (WORD_MS + GAP_MS) + WORD_MS}
            for i in range(n)
        ]
        return segs, "ok"
