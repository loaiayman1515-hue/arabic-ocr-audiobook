"""TTS provider interface - NARRATION ONLY.

Quran text must never reach a TTS provider; `pipelines/audiobook/render.py` enforces this with a
hard guard before calling `synthesize`. Recorded recitation has its own interface
(`providers/recitation`). New engines (e.g. 3arab-TTS) are added as a subclass and selected with
TTS_PROVIDER=package.module:ClassName; the audiobook services do not change."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth


@dataclass
class AudioClip:
    samples: np.ndarray  # mono float32 in [-1, 1]
    sample_rate: int


class TTSProvider(ABC):
    name: str = "base"
    #: longest text accepted per call; longer segment text is chunked by the pipeline
    max_chars: int = 200

    @abstractmethod
    def metadata(self) -> ModelMetadata: ...

    def load(self) -> None:  # noqa: B027 - optional hook
        """Load weights / open clients. Idempotent."""

    @abstractmethod
    def health(self) -> ProviderHealth: ...

    @abstractmethod
    def synthesize(self, text: str) -> AudioClip | None:
        """Speech for one chunk of narration text. None when the text produces no audio."""

    def synthesize_for_voice(self, text: str, voice_id: str | None = None) -> AudioClip | None:
        """Synthesize with an optional selectable voice; legacy providers keep their default voice."""
        return self.synthesize(text)

    def available_voices(self) -> list[dict[str, str]]:
        """Return selectable voice presets, if the provider supports them."""
        return []

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources."""
