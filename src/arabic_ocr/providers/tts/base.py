"""TTS provider interface - NARRATION ONLY.

Quran text must never reach a TTS provider; `pipelines/audiobook/render.py` enforces this with a
hard guard before calling the provider. Recorded recitation has its own interface
(`providers/recitation`).

Adding an engine: subclass `TTSProvider`, implement `metadata`, `health`, `synthesize` and
`from_settings`, then add one line to `providers/catalog.py` (or configure it as
TTS_PROVIDER=package.module:ClassName). The pipeline only ever calls `generate(TTSRequest)`; the
default implementation forwards to `synthesize_for_voice` / `synthesize`, so a simple engine needs
nothing else. Engines that check their own output (e.g. the VoxCPM2 server, which transcribes what
it generated) report that in `AudioClip.meta` using the keys in `SELF_CHECK_KEYS`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth

#: Optional keys an engine may put in `AudioClip.meta` about its own output check:
#:   verified     True (transcript matches the text) | False (it does not) | None (not checked)
#:   cer          character error rate of the transcript against the requested text (0..1)
#:   transcript   what an ASR model heard in the audio (for the reviewer)
#:   attempts     how many generations the engine made for this chunk
#:   trimmed_sec  seconds of extra (unrequested) speech cut from the start/end
SELF_CHECK_KEYS = ("verified", "cer", "transcript", "attempts", "trimmed_sec")


@dataclass
class AudioClip:
    samples: np.ndarray  # mono float32 in [-1, 1]
    sample_rate: int
    meta: dict[str, Any] = field(default_factory=dict)  # engine self-check (see SELF_CHECK_KEYS)

    @property
    def duration_sec(self) -> float:
        return len(self.samples) / self.sample_rate if self.sample_rate else 0.0


@dataclass(frozen=True)
class TTSRequest:
    """One chunk of narration. `attempt` > 0 asks a non-deterministic engine for a DIFFERENT take
    (e.g. another seed) when the previous one failed the quality guard."""

    text: str
    voice_id: str | None = None
    attempt: int = 0


class TTSProvider(ABC):
    name: str = "base"
    #: longest text accepted per call; longer segment text is chunked by the pipeline
    max_chars: int = 200
    #: True when a repeated call can return a different take (worth retrying on a bad result)
    nondeterministic: bool = False

    @classmethod
    def from_settings(cls, settings, **_context):
        """Build the engine from the deployment Settings. Override to read your own fields."""
        return cls(settings)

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

    def generate(self, request: TTSRequest) -> AudioClip | None:
        """The single entry point used by the pipeline. Override to use `request.attempt`."""
        return self.synthesize_for_voice(request.text, request.voice_id)

    def available_voices(self) -> list[dict[str, str]]:
        """Return selectable voice presets, if the provider supports them."""
        return []

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources."""
