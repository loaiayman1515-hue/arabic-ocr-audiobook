"""Recorded Quran recitation - a capability separate from TTS.

A RecitationSource returns AUTHENTIC recordings for ayah references and, optionally, word timings
measured on those same recordings. It never receives free text and never synthesizes speech."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth


@dataclass
class RecitationAudio:
    path: Path
    source_name: str
    attribution: str
    url: str | None = None
    timing_compatible: bool = False  # True only when word timings were measured on THIS file


class RecitationUnavailable(Exception):
    def __init__(self, status: str, error: str):
        super().__init__(error)
        self.status = status  # failed_download | audio_missing
        self.error = error


class RecitationSource(ABC):
    name: str = "base"
    reciter: str = ""

    @classmethod
    def from_settings(cls, settings, **_context):
        """Build the source from the deployment Settings (`cache_dir` arrives in the context)."""
        return cls(settings)

    @abstractmethod
    def metadata(self) -> ModelMetadata: ...

    def load(self) -> None:  # noqa: B027 - optional hook
        """Prepare caches / timing tables. Idempotent."""

    @abstractmethod
    def health(self) -> ProviderHealth: ...

    @abstractmethod
    def fetch_ayah(self, sura: int, ayah: int) -> RecitationAudio:
        """Raises RecitationUnavailable when no authentic recording can be obtained."""

    def word_timings(self, sura: int, ayah: int) -> tuple[list[dict] | None, str]:
        """([{word_position, start_ms, end_ms}], reason). None when unavailable."""
        return None, "this source has no word timings"

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources."""
