"""Recordings from a local folder ({sura:03d}{ayah:03d}.mp3|.wav), e.g. licensed or offline audio.
No word timings (notebook rule: local files are not timing-compatible), so partial quotations from
this source stay `needs_review`."""

from __future__ import annotations

from pathlib import Path

from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.recitation.base import RecitationAudio, RecitationSource, RecitationUnavailable


class LocalDirectoryRecitation(RecitationSource):
    name = "local_directory"

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(
            settings.recitation_local_dir or Path("."),
            settings.recitation_local_attribution,
            settings.recitation_reciter_name,
        )

    def __init__(self, directory: Path, attribution: str, reciter: str = ""):
        self.directory, self.attribution, self.reciter = Path(directory), attribution, reciter

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name=f"Local recordings: {self.reciter or self.directory.name}",
            family="recitation",
            provider=self.name,
            input_format="sura:ayah",
            runtime="local files",
        )

    def health(self) -> ProviderHealth:
        ok = self.directory.is_dir()
        return ProviderHealth(ok, "directory found" if ok else "directory missing")

    def fetch_ayah(self, sura: int, ayah: int) -> RecitationAudio:
        for ext in ("mp3", "wav"):
            f = self.directory / f"{sura:03d}{ayah:03d}.{ext}"
            if f.exists():
                return RecitationAudio(f, "local directory", self.attribution, None, False)
        raise RecitationUnavailable("audio_missing", f"no local recording for {sura}:{ayah}")
