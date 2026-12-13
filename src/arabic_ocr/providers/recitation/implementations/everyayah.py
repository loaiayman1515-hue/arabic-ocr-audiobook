"""Per-ayah recordings (Mishary Rashid Alafasy via EveryAyah.com) with word timings from the HF
dataset quranlab/quran-audio [mishary-alafasy] (timings CC-BY-4.0, cpfair/quran-align).
Notebook cell 24 `fetch_ayah_audio` / `load_word_timings`, unchanged rules:
- the URL the timings were measured on is preferred, so cuts and audio belong to the same file;
- downloads are checked to be MP3 (header fix from the notebook, incl. 0xFFFA frames);
- failures are reported, never hidden.
Redistribution terms of the audio for a public service are NOT established (see NOTEBOOK_AUDIT)."""

from __future__ import annotations

import json
from pathlib import Path

import requests

from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.recitation.base import RecitationAudio, RecitationSource, RecitationUnavailable


def is_mp3(b: bytes) -> bool:
    return len(b) > 1000 and (b[:3] == b"ID3" or b[:2] in (b"\xff\xfb", b"\xff\xfa", b"\xff\xf3", b"\xff\xf2"))


class EveryAyahRecitation(RecitationSource):
    name = "everyayah"

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(
            settings.recitation_url_template,
            settings.recitation_reciter_name,
            settings.recitation_attribution,
            _context["cache_dir"],
            settings.recitation_timings_path,
            settings.recitation_timings_dataset,
            settings.recitation_timings_config,
            settings.recitation_allow_dataset_download,
        )

    def __init__(
        self,
        url_template: str,
        reciter: str,
        attribution: str,
        cache_dir: Path,
        timings_path: Path | None,
        timings_dataset: str,
        timings_config: str,
        allow_dataset_download: bool = True,
        session: requests.Session | None = None,
    ):
        self.url_template, self.reciter, self.attribution = url_template, reciter, attribution
        self.cache_dir = Path(cache_dir)
        self.timings_path = Path(timings_path) if timings_path else self.cache_dir / f"timings_{timings_config}.json"
        self.timings_dataset, self.timings_config = timings_dataset, timings_config
        self.allow_dataset_download = allow_dataset_download
        self.session = session or requests.Session()
        self._rows: dict | None = None
        self._timing_error: str | None = None

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name=f"Recorded recitation: {self.reciter}",
            family="recitation",
            provider=self.name,
            model_id=self.url_template,
            runtime="HTTP download + local cache",
            input_format="sura:ayah",
            license="timings CC-BY-4.0; audio terms: see EveryAyah.com",
            config={
                "timings": f"{self.timings_dataset} [{self.timings_config}]",
                "timings_loaded": self._rows is not None,
            },
        )

    # --- word timings ---------------------------------------------------------------------------
    def load(self) -> None:
        self._load_timings()

    def _load_timings(self) -> dict | None:
        if self._rows is not None or self._timing_error:
            return self._rows
        try:
            if self.timings_path.exists():
                self._rows = json.loads(self.timings_path.read_text(encoding="utf-8"))
            elif self.allow_dataset_download:
                from datasets import load_dataset

                ds = load_dataset(self.timings_dataset, self.timings_config, split="train")
                rows = {}
                for r in ds:
                    rows[r["verse_key"]] = {
                        "audio_url": r["audio_url"],
                        "has_word_timing": bool(r.get("has_word_timing")),
                        "segments": r.get("segments") or [],
                        "timing_source": r.get("timing_source"),
                    }
                self.timings_path.parent.mkdir(parents=True, exist_ok=True)
                self.timings_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
                self._rows = rows
            else:
                self._timing_error = "no cached timings file and dataset download disabled"
        except Exception as e:
            self._timing_error = f"{type(e).__name__}"
        return self._rows

    def word_timings(self, sura: int, ayah: int) -> tuple[list[dict] | None, str]:
        rows = self._load_timings()
        if not rows:
            return None, f"word timings not loaded ({self._timing_error})"
        row = rows.get(f"{sura}:{ayah}")
        if not row or not row.get("has_word_timing") or not row.get("segments"):
            return None, f"no word timing for {sura}:{ayah}"
        return row["segments"], "ok"

    # --- audio --------------------------------------------------------------------------------
    def health(self) -> ProviderHealth:
        detail = (
            "timings loaded"
            if self._rows is not None
            else f"timings unavailable ({self._timing_error or 'not loaded'})"
        )
        return ProviderHealth(True, f"downloads on demand; {detail}")

    def fetch_ayah(self, sura: int, ayah: int) -> RecitationAudio:
        fname = f"{sura:03d}{ayah:03d}.mp3"
        sources = []
        rows = self._load_timings()
        key = f"{sura}:{ayah}"
        if rows and key in rows:
            sources.append(
                {
                    "id": f"timed_{self.timings_config}",
                    "url": rows[key]["audio_url"],
                    "timing_compatible": True,
                    "name": f"{self.timings_config} (URL from {self.timings_dataset})",
                }
            )
        sources.append(
            {
                "id": "everyayah",
                "url": self.url_template.format(s=sura, a=ayah),
                "timing_compatible": False,
                "name": "EveryAyah.com",
            }
        )
        errors = []
        for src in sources:
            cached = self.cache_dir / src["id"] / fname
            if cached.exists() and cached.stat().st_size > 1000:
                return RecitationAudio(cached, src["name"], self.attribution, src["url"], src["timing_compatible"])
            try:
                r = self.session.get(src["url"], timeout=30)
                if r.status_code != 200 or not is_mp3(r.content):
                    errors.append(f"{src['id']}: HTTP {r.status_code}, {len(r.content)} bytes")
                    continue
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(r.content)
                return RecitationAudio(cached, src["name"], self.attribution, src["url"], src["timing_compatible"])
            except requests.RequestException as e:
                errors.append(f"{src['id']}: {type(e).__name__}")
        raise RecitationUnavailable("failed_download", "; ".join(errors) or "no source configured")
