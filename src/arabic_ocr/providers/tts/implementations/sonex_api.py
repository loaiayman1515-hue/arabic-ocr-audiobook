"""Sonex Labs Pāṇini Arabic TTS provider (remote API, no local model weights)."""

from __future__ import annotations

import io

import numpy as np
import requests
from scipy.io import wavfile

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.tts.base import AudioClip, TTSProvider


class SonexTTS(TTSProvider):
    name = "sonex_api"
    model_id = "Pāṇini TTS"
    endpoint = "https://api.sonexlabs.com/v1/speech"
    max_chars = 5000

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(
            api_key=settings.sonex_api_key.get_secret_value() if settings.sonex_api_key else None,
            voice_id=settings.sonex_voice_id,
            timeout_sec=settings.sonex_timeout_sec,
        )

    def __init__(self, api_key: str | None, voice_id: str | None = None, timeout_sec: float = 120):
        self.api_key = api_key
        self.voice_id = voice_id.strip() if voice_id else None
        self.timeout_sec = timeout_sec

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="Sonex Labs Pāṇini Arabic TTS",
            family="tts",
            provider=self.name,
            model_id=self.model_id,
            runtime="Sonex Labs Speech REST API; remote inference, no local weights",
            input_format=f"Arabic MSA text chunk <= {self.max_chars} characters; WAV output",
            config={"voice_id": self.voice_id or "platform default"},
            notes="Free API signup includes 10,000 TTS characters; check current account balance and limits.",
        )

    def load(self) -> None:
        if not self.api_key:
            raise ProviderUnavailableError("Set SONEX_API_KEY to use Sonex TTS.", "tts")

    def health(self) -> ProviderHealth:
        return ProviderHealth(bool(self.api_key), "API key configured" if self.api_key else "SONEX_API_KEY is missing")

    def synthesize(self, text: str) -> AudioClip | None:
        if not self.api_key:
            raise ProviderUnavailableError("Sonex TTS is not configured.", "tts")
        if not text.strip():
            return None
        if len(text) > self.max_chars:
            raise ProviderUnavailableError(f"Sonex TTS accepts at most {self.max_chars} characters per request.", "tts")

        body = {"text": text, "language": "auto", "output_format": "wav", "sample_rate": 24000}
        if self.voice_id:
            body["voice_id"] = self.voice_id
        try:
            response = requests.post(
                self.endpoint,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
                timeout=self.timeout_sec,
            )
            response.raise_for_status()
            sample_rate, samples = wavfile.read(io.BytesIO(response.content))
            if samples.ndim == 2:
                samples = samples.astype(np.float32).mean(axis=1)
            if np.issubdtype(samples.dtype, np.integer):
                scale = max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max)
                samples = samples.astype(np.float32) / scale
            else:
                samples = samples.astype(np.float32)
            if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
                raise ValueError("Sonex returned an empty or invalid WAV payload.")
            return AudioClip(samples=samples, sample_rate=int(sample_rate))
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            raise ProviderUnavailableError(f"Sonex TTS request failed (HTTP {status}).", "tts") from exc
        except requests.RequestException as exc:
            raise ProviderUnavailableError(f"Sonex TTS request failed ({type(exc).__name__}).", "tts") from exc
        except (TypeError, ValueError) as exc:
            raise ProviderUnavailableError("Sonex TTS returned an invalid audio response.", "tts") from exc
