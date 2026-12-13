"""Google AI Studio Gemini TTS provider (API key, remote inference, no local weights)."""

from __future__ import annotations

import base64
import io
import threading
import time

import numpy as np
import requests
from scipy.io import wavfile

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.tts.base import AudioClip, TTSProvider


class _RequestPacer:
    def __init__(self, interval_sec: float):
        self.interval_sec = interval_sec
        self._next_request_at = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            delay = self._next_request_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._next_request_at = time.monotonic() + self.interval_sec


class GeminiAPITTS(TTSProvider):
    name = "gemini_api"
    max_chars = 800
    endpoint = "https://generativelanguage.googleapis.com/v1beta/interactions"

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(
            model_id=settings.tts_model_id,
            api_key=settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
            voice=settings.gemini_tts_voice,
            style=settings.gemini_tts_style,
            timeout_sec=settings.gemini_timeout_sec,
            min_request_interval_sec=settings.gemini_tts_min_interval_sec,
        )

    def __init__(
        self,
        model_id: str,
        api_key: str | None,
        voice: str = "Kore",
        style: str = "Clear, steady narration in Arabic, suitable for an audiobook.",
        timeout_sec: float = 120,
        min_request_interval_sec: float = 21,
    ):
        self.model_id = model_id
        self.api_key = api_key
        self.voice = voice
        self.style = style
        self.timeout_sec = timeout_sec
        self._request_pacer = _RequestPacer(min_request_interval_sec)

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="Gemini TTS",
            family="tts",
            provider=self.name,
            model_id=self.model_id,
            runtime="Gemini Developer API (Google AI Studio API key); remote inference, no local weights",
            input_format=f"Arabic text chunk <= {self.max_chars} characters; voice {self.voice}",
            config={
                "voice": self.voice,
                "style": self.style,
                "min_request_interval_sec": self._request_pacer.interval_sec,
            },
            notes="Free-tier availability and request limits depend on the Google AI Studio account and model.",
        )

    def load(self) -> None:
        if not self.api_key:
            raise ProviderUnavailableError("Set GEMINI_API_KEY to use Gemini TTS.", "tts")

    def health(self) -> ProviderHealth:
        return ProviderHealth(bool(self.api_key), "API key configured" if self.api_key else "GEMINI_API_KEY is missing")

    def synthesize(self, text: str) -> AudioClip | None:
        if not self.api_key:
            raise ProviderUnavailableError("Gemini TTS is not configured.", "tts")
        if not text.strip():
            return None
        body = {
            "model": self.model_id,
            "input": [
                {
                    "type": "user_input",
                    "content": [
                        {
                            "type": "text",
                            "text": text,
                            "annotations": [{"type": "speech_metadata", "style": self.style}],
                        }
                    ],
                }
            ],
            "response_format": {"type": "audio", "mime_type": "audio/wav"},
            "generation_config": {"speech_config": [{"voice": self.voice}]},
        }
        try:
            self._request_pacer.wait()
            response = requests.post(
                self.endpoint,
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                json=body,
                timeout=self.timeout_sec,
            )
            response.raise_for_status()
            result = response.json()
            audio_b64 = (result.get("output_audio") or {}).get("data")
            if not audio_b64:
                for step in reversed(result.get("steps", [])):
                    audio_blocks = [p for p in step.get("content", []) if p.get("type") == "audio" and p.get("data")]
                    if audio_blocks:
                        audio_b64 = audio_blocks[-1]["data"]
                        break
            if not audio_b64:
                raise ValueError("Gemini response did not include audio.")
            sample_rate, samples = wavfile.read(io.BytesIO(base64.b64decode(audio_b64)))
            if samples.ndim == 2:
                samples = samples.astype(np.float32).mean(axis=1)
            if np.issubdtype(samples.dtype, np.integer):
                scale = max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max)
                samples = samples.astype(np.float32) / scale
            else:
                samples = samples.astype(np.float32)
            if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
                raise ValueError("Gemini returned an empty or invalid WAV payload.")
            return AudioClip(samples, int(sample_rate))
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else "unknown"
            raise ProviderUnavailableError(f"Gemini TTS request failed (HTTP {status}).", "tts") from e
        except requests.RequestException as e:
            raise ProviderUnavailableError(f"Gemini TTS request failed ({type(e).__name__}).", "tts") from e
        except (KeyError, TypeError, ValueError) as e:
            raise ProviderUnavailableError("Gemini TTS returned an invalid audio response.", "tts") from e
