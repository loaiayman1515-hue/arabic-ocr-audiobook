"""VoxCPM2 narration through the temporary authenticated Kaggle demo endpoint."""

from __future__ import annotations

import io

import numpy as np
import requests
from scipy.io import wavfile

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.tts.base import AudioClip, TTSProvider


class VoxCPMKaggleTTS(TTSProvider):
    name = "voxcpm_kaggle"
    max_chars = 220
    model_id = "openbmb/VoxCPM2"
    VOICES = [
        {"id": "warm_male_narrator", "name": "راوي رجالي دافئ"},
        {"id": "deep_male_documentary", "name": "راوي رجالي عميق"},
        {"id": "warm_female_narrator", "name": "راوية دافئة"},
    ]
    DEFAULT_VOICE_ID = "warm_male_narrator"

    def __init__(self, base_url: str | None, api_token: str | None, timeout_sec: float = 300):
        self.base_url = (base_url or "").strip().rstrip("/")
        self.api_token = (api_token or "").strip()
        self.timeout_sec = timeout_sec

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_token)

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="VoxCPM2 (Kaggle GPU)",
            family="tts",
            provider=self.name,
            model_id=self.model_id,
            license="Apache-2.0",
            runtime="Temporary authenticated HTTP endpoint hosted by the user's Kaggle GPU session",
            input_format=f"Arabic narration text <= {self.max_chars} characters; fixed voice reference",
            config={"voices": [voice["id"] for voice in self.VOICES], "timeout_sec": self.timeout_sec},
            notes="Experimental demo path. The Kaggle notebook and temporary tunnel must remain running.",
        )

    def load(self) -> None:
        if not self.configured:
            raise ProviderUnavailableError(
                "Set VOXCPM_KAGGLE_URL and VOXCPM_KAGGLE_TOKEN.", "tts"
            )
        try:
            response = requests.get(
                f"{self.base_url}/health",
                headers={"Authorization": f"Bearer {self.api_token}"},
                timeout=10,
            )
            if response.status_code == 401:
                raise ProviderUnavailableError(
                    "The VoxCPM2 Kaggle endpoint rejected the token. Copy the token from the current notebook session.",
                    "tts",
                )
            if response.status_code == 404:
                raise ProviderUnavailableError(
                    "The VoxCPM2 Kaggle URL is reachable, but /health was not found. Copy the current tunnel URL.",
                    "tts",
                )
            response.raise_for_status()
            health = response.json()
            if health.get("status") != "ok":
                raise ValueError("Kaggle TTS endpoint is not ready")
            available_voices = set(health.get("voices") or [])
            required_voices = {voice["id"] for voice in self.VOICES}
            if not required_voices.issubset(available_voices):
                raise ProviderUnavailableError(
                    "The Kaggle notebook is outdated. Upload the updated VoxCPM2 notebook, restart its session, and run all cells.",
                    "tts",
                )
        except ProviderUnavailableError:
            raise
        except requests.RequestException as exc:
            status = exc.response.status_code if isinstance(exc, requests.HTTPError) and exc.response else None
            if status:
                message = f"The VoxCPM2 Kaggle endpoint returned HTTP {status}. Check that its notebook server is running."
            else:
                message = "Cannot connect to the VoxCPM2 Kaggle endpoint. Keep its notebook and Cloudflare tunnel running."
            raise ProviderUnavailableError(message, "tts") from exc
        except ValueError as exc:
            raise ProviderUnavailableError(
                "The VoxCPM2 Kaggle health endpoint returned an invalid response. Check the current tunnel URL.", "tts"
            ) from exc

    def health(self) -> ProviderHealth:
        detail = "Kaggle URL and token configured" if self.configured else "Kaggle URL or token is missing"
        return ProviderHealth(self.configured, detail)

    def available_voices(self) -> list[dict[str, str]]:
        return list(self.VOICES)

    def voice_preview(self, voice_id: str) -> AudioClip:
        if voice_id not in {voice["id"] for voice in self.VOICES}:
            raise ProviderUnavailableError("Unknown VoxCPM2 voice preset.", "tts")
        try:
            response = requests.get(
                f"{self.base_url}/voices/{voice_id}/sample",
                headers={"Authorization": f"Bearer {self.api_token}"},
                timeout=30,
            )
            response.raise_for_status()
            sample_rate, samples = wavfile.read(io.BytesIO(response.content))
        except requests.RequestException as exc:
            raise ProviderUnavailableError("Could not load the selected voice preview.", "tts") from exc
        return self._audio_clip(samples, sample_rate)

    def synthesize(self, text: str) -> AudioClip | None:
        return self.synthesize_for_voice(text, self.DEFAULT_VOICE_ID)

    def synthesize_for_voice(self, text: str, voice_id: str | None = None) -> AudioClip | None:
        if not text.strip():
            return None
        if not self.configured:
            raise ProviderUnavailableError("VoxCPM2 Kaggle TTS is not configured.", "tts")
        selected = voice_id or self.DEFAULT_VOICE_ID
        if selected not in {voice["id"] for voice in self.VOICES}:
            raise ProviderUnavailableError("Unknown VoxCPM2 voice preset.", "tts")
        try:
            response = requests.post(
                f"{self.base_url}/tts",
                headers={"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"},
                json={"text": text, "voice_id": selected},
                timeout=(10, self.timeout_sec),
            )
            response.raise_for_status()
            sample_rate, samples = wavfile.read(io.BytesIO(response.content))
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            raise ProviderUnavailableError(f"VoxCPM2 Kaggle request failed (HTTP {status}).", "tts") from exc
        except (requests.RequestException, ValueError, OSError) as exc:
            raise ProviderUnavailableError(
                f"VoxCPM2 Kaggle request failed ({type(exc).__name__}).", "tts"
            ) from exc

        return self._audio_clip(samples, sample_rate)

    @staticmethod
    def _audio_clip(samples, sample_rate: int) -> AudioClip:
        if samples.ndim == 2:
            samples = samples.astype(np.float32).mean(axis=1)
        if np.issubdtype(samples.dtype, np.integer):
            scale = max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max)
            samples = samples.astype(np.float32) / scale
        else:
            samples = samples.astype(np.float32)
        if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
            raise ProviderUnavailableError("VoxCPM2 returned an empty or invalid WAV file.", "tts")
        return AudioClip(samples=samples, sample_rate=int(sample_rate))
