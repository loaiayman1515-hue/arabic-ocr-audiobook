"""Gemini Developer API OCR provider. Images are sent to Google's hosted model; no local weights."""

from __future__ import annotations

import base64
import io
import time

import numpy as np
import requests
from PIL import Image

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.ocr.base import OCROutput, OCRProvider


class GeminiAPI(OCRProvider):
    name = "gemini_api"
    endpoint = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(
            settings.ocr_gemini_model_id,
            settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
            settings.ocr_prompt,
            settings.gemini_timeout_sec,
        )

    def __init__(self, model_id: str, api_key: str | None, prompt: str, timeout_sec: float = 120):
        self.model_id = model_id
        self.api_key = api_key
        self.prompt = prompt
        self.timeout_sec = timeout_sec

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="Google Gemini OCR",
            family="ocr",
            provider=self.name,
            model_id=self.model_id,
            runtime="Gemini Developer API (Google AI Studio API key); remote inference, no local weights",
            input_format="PNG image region with Arabic transcription instructions",
            config={"temperature": 0},
            notes="Free-tier requests are subject to account and model quotas.",
        )

    def load(self) -> None:
        if not self.api_key:
            raise ProviderUnavailableError("Set GEMINI_API_KEY to use Gemini OCR.", "ocr")

    def health(self) -> ProviderHealth:
        return ProviderHealth(bool(self.api_key), "API key configured" if self.api_key else "GEMINI_API_KEY is missing")

    def recognize(self, image_rgb: np.ndarray, *, page_number: int | None = None, region: str = "body") -> OCROutput:
        if not self.api_key:
            raise ProviderUnavailableError("Gemini OCR is not configured.", "ocr")
        t0 = time.perf_counter()
        buffer = io.BytesIO()
        Image.fromarray(image_rgb).convert("RGB").save(buffer, format="PNG")
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"{self.prompt}\nTranscribe only the visible text in this {region} region. "
                                "Preserve reading order. Do not summarize, explain, or add text."
                            )
                        },
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {"temperature": 0},
        }
        try:
            response = requests.post(
                self.endpoint.format(model=self.model_id),
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                json=body,
                timeout=self.timeout_sec,
            )
            if response.status_code in (401, 403, 429, 500, 502, 503, 504):
                raise ProviderUnavailableError(f"Gemini OCR request failed (HTTP {response.status_code}).", "ocr")
            response.raise_for_status()
            result = response.json()
            candidates = result.get("candidates", [])
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            text = "".join(part.get("text", "") for part in parts).strip()
            flags = [] if text else ["ocr_failed: empty model response"]
            usage = result.get("usageMetadata", {})
            return OCROutput(
                text=text,
                flags=flags,
                seconds=round(time.perf_counter() - t0, 3),
                tokens=usage.get("candidatesTokenCount"),
                input_size=[int(image_rgb.shape[1]), int(image_rgb.shape[0])],
            )
        except ProviderUnavailableError:
            raise
        except requests.RequestException as e:
            raise ProviderUnavailableError(f"Gemini OCR request failed ({type(e).__name__}).", "ocr") from e
        except (KeyError, TypeError, ValueError) as e:
            raise ProviderUnavailableError("Gemini OCR returned an invalid response.", "ocr") from e
