import base64
import io

import numpy as np
import pytest
from scipy.io import wavfile

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.providers.ocr.implementations.gemini_api import GeminiAPI
from arabic_ocr.providers.tts.implementations.gemini_api import GeminiAPITTS, _RequestPacer


class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_gemini_ocr_sends_region_image_and_returns_text(monkeypatch):
    seen = {}

    def post(url, **kwargs):
        seen.update(url=url, **kwargs)
        return FakeResponse({"candidates": [{"content": {"parts": [{"text": "نص عربي"}]}}]})

    monkeypatch.setattr("arabic_ocr.providers.ocr.implementations.gemini_api.requests.post", post)
    provider = GeminiAPI("gemini-3.5-flash-lite", "test-key", "Transcribe Arabic.", timeout_sec=5)
    provider.load()
    result = provider.recognize(np.zeros((20, 30, 3), dtype=np.uint8), page_number=2, region="footnote")

    assert result.text == "نص عربي" and result.input_size == [30, 20]
    assert seen["headers"]["x-goog-api-key"] == "test-key"
    request = seen["json"]["contents"][0]["parts"]
    assert request[0]["text"].startswith("Transcribe Arabic.")
    assert base64.b64decode(request[1]["inline_data"]["data"]).startswith(b"\x89PNG")


def test_gemini_tts_decodes_wav_from_ai_studio_response(monkeypatch):
    wav = io.BytesIO()
    wavfile.write(wav, 24000, np.array([0, 1200, -1200, 3000], dtype=np.int16))
    encoded = base64.b64encode(wav.getvalue()).decode("ascii")
    seen = {}

    def post(url, **kwargs):
        seen.update(url=url, **kwargs)
        return FakeResponse({"steps": [{"content": [{"type": "audio", "data": encoded}]}]})

    monkeypatch.setattr("arabic_ocr.providers.tts.implementations.gemini_api.requests.post", post)
    provider = GeminiAPITTS("gemini-3.8-flash-lite-tts", "test-key", voice="Kore")
    provider.load()
    clip = provider.synthesize("مرحبا")

    assert clip.sample_rate == 24000 and clip.samples.ndim == 1 and clip.samples.size == 4
    assert seen["headers"]["x-goog-api-key"] == "test-key"
    assert seen["json"]["model"] == "gemini-3.8-flash-lite-tts"
    assert seen["json"]["response_format"]["mime_type"] == "audio/wav"


def test_gemini_tts_request_pacer_respects_minimum_interval(monkeypatch):
    now = [100.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("arabic_ocr.providers.tts.implementations.gemini_api.time.monotonic", lambda: now[0])
    monkeypatch.setattr("arabic_ocr.providers.tts.implementations.gemini_api.time.sleep", sleep)
    pacer = _RequestPacer(interval_sec=21)

    pacer.wait()
    pacer.wait()

    assert sleeps == [21]




@pytest.mark.parametrize(
    "provider",
    [
        GeminiAPI("gemini-3.5-flash-lite", None, "Transcribe."),
        GeminiAPITTS("gemini-3.8-flash-lite-tts", None),
    ],
)
def test_gemini_provider_requires_an_api_key(provider):
    with pytest.raises(ProviderUnavailableError):
        provider.load()
