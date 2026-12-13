"""facebook/mms-tts-ara (VITS) in-process (notebook cell 26 `MMSTTS`, unchanged).

Measured in the notebook on Kaggle: 0.2-0.5 s to generate 8-20 s of audio. It ignores narrator
style instructions. Needs the `tts-mms` extra (torch, transformers, uroman)."""

from __future__ import annotations

from typing import Any

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth, resolve_device
from arabic_ocr.providers.tts.base import AudioClip, TTSProvider


class MMSLocalTTS(TTSProvider):
    name = "mms_local"
    max_chars = 200

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(settings.tts_model_id, settings.tts_device, settings.tts_seed)

    def __init__(self, model_id: str = "facebook/mms-tts-ara", device: str = "auto", seed: int = 42):
        self.model_id, self.device_req, self.seed = model_id, device, seed
        self._model: Any = None
        self._tok: Any = None
        self._uroman: Any = None
        self._error: str | None = None
        self.sr: int | None = None
        self.device: str | None = None

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="MMS TTS Arabic",
            family="tts",
            provider=self.name,
            model_id=self.model_id,
            license="CC-BY-NC-4.0 (model card)",
            runtime="torch + transformers + uroman",
            input_format="Arabic text chunk <= 200 chars",
            config={"seed": self.seed},
        )

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoTokenizer, VitsModel

            self._tok = AutoTokenizer.from_pretrained(self.model_id)
            self._model = VitsModel.from_pretrained(self.model_id)
            self.device = resolve_device(self.device_req)
            self._model.to(self.device).eval()
            self.sr = int(self._model.config.sampling_rate)
            if getattr(self._tok, "is_uroman", False):
                import uroman as ur

                self._uroman = ur.Uroman()
        except Exception as e:
            self._error = f"{type(e).__name__}: {str(e)[:300]}"
            self._model = None
            raise ProviderUnavailableError(f"Could not load {self.model_id}.", "tts") from e

    def health(self) -> ProviderHealth:
        return (
            ProviderHealth(True, f"loaded on {self.device}")
            if self._model is not None
            else ProviderHealth(False, self._error or "not loaded")
        )

    def synthesize(self, text: str) -> AudioClip | None:
        if self._model is None:
            raise ProviderUnavailableError("MMS TTS is not loaded.", "tts")
        import torch
        from transformers import set_seed

        prepared = self._uroman.romanize_string(text) if self._uroman else text
        inputs = self._tok(prepared, return_tensors="pt")
        if inputs["input_ids"].shape[-1] < 2:
            return None
        set_seed(self.seed)
        with torch.no_grad():
            try:
                wav = self._model(**inputs.to(self.device)).waveform[0]
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self._model.to("cpu")
                wav = self._model(**inputs.to("cpu")).waveform[0]
                self._model.to(self.device)
        return AudioClip(wav.float().cpu().numpy(), int(self.sr))

    def close(self) -> None:
        self._model = None
