"""Nuqta Arabic OCR run in-process (notebook cell 14, unchanged inference logic).

Measured in the notebook on a Kaggle T4 (float32): 48-61 s per page. Needs the `ocr-gpu` extra
(torch, transformers>=5, accelerate). Loaded once at startup, never at import."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth, resolve_device
from arabic_ocr.providers.ocr.base import OCRLine, OCROutput, OCRProvider


def nuqta_prepare(im: Image.Image) -> Image.Image:
    """Verbatim from the model card: pages to the 2.4 MP training size, crops as they are, capped at 2.4 MP."""
    w, h = im.size
    page = max(w, h) <= 2 * min(w, h) and min(w, h) >= 450
    if page or w * h > 2_400_000:
        k = (2_400_000 / (w * h)) ** 0.5
        im = im.resize((max(32, int(w * k)), max(32, int(h * k))), Image.LANCZOS)
    return im


def looks_looped(text: str) -> bool:
    """Detect the repetition failure mode of autoregressive OCR."""
    lines = [ln.strip() for ln in text.split("\n") if len(ln.strip()) > 10]
    if lines and max(lines.count(ln) for ln in set(lines)) >= 4:
        return True
    tail = text[-300:]
    return len(tail) >= 300 and any(tail.count(tail[-n:]) >= 4 for n in (20, 40, 60))


class NuqtaLocalOCR(OCRProvider):
    name = "nuqta_local"

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(
            settings.ocr_model_id,
            settings.ocr_model_revision,
            settings.ocr_device,
            settings.ocr_dtype,
            settings.ocr_max_new_tokens,
            settings.ocr_prompt,
        )

    def __init__(
        self,
        model_id: str,
        revision: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 4096,
        prompt: str = "",
    ):
        self.model_id, self.revision = model_id, revision
        self.device_req, self.dtype_req = device, dtype
        self.max_new_tokens, self.prompt = max_new_tokens, prompt
        self._model: Any = None
        self._processor: Any = None
        self._error: str | None = None
        self.device: str | None = None

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="Nuqta Arabic OCR 0.8B",
            family="ocr",
            provider=self.name,
            model_id=self.model_id,
            revision=self.revision,
            runtime="torch + transformers>=5; GPU recommended (T4: fp32, 48-61 s/page measured)",
            input_format="RGB page or region image, resized to <=2.4 MP",
            config={
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
                "enable_thinking": False,
                "prompt": self.prompt,
                "dtype": str(self._model.dtype) if self._model is not None else self.dtype_req,
            },
        )

    def _pick_dtype(self, torch):
        if self.dtype_req != "auto":
            return getattr(torch, self.dtype_req)
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
            return torch.bfloat16
        return torch.float32  # T4 / P100: no native bf16; float16 can overflow; float32 is the safe default

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            self.device = resolve_device(self.device_req)
            self._processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, revision=self.revision, dtype=self._pick_dtype(torch), device_map=self.device
            )
            self._model.eval()
            self._error = None
        except Exception as e:
            self._error = f"{type(e).__name__}: {str(e)[:300]}"
            raise ProviderUnavailableError(f"Could not load {self.model_id}.", "ocr") from e

    def health(self) -> ProviderHealth:
        if self._model is not None:
            return ProviderHealth(True, f"loaded on {self.device}")
        return ProviderHealth(False, self._error or "not loaded")

    def _generate(self, pil_img):
        import torch

        messages = [
            {"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": self.prompt}]}
        ]
        with torch.no_grad():
            inputs = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to(self._model.device)
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        gen = out[0, inputs["input_ids"].shape[1] :]
        return self._processor.decode(gen, skip_special_tokens=True).strip(), int(gen.shape[0])

    def recognize(self, image_rgb: np.ndarray, *, page_number: int | None = None, region: str = "body") -> OCROutput:
        """OCR one region. On failure the text is empty and the region is flagged (never invented)."""
        if self._model is None:
            raise ProviderUnavailableError("Nuqta OCR is not loaded.", "ocr")
        import torch

        t0 = time.time()
        pil = Image.fromarray(image_rgb).convert("RGB")
        flags: list[str] = []
        text, ntok, used = "", 0, None
        for scale in (1.0, 0.7, 0.5):
            try:
                im = nuqta_prepare(
                    pil
                    if scale == 1.0
                    else pil.resize((int(pil.width * scale), int(pil.height * scale)), Image.LANCZOS)
                )
                text, ntok = self._generate(im)
                used = im.size
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                flags.append(f"gpu_oom_at_scale_{scale}")
            except Exception as e:
                flags.append(f"ocr_error: {type(e).__name__}")
                break
        if used is None:
            return OCROutput(text="", flags=[*flags, "ocr_failed"], seconds=round(time.time() - t0, 1), tokens=0)
        if ntok >= self.max_new_tokens or looks_looped(text):
            flags.append("possible_repetition_or_truncation")  # same remedy as the nuqta library
            try:
                if pil.width * pil.height < used[0] * used[1]:
                    alt = pil
                else:
                    alt = pil.resize((int(used[0] * 0.85), int(used[1] * 0.85)), Image.LANCZOS)
                text2, ntok2 = self._generate(alt)
                if not looks_looped(text2) and ntok2 < self.max_new_tokens:
                    text, ntok = text2, ntok2
                    flags.append("re_read_succeeded")
                else:
                    flags.append("re_read_still_suspicious_needs_review")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                flags.append("re_read_oom")
        return OCROutput(
            text=text,
            lines=[OCRLine(ln) for ln in text.split("\n")],
            flags=flags,
            seconds=round(time.time() - t0, 1),
            tokens=ntok,
            input_size=list(used),
        )

    def close(self) -> None:
        self._model = self._processor = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
