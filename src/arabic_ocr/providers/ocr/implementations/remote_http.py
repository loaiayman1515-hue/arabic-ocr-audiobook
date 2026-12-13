"""Remote OCR inference over HTTP: run the model on any GPU host (a workstation, a cloud VM,
a Kaggle/Colab session) and keep the API server free of GPU dependencies.

Contract (implemented by `scripts/ocr_inference_server.py`, which wraps the same providers):

  GET  {base}/v1/health  -> 200 {"ok": bool, "detail": str, "model": ModelMetadata}
  POST {base}/v1/ocr     body: PNG bytes (Content-Type: image/png)
                         headers: Authorization: Bearer <token> (optional), X-Page-Number, X-Region
                         -> 200 {"text": str, "lines": [{"text", "bbox", "conf"}], "flags": [str],
                                 "seconds": float, "tokens": int|null, "input_size": [w,h]|null}
"""

from __future__ import annotations

import io
import time

import numpy as np
import requests
from PIL import Image

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.ocr.base import OCRLine, OCROutput, OCRProvider


class RemoteHttpOCR(OCRProvider):
    name = "remote_http"

    @classmethod
    def from_settings(cls, settings, **_context):
        token = settings.ocr_remote_token.get_secret_value() if settings.ocr_remote_token else None
        return cls(settings.ocr_remote_url or "", token, settings.ocr_remote_timeout_sec)

    def __init__(
        self, base_url: str, token: str | None = None, timeout_sec: float = 600, session: requests.Session | None = None
    ):
        self.base_url = base_url.rstrip("/")
        self.token, self.timeout = token, timeout_sec
        self.session = session or requests.Session()
        self._remote_meta: dict | None = None
        self._last_error: str | None = None

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def load(self) -> None:
        h = self.health()
        if not h.ok:
            raise ProviderUnavailableError("Remote OCR server is not reachable or not ready.", "ocr")

    def health(self) -> ProviderHealth:
        try:
            r = self.session.get(f"{self.base_url}/v1/health", headers=self._headers(), timeout=10)
            j = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            self._remote_meta = j.get("model")
            ok = r.status_code == 200 and bool(j.get("ok"))
            self._last_error = None if ok else f"HTTP {r.status_code}: {str(j.get('detail', ''))[:200]}"
            return ProviderHealth(ok, "remote ready" if ok else self._last_error)
        except requests.RequestException as e:
            self._last_error = type(e).__name__
            return ProviderHealth(False, f"unreachable ({type(e).__name__})")

    def metadata(self) -> ModelMetadata:
        remote = dict(self._remote_meta or {})
        return ModelMetadata(
            name=f"remote: {remote.get('name', 'unknown')}",
            family="ocr",
            provider=self.name,
            model_id=remote.get("model_id"),
            revision=remote.get("revision"),
            runtime="HTTP inference server",
            input_format="PNG region image",
            is_fake=bool(remote.get("is_fake", False)),
            config={"remote_provider": remote.get("provider"), "remote_config": remote.get("config", {})},
        )

    def recognize(self, image_rgb: np.ndarray, *, page_number: int | None = None, region: str = "body") -> OCROutput:
        buf = io.BytesIO()
        Image.fromarray(image_rgb).save(buf, format="PNG")
        headers = {**self._headers(), "Content-Type": "image/png", "X-Region": region}
        if page_number is not None:
            headers["X-Page-Number"] = str(page_number)
        t0 = time.time()
        try:
            r = self.session.post(f"{self.base_url}/v1/ocr", data=buf.getvalue(), headers=headers, timeout=self.timeout)
        except requests.RequestException as e:
            raise ProviderUnavailableError(f"Remote OCR request failed ({type(e).__name__}).", "ocr") from e
        if r.status_code in (502, 503, 504):
            raise ProviderUnavailableError(f"Remote OCR server unavailable (HTTP {r.status_code}).", "ocr")
        if r.status_code != 200:
            return OCROutput(
                text="", flags=[f"ocr_failed: remote HTTP {r.status_code}"], seconds=round(time.time() - t0, 1)
            )
        j = r.json()
        return OCROutput(
            text=j.get("text", ""),
            flags=list(j.get("flags", [])),
            seconds=float(j.get("seconds", time.time() - t0)),
            tokens=j.get("tokens"),
            input_size=j.get("input_size"),
            lines=[OCRLine(ln.get("text", ""), ln.get("bbox"), ln.get("conf")) for ln in j.get("lines", [])],
        )

    def close(self) -> None:
        self.session.close()
