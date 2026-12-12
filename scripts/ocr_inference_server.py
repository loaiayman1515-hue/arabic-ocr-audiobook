"""Remote OCR inference server: run this on the GPU host (workstation, cloud VM, Kaggle/Colab) and
point the API at it with OCR_PROVIDER=remote_http + OCR_REMOTE_URL.

It wraps the SAME provider classes as the backend (selected with INFERENCE_OCR_PROVIDER, default
nuqta_local), so the model code exists once. Contract: see providers/ocr/implementations/remote_http.py.

    INFERENCE_OCR_PROVIDER=nuqta_local INFERENCE_TOKEN=secret uvicorn scripts.ocr_inference_server:app --port 8100
"""

from __future__ import annotations

import io
import os
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request
from PIL import Image

from arabic_ocr.core.config import Settings
from arabic_ocr.providers.ocr.base import OCRProvider
from arabic_ocr.providers.ocr.factory import create_ocr_provider

MAX_IMAGE_BYTES = 40 * 1024 * 1024


def build_app(provider: OCRProvider | None = None, token: str | None = None) -> FastAPI:
    state: dict = {"provider": provider, "error": None}
    token = token if token is not None else os.environ.get("INFERENCE_TOKEN") or None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["provider"] is None:
            name = os.environ.get("INFERENCE_OCR_PROVIDER", "nuqta_local")
            if name == "remote_http":
                raise RuntimeError("the inference server cannot itself be remote_http")
            state["provider"] = create_ocr_provider(Settings(_env_file=None, ocr_provider=name))
        try:
            state["provider"].load()
        except Exception as e:  # stay up, report not ready
            state["error"] = type(e).__name__
        yield
        state["provider"].close()

    app = FastAPI(title="OCR inference server", lifespan=lifespan)

    def _auth(authorization: str | None) -> None:
        if token and authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="unauthorized")

    @app.get("/v1/health")
    def health(authorization: str | None = Header(None)):
        _auth(authorization)
        p: OCRProvider = state["provider"]
        h = p.health()
        return {
            "ok": h.ok and not state["error"],
            "detail": state["error"] or h.detail,
            "model": p.metadata().model_dump(),
        }

    @app.post("/v1/ocr")
    async def ocr(
        request: Request,
        authorization: str | None = Header(None),
        x_page_number: int | None = Header(None),
        x_region: str = Header("body"),
    ):
        _auth(authorization)
        body = await request.body()
        if not body or len(body) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413 if body else 422, detail="image missing or too large")
        try:
            img = np.array(Image.open(io.BytesIO(body)).convert("RGB"))
        except Exception as e:
            raise HTTPException(status_code=422, detail="not a decodable image") from e
        p: OCRProvider = state["provider"]
        if not p.health().ok:
            raise HTTPException(status_code=503, detail="model not ready")
        t0 = time.time()
        out = p.recognize(img, page_number=x_page_number, region=x_region)
        return {
            "text": out.text,
            "lines": [vars(ln) for ln in out.lines],
            "flags": out.flags,
            "seconds": out.seconds or round(time.time() - t0, 2),
            "tokens": out.tokens,
            "input_size": out.input_size,
        }

    return app


app = build_app() if os.environ.get("INFERENCE_OCR_PROVIDER") else None
