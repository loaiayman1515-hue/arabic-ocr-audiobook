"""Application factory and lifespan. Expensive providers are created and loaded in the lifespan,
never at import time."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from arabic_ocr import __version__
from arabic_ocr.api.errors import install_error_handlers
from arabic_ocr.api.middleware import RequestContextMiddleware
from arabic_ocr.api.routes import audiobooks, books, health, jobs, models, pages, quran
from arabic_ocr.container import build_container
from arabic_ocr.core.config import Settings, get_settings
from arabic_ocr.core.logging import configure_logging, get_logger

API_PREFIX = "/api/v1"
log = get_logger(__name__)


def create_app(settings: Settings | None = None, overrides: dict[str, Any] | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container = build_container(settings, overrides)
        app.state.container = container
        log.info(
            "application started",
            extra={
                "ocr": settings.ocr_provider,
                "tts": settings.tts_provider,
                "recitation": settings.recitation_provider,
            },
        )
        try:
            yield
        finally:
            container.close()
            log.info("application stopped")

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        lifespan=lifespan,
        description="Turns scanned Arabic books into accessible audiobooks: OCR, verified Quran recitation "
        "(human-approved, never TTS), and narration. Long work runs as jobs.",
        openapi_tags=[
            {"name": n} for n in ("service", "books", "jobs", "pages", "quran review", "audiobook", "models")
        ],
    )
    install_error_handlers(app)
    app.add_middleware(RequestContextMiddleware)
    for r in (health.router, models.router, books.router, jobs.router, pages.router, quran.router, audiobooks.router):
        app.include_router(r, prefix=API_PREFIX)

    static_dir = Path(__file__).parent / "static"
    review_page = static_dir / "review.html"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")  # review.css / review.js

    @app.get("/", include_in_schema=False)
    def review_home():
        return RedirectResponse("/review")

    @app.get("/review", include_in_schema=False)
    def review_ui():
        return FileResponse(review_page, media_type="text/html; charset=utf-8")

    return app


def run() -> None:  # console script: arabic-ocr-api
    import uvicorn

    uvicorn.run("arabic_ocr.main:create_app", factory=True, host="0.0.0.0", port=8000)
