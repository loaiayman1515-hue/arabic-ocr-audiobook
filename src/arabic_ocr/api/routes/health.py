from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from arabic_ocr import __version__
from arabic_ocr.api.dependencies import get_container
from arabic_ocr.api.schemas.common import ComponentStatus, HealthResponse, ReadyResponse
from arabic_ocr.container import Container
from arabic_ocr.core.metrics import METRICS

router = APIRouter(tags=["service"])


@router.get("/health", response_model=HealthResponse, summary="Liveness (never touches models)")
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


def readiness(c: Container) -> ReadyResponse:
    comps = [
        ComponentStatus(name="database", ready=c.db.ping(), detail="sqlite"),
        ComponentStatus(name="storage", ready=c.storage.writable(), detail="local filesystem"),
    ]
    if c.quran is not None:
        complete = c.quran.is_complete
        comps.append(
            ComponentStatus(
                name="quran_text",
                ready=True,
                detail=f"{len(c.quran.ayahs)} ayahs" + ("" if complete else " (PARTIAL - tests only)"),
            )
        )
    else:
        comps.append(ComponentStatus(name="quran_text", ready=False, detail="Tanzil text not loaded"))
    comps.append(ComponentStatus(name="job_worker", ready=c.runner.alive(), detail=type(c.runner).__name__))
    for slot in (c.ocr, c.tts, c.recitation):
        h = slot.health()
        meta = slot.metadata()
        name = meta.provider if meta else "?"
        comps.append(
            ComponentStatus(name=f"{slot.family}_provider", ready=slot.loaded and h.ok, detail=f"{name}: {h.detail}")
        )
    return ReadyResponse(ready=all(x.ready for x in comps), components=comps)


@router.get(
    "/ready",
    response_model=ReadyResponse,
    summary="Readiness of database, storage, Quran text, worker, providers",
    responses={503: {"model": ReadyResponse}},
)
def ready(c: Container = Depends(get_container)):
    r = readiness(c)
    return JSONResponse(status_code=200 if r.ready else 503, content=r.model_dump())


@router.get("/metrics", summary="Operational metrics (no document content)")
def metrics() -> dict:
    return METRICS.snapshot()
