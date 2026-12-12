from __future__ import annotations

from fastapi import APIRouter, Depends

from arabic_ocr.api.dependencies import get_container
from arabic_ocr.api.schemas.models import ModelInfo, ModelsResponse
from arabic_ocr.container import Container, ProviderSlot
from arabic_ocr.mlops.model_metadata import registry_entry

router = APIRouter(tags=["models"])


def _info(slot: ProviderSlot, c: Container) -> ModelInfo:
    m = slot.metadata()
    h = slot.health()
    if m is None:
        return ModelInfo(family=slot.family, provider="unavailable", loaded=False, healthy=False, detail=h.detail)
    reg = registry_entry(c.registry, m.provider)
    return ModelInfo(
        family=slot.family,
        provider=m.provider,
        name=m.name,
        model_id=m.model_id,
        revision=m.revision,
        version=m.version,
        license=m.license or (reg.license if reg else None),
        runtime=m.runtime,
        input_format=m.input_format,
        config=m.config,
        evaluation_status=reg.evaluation_status if reg else m.evaluation_status,
        is_fake=m.is_fake,
        loaded=slot.loaded,
        healthy=h.ok,
        detail=h.detail,
    )


@router.get("/models", response_model=ModelsResponse, summary="Configured providers, metadata and health")
def models(c: Container = Depends(get_container)) -> ModelsResponse:
    return ModelsResponse(
        ocr=_info(c.ocr, c),
        tts=_info(c.tts, c),
        recitation=_info(c.recitation, c),
        registry=[
            ModelInfo(
                family=m.family,
                provider=m.provider,
                name=m.name,
                model_id=m.model_id,
                revision=m.revision,
                version=m.version,
                license=m.license,
                runtime=m.runtime,
                input_format=m.input_format,
                config=m.config,
                evaluation_status=m.evaluation_status,
                is_fake=m.is_fake,
            )
            for m in c.registry
        ],
    )
