from __future__ import annotations

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    family: str
    provider: str
    name: str | None = None
    model_id: str | None = None
    revision: str | None = None
    version: str | None = None
    license: str | None = None
    runtime: str | None = None
    input_format: str | None = None
    config: dict = Field(default_factory=dict)
    evaluation_status: str = "not_evaluated"
    is_fake: bool = False
    loaded: bool = False
    healthy: bool = False
    detail: str = ""


class ModelsResponse(BaseModel):
    ocr: ModelInfo
    tts: ModelInfo
    recitation: ModelInfo
    registry: list[ModelInfo]
