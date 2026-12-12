"""Model metadata and the model registry (`configs/models.yaml`)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ModelMetadata(BaseModel):
    name: str
    family: str  # ocr | tts | recitation
    provider: str
    model_id: str | None = None
    revision: str | None = None
    version: str | None = None
    license: str | None = None
    runtime: str | None = None
    input_format: str | None = None
    config: dict = Field(default_factory=dict)
    evaluation_status: str = "not_evaluated"
    evaluations: list[dict] = Field(default_factory=list)
    is_fake: bool = False
    notes: str | None = None


def load_registry(path: Path | None) -> list[ModelMetadata]:
    if path is None or not Path(path).exists():
        return []
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [ModelMetadata.model_validate(m) for m in data.get("models", [])]


def registry_entry(registry: list[ModelMetadata], provider: str) -> ModelMetadata | None:
    return next((m for m in registry if m.provider == provider), None)
