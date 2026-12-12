from __future__ import annotations

from pydantic import BaseModel, Field


class ErrorDetailSchema(BaseModel):
    field: str | None = None
    message: str


class ErrorBody(BaseModel):
    code: str = Field(examples=["provider_unavailable"])
    message: str = Field(examples=["The OCR provider is currently unavailable."])
    details: list[ErrorDetailSchema] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str


class ComponentStatus(BaseModel):
    name: str
    ready: bool
    detail: str = ""


class ReadyResponse(BaseModel):
    ready: bool
    components: list[ComponentStatus]


def error_responses(*codes: int) -> dict:
    return {c: {"model": ErrorResponse} for c in codes}
