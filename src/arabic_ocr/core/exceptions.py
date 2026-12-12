"""Application-level exceptions. Services and pipelines raise these; only the API layer maps
them to HTTP. Messages must be safe to show to a client: no paths, secrets or document text."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ErrorDetail:
    message: str
    field: str | None = None


@dataclass
class AppError(Exception):
    message: str
    details: list[ErrorDetail] = field(default_factory=list)
    code: str = "internal_error"

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


class ValidationError(AppError):
    def __init__(self, message: str, details: list[ErrorDetail] | None = None, code: str = "validation_error"):
        super().__init__(message, details or [], code)


class NotFoundError(AppError):
    def __init__(self, message: str, code: str = "not_found"):
        super().__init__(message, [], code)


class ConflictError(AppError):
    def __init__(self, message: str, code: str = "conflict"):
        super().__init__(message, [], code)


class UnsupportedMediaError(AppError):
    def __init__(self, message: str):
        super().__init__(message, [], "unsupported_media_type")


class PayloadTooLargeError(AppError):
    def __init__(self, message: str):
        super().__init__(message, [], "payload_too_large")


class ProviderUnavailableError(AppError):
    def __init__(self, message: str, family: str = ""):
        super().__init__(message, [], "provider_unavailable")
        self.family = family


class ProcessingError(AppError):
    def __init__(self, message: str):
        super().__init__(message, [], "processing_error")


class InternalError(AppError):
    def __init__(self, message: str = "Unexpected internal error."):
        super().__init__(message, [], "internal_error")
