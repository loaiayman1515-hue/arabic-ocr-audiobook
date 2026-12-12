"""Central translation of application exceptions into ONE error shape. Services never raise HTTP
exceptions. Responses never include stack traces, file paths or secrets."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from arabic_ocr.core.exceptions import (
    AppError,
    ConflictError,
    InternalError,
    NotFoundError,
    PayloadTooLargeError,
    ProcessingError,
    ProviderUnavailableError,
    UnsupportedMediaError,
    ValidationError,
)
from arabic_ocr.core.logging import get_logger
from arabic_ocr.core.metrics import METRICS

log = get_logger(__name__)

STATUS = {
    ValidationError: 422,
    NotFoundError: 404,
    ConflictError: 409,
    UnsupportedMediaError: 415,
    PayloadTooLargeError: 413,
    ProviderUnavailableError: 503,
    ProcessingError: 500,
    InternalError: 500,
}
HTTP_CODES = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
}


def error_json(status: int, code: str, message: str, details: list[dict] | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"error": {"code": code, "message": message, "details": details or []}}
    )


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_req: Request, exc: AppError):
        status = next((s for cls, s in STATUS.items() if isinstance(exc, cls)), 500)
        if isinstance(exc, ProviderUnavailableError):
            METRICS.inc("provider_errors_total", {"family": exc.family or "unknown"})
        return error_json(
            status, exc.code, exc.message, [{"field": d.field, "message": d.message} for d in exc.details]
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(_req: Request, exc: RequestValidationError):
        details = []
        for e in exc.errors():
            loc = [str(x) for x in e.get("loc", ()) if x not in ("body", "query", "path", "form")]
            details.append({"field": ".".join(loc) or None, "message": e.get("msg", "invalid value")})
        return error_json(422, "validation_error", "The request is invalid.", details)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_req: Request, exc: StarletteHTTPException):
        code = HTTP_CODES.get(exc.status_code, "http_error")
        msg = "Resource not found." if exc.status_code == 404 else str(exc.detail)
        return error_json(exc.status_code, code, msg)

    @app.exception_handler(Exception)
    async def _unexpected(_req: Request, exc: Exception):
        log.exception("unhandled error", extra={"error_type": type(exc).__name__})
        return error_json(500, "internal_error", "Unexpected internal error.")
