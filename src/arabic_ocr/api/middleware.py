"""Request ID, access log and request metrics (pure ASGI, so streaming responses are untouched)."""

from __future__ import annotations

import re
import time
import uuid

from arabic_ocr.core.logging import get_logger, request_id_var
from arabic_ocr.core.metrics import METRICS

log = get_logger("arabic_ocr.access")
_RID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class RequestContextMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        rid = incoming if _RID_RE.match(incoming or "") else uuid.uuid4().hex
        token = request_id_var.set(rid)
        status = {"code": 500}
        t0 = time.perf_counter()

        async def _send(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-request-id", rid.encode())]
            await send(message)

        try:
            await self.app(scope, receive, _send)
        finally:
            dt = time.perf_counter() - t0
            route = scope.get("route")
            path = getattr(route, "path", None) or "unmatched"
            labels = {"route": f"{scope.get('method', '')} {path}", "status": str(status["code"])}
            METRICS.inc("http_requests_total", labels)
            METRICS.observe("http_request_seconds", dt, {"route": labels["route"]})
            log.info(
                "request",
                extra={
                    "method": scope.get("method"),
                    "route": path,
                    "status": status["code"],
                    "duration_ms": round(dt * 1000, 1),
                },
            )
            request_id_var.reset(token)
