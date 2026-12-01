"""Request logging middleware: assigns a request ID and logs each request."""

import logging
import time
import uuid
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from ...utils.logging import request_id_var

logger = logging.getLogger(__name__)


class LoggingMiddleware(BaseHTTPMiddleware):
    """Assign a request ID (or reuse a valid incoming X-Request-ID) and log the request."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = self._incoming_request_id(request) or str(uuid.uuid4())
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        start_time = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "Request failed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": round((time.perf_counter() - start_time) * 1000, 2),
                },
            )
            raise
        else:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.info(
                "Request completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                    "client": request.client.host if request.client else None,
                },
            )
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Process-Time-Ms"] = str(duration_ms)
            return response
        finally:
            request_id_var.reset(token)

    @staticmethod
    def _incoming_request_id(request: Request) -> str | None:
        """Accept a caller's X-Request-ID only if it is a short, safe token."""
        value = request.headers.get("x-request-id", "")
        if 0 < len(value) <= 64 and all(c.isalnum() or c in "-_" for c in value):
            return value
        return None
