"""Monitoring middleware: request counts, latency and in-flight requests."""

import logging
import time
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.routing import Match

from ..routes.metrics import record_api_request, update_active_connections

logger = logging.getLogger(__name__)

SLOW_REQUEST_SECONDS = 1.0


def route_template(request: Request) -> str:
    """The matched route's path template (e.g. /api/v1/predict).

    Raw paths are not used as labels: scanners hitting random URLs would
    create unlimited metric series.
    """
    route = request.scope.get("route")
    template = getattr(route, "path", None)
    if not template:
        # Built-in routes like /docs and /openapi.json don't record the
        # matched route in the scope; match them against top-level routes.
        for candidate in request.app.routes:
            path = getattr(candidate, "path", None)
            if path and candidate.matches(request.scope)[0] == Match.FULL:
                return path
        return "unmatched"

    # Routes inside an included router report their path *without* the
    # router prefix (e.g. "/predict"). The prefix is static, so it is the
    # leading segments of the real path that the template doesn't cover.
    template_parts = template.split("/")[1:]
    path_parts = request.scope["path"].split("/")[1:]
    if len(path_parts) <= len(template_parts):
        return template
    prefix = "/".join(path_parts[: len(path_parts) - len(template_parts)])
    return f"/{prefix}{template}"


class MonitoringMiddleware(BaseHTTPMiddleware):
    def __init__(self, app):
        super().__init__(app)
        self.active_requests = 0

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        self.active_requests += 1
        update_active_connections(self.active_requests)
        start_time = time.perf_counter()
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration = time.perf_counter() - start_time
            endpoint = route_template(request)
            record_api_request(request.method, endpoint, status_code, duration)
            if duration > SLOW_REQUEST_SECONDS:
                logger.warning("Slow request", extra={"endpoint": endpoint, "duration_s": round(duration, 3)})
            self.active_requests -= 1
            update_active_connections(self.active_requests)
