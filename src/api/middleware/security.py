"""Security middleware that adds standard security headers to every response.

Authentication is NOT done here: raising HTTPException inside a
BaseHTTPMiddleware turns into a 500. API-key auth lives in
``src.api.dependencies.require_api_key`` and is attached to the routes
that need it.
"""

from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware


# JSON API responses never need to load anything, so lock them down fully.
API_CSP = "default-src 'none'; frame-ancestors 'none'"


class SecurityMiddleware(BaseHTTPMiddleware):
    """Middleware that adds security headers."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Server"] = "FraudDetectionAPI"

        # The /docs and /redoc HTML pages load Swagger/ReDoc from a CDN, so a
        # strict CSP would break them. Apply it to everything else.
        if not response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Content-Security-Policy"] = API_CSP

        return response
