"""Security middleware for authentication and security headers."""

import logging
from typing import Callable
from fastapi import Request, Response, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
import hashlib
import hmac


logger = logging.getLogger(__name__)


class SecurityMiddleware(BaseHTTPMiddleware):
    """Middleware for security features."""
    
    def __init__(self, app, api_key: str = None, enable_auth: bool = False):
        super().__init__(app)
        self.api_key = api_key
        self.enable_auth = enable_auth
        
        # Public endpoints that don't require authentication
        self.public_endpoints = {
            "/health/",
            "/health/live",
            "/docs",
            "/redoc",
            "/openapi.json",
            "/metrics/"
        }
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request with security checks."""
        
        # Check if endpoint requires authentication
        if self.enable_auth and self._requires_auth(request.url.path):
            await self._authenticate_request(request)
        
        # Process request
        response = await call_next(request)
        
        # Add security headers
        self._add_security_headers(response)
        
        return response
    
    def _requires_auth(self, path: str) -> bool:
        """Check if endpoint requires authentication."""
        return path not in self.public_endpoints
    
    async def _authenticate_request(self, request: Request) -> None:
        """Authenticate the request."""
        # Check for API key in header
        api_key = request.headers.get("X-API-Key")
        
        if not api_key:
            logger.warning(f"Missing API key for {request.url.path}")
            raise HTTPException(status_code=401, detail="API key required")
        
        # Validate API key
        if not self._validate_api_key(api_key):
            logger.warning(f"Invalid API key for {request.url.path}")
            raise HTTPException(status_code=401, detail="Invalid API key")
        
        logger.debug(f"Authentication successful for {request.url.path}")
    
    def _validate_api_key(self, provided_key: str) -> bool:
        """Validate the provided API key."""
        if not self.api_key:
            return True  # No API key configured
        
        # Use constant-time comparison to prevent timing attacks
        expected_key = self.api_key.encode('utf-8')
        provided_key_bytes = provided_key.encode('utf-8')
        
        return hmac.compare_digest(expected_key, provided_key_bytes)
    
    def _add_security_headers(self, response: Response) -> None:
        """Add security headers to response."""
        # Security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; "
            "font-src 'self'"
        )
        
        # Remove server information
        response.headers["Server"] = "FraudDetectionAPI"