"""Monitoring middleware for performance tracking."""

import time
import logging
from typing import Callable
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from ..routes.metrics import record_api_request, update_active_connections


logger = logging.getLogger(__name__)


class MonitoringMiddleware(BaseHTTPMiddleware):
    """Middleware for monitoring and metrics collection."""
    
    def __init__(self, app):
        super().__init__(app)
        self.active_requests = 0
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request with monitoring."""
        # Track active connections
        self.active_requests += 1
        update_active_connections(self.active_requests)
        
        start_time = time.time()
        method = request.method
        path = request.url.path
        
        try:
            # Process request
            response = await call_next(request)
            
            # Record metrics
            processing_time = time.time() - start_time
            status_code = response.status_code
            
            # Record API request metrics
            record_api_request(method, path, status_code)
            
            # Add performance headers
            response.headers["X-Response-Time"] = f"{processing_time:.4f}"
            
            # Log performance if slow
            if processing_time > 1.0:  # Log requests taking more than 1 second
                logger.warning(
                    f"Slow request: {method} {path} took {processing_time:.4f}s"
                )
            
            return response
            
        except Exception as e:
            # Record error metrics
            record_api_request(method, path, 500)
            
            processing_time = time.time() - start_time
            logger.error(
                f"Request error: {method} {path} failed after {processing_time:.4f}s - {str(e)}"
            )
            
            raise
            
        finally:
            # Update active connections
            self.active_requests -= 1
            update_active_connections(self.active_requests)