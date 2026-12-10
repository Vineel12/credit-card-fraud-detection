"""Thin HTTP client for the fraud detection API, used by the dashboard.

The dashboard only talks to the API (never to the model or database directly),
so it works the same against a local server, Docker Compose or AWS.
"""

from typing import Any, Dict, List

import httpx

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


class APIError(RuntimeError):
    """The API answered with an error, or could not be reached."""


class FraudAPI:
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        admin_key: str = "",
        http: httpx.Client | None = None,
        timeout: float = 30.0,
    ):
        headers = {"X-API-Key": api_key} if api_key else {}
        self.admin_headers = {"X-Admin-Key": admin_key} if admin_key else {}
        self.has_admin = bool(admin_key)
        self.http = http or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self.http.headers.update(headers)

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self.http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise APIError(f"Cannot reach the API: {exc}") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = response.text[:200]
            raise APIError(f"{response.status_code}: {detail}")
        return response.json()

    # --- read -------------------------------------------------------------
    def ready(self) -> Dict[str, Any]:
        response = self.http.get("/health/ready")  # 503 is a valid answer here
        return response.json()

    def health_metrics(self) -> Dict[str, Any]:
        return self._call("GET", "/metrics/health-metrics")

    def review_queue(
        self, limit: int = 50, flagged_only: bool = True, unlabelled_only: bool = True
    ) -> List[Dict[str, Any]]:
        params = {"limit": limit, "flagged_only": flagged_only, "unlabelled_only": unlabelled_only}
        return self._call("GET", "/api/v1/predictions", params=params)

    def feedback_stats(self) -> Dict[str, Any]:
        return self._call("GET", "/api/v1/feedback/stats")

    def models(self) -> Dict[str, Any]:
        return self._call("GET", "/api/v1/admin/models", headers=self.admin_headers)

    # --- score ------------------------------------------------------------
    def explain(self, transaction: Dict[str, float], num_features: int = 10) -> Dict[str, Any]:
        return self._call("POST", "/api/v1/explain", params={"num_features": num_features}, json=transaction)

    def predict_batch(self, transactions: List[Dict[str, float]]) -> Dict[str, Any]:
        return self._call("POST", "/api/v1/predict/batch", json={"transactions": transactions})

    # --- write ------------------------------------------------------------
    def feedback(
        self, prediction_id: str, is_fraud: bool, analyst: str = "", note: str = ""
    ) -> Dict[str, Any]:
        body = {
            "prediction_id": prediction_id,
            "is_fraud": is_fraud,
            "analyst": analyst or None,
            "note": note or None,
        }
        return self._call("POST", "/api/v1/feedback", json=body)

    def activate(self, version: str, reason: str = "", by: str = "dashboard") -> Dict[str, Any]:
        return self._call(
            "POST",
            f"/api/v1/admin/models/{version}/activate",
            headers=self.admin_headers,
            json={"reason": reason or None, "by": by},
        )
