"""Admin endpoints: list model versions and switch the served one.

Protected by ADMIN_API_KEY (header `X-Admin-Key`), separate from API_KEY, so
a client that can score transactions cannot change the model.
"""

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request

from ...models.registry import UnknownModelVersion
from ..model_manager import ModelManager
from ..schemas import ActivateModelRequest

router = APIRouter()


def get_model_manager(request: Request) -> ModelManager:
    return request.app.state.model_manager


@router.get("/models")
def list_models(manager: ModelManager = Depends(get_model_manager)) -> Dict[str, Any]:
    """Available versions with test metrics, the version being served, and recent changes."""
    return manager.status()


@router.post("/models/{version}/activate")
def activate_model(
    version: str,
    body: ActivateModelRequest | None = None,
    manager: ModelManager = Depends(get_model_manager),
) -> Dict[str, Any]:
    """Load `version` and serve it from now on. Other API processes follow via the registry."""
    body = body or ActivateModelRequest()
    try:
        manager.activate(version, by=body.by or "admin-api", reason=body.reason)
    except (UnknownModelVersion, FileNotFoundError):
        raise HTTPException(status_code=404, detail=f"No model files for version {version!r}") from None
    except Exception:
        raise HTTPException(
            status_code=422, detail="Model could not be loaded; the current model is still being served"
        ) from None
    return manager.status()
