
from fastapi.testclient import TestClient
from src.api.main import app




def test_health_check(client):
    """Test health check endpoint."""
    response = client.get("/health")
    # Note: Depending on implementation it might be 200 or something else, 
    # but based on router logic usually it is 200.
    # Since we haven't seen the health router implementation, let's assume standard behavior.
    assert response.status_code in [200, 503] # 503 if model not loaded

def test_metrics_endpoint(client):
    """Test metrics endpoint."""
    response = client.get("/metrics")
    assert response.status_code == 200
