import json
import sys

import pytest

from src.models import registry as registry_module
from src.models.registry import ModelRegistry, UnknownModelVersion
from tests.conftest import TEST_API_KEY, TEST_VERSION

ADMIN_KEY = "test-admin-key"
OTHER_VERSION = "v0.0.2"


@pytest.fixture
def second_version(_session_trained, test_config):
    """Save the session model again as another version with a different threshold."""
    _session_trained.save_model(test_config.models_dir)  # TEST_VERSION
    original = (_session_trained.model_version, _session_trained.threshold)
    _session_trained.model_version, _session_trained.threshold = OTHER_VERSION, 0.123
    try:
        _session_trained.save_model(test_config.models_dir)
    finally:
        _session_trained.model_version, _session_trained.threshold = original
    return OTHER_VERSION


@pytest.fixture
def admin_client(make_client, second_version):
    return make_client(admin_api_key=ADMIN_KEY, model_reload_interval=0)


ADMIN = {"X-Admin-Key": ADMIN_KEY}


# --- Registry ---------------------------------------------------------------


def test_registry_starts_empty(tmp_path):
    registry = ModelRegistry(tmp_path)
    assert registry.read() == {"active": None, "events": []}
    assert registry.active_version(default="v9") == "v9"


def test_registry_activation_and_history(test_config, second_version):
    registry = ModelRegistry(test_config.models_dir)
    registry.set_active(TEST_VERSION, by="ana", reason="first")
    registry.set_active(second_version, by="bob")
    registry.record_event("candidate_rejected", "v9.9", by="retrain", pr_auc=0.5)
    state = registry.read()
    assert state["active"] == second_version
    assert [e["action"] for e in state["events"]] == ["activate", "activate", "candidate_rejected"]
    assert state["events"][1]["previous"] == TEST_VERSION
    assert state["events"][2]["pr_auc"] == 0.5
    with pytest.raises(UnknownModelVersion):
        registry.set_active("v404")
    assert not list(test_config.models_dir.glob(".registry-*"))  # atomic write leaves no temp files


def test_registry_lists_versions_with_metrics(test_config, second_version):
    versions = {v["version"]: v for v in ModelRegistry(test_config.models_dir).available_versions()}
    assert set(versions) == {TEST_VERSION, second_version}
    assert versions[second_version]["threshold"] == 0.123
    assert versions[TEST_VERSION]["test_metrics"]["pr_auc"] > 0.9


def test_registry_cli(test_config, second_version, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "registry",
            "--models-dir",
            str(test_config.models_dir),
            "activate",
            second_version,
            "--reason",
            "cli test",
            "--by",
            "tester",
        ],
    )
    registry_module.main()
    assert ModelRegistry(test_config.models_dir).active_version() == second_version
    monkeypatch.setattr(sys, "argv", ["registry", "--models-dir", str(test_config.models_dir), "list"])
    registry_module.main()
    out = capsys.readouterr().out
    assert f"* {second_version}" in out and "cli test" in out
    monkeypatch.setattr(
        sys, "argv", ["registry", "--models-dir", str(test_config.models_dir), "activate", "v404"]
    )
    with pytest.raises(SystemExit, match="No model files"):
        registry_module.main()


# --- Startup ----------------------------------------------------------------


def test_startup_serves_registry_version(make_client, second_version, test_config, sample_transaction):
    ModelRegistry(test_config.models_dir).set_active(second_version, by="test")
    client = make_client()  # MODEL_VERSION is TEST_VERSION, but the registry wins
    body = client.post("/api/v1/predict", json=sample_transaction).json()
    assert body["model_version"] == second_version
    assert body["threshold_used"] == 0.123


# --- Admin endpoints ----------------------------------------------------------


def test_admin_disabled_without_key(client):
    assert client.get("/api/v1/admin/models").status_code == 403


def test_admin_requires_correct_key(admin_client):
    assert admin_client.get("/api/v1/admin/models").status_code == 401
    assert admin_client.get("/api/v1/admin/models", headers={"X-Admin-Key": "wrong"}).status_code == 401
    # the normal API key is not an admin key
    assert admin_client.get("/api/v1/admin/models", headers={"X-API-Key": TEST_API_KEY}).status_code == 401


def test_list_models(admin_client, second_version):
    body = admin_client.get("/api/v1/admin/models", headers=ADMIN).json()
    assert body["serving"] == TEST_VERSION
    assert body["registry_active"] is None
    assert {v["version"] for v in body["versions"]} == {TEST_VERSION, second_version}


def test_activate_switches_without_restart(admin_client, second_version, sample_transaction, test_config):
    before = admin_client.post("/api/v1/predict", json=sample_transaction).json()
    assert before["model_version"] == TEST_VERSION

    response = admin_client.post(
        f"/api/v1/admin/models/{second_version}/activate", headers=ADMIN, json={"reason": "test", "by": "ana"}
    )
    assert response.status_code == 200
    assert response.json()["serving"] == second_version

    after = admin_client.post("/api/v1/predict", json=sample_transaction).json()
    assert after["model_version"] == second_version and after["threshold_used"] == 0.123
    assert admin_client.get("/health/ready").json()["model_version"] == second_version
    event = ModelRegistry(test_config.models_dir).read()["events"][-1]
    assert event | {"time": None} == {
        "time": None,
        "action": "activate",
        "version": second_version,
        "previous": None,
        "by": "ana",
        "reason": "test",
    }


def test_activate_unknown_version(admin_client):
    assert admin_client.post("/api/v1/admin/models/v404/activate", headers=ADMIN).status_code == 404


def test_broken_version_never_replaces_working_model(admin_client, test_config, sample_transaction):
    (test_config.models_dir / "model_vbroken.json").write_text("not a model")
    (test_config.models_dir / "metadata_vbroken.json").write_text(json.dumps({"feature_names": []}))
    response = admin_client.post("/api/v1/admin/models/vbroken/activate", headers=ADMIN)
    assert response.status_code == 422
    assert (
        admin_client.post("/api/v1/predict", json=sample_transaction).json()["model_version"] == TEST_VERSION
    )
    assert ModelRegistry(test_config.models_dir).active_version() is None  # registry untouched


# --- Hot reload from the registry ---------------------------------------------


def test_hot_reload_follows_registry(admin_client, second_version, test_config, sample_transaction):
    manager = admin_client.app.state.model_manager
    assert manager.sync_with_registry() is False  # no registry yet
    ModelRegistry(test_config.models_dir).set_active(second_version, by="other-process")
    assert manager.sync_with_registry() is True
    assert (
        admin_client.post("/api/v1/predict", json=sample_transaction).json()["model_version"]
        == second_version
    )
    assert manager.sync_with_registry() is False  # already in sync


def test_hot_reload_ignores_unloadable_version(admin_client, test_config):
    (test_config.models_dir / "model_vbroken.json").write_text("not a model")
    (test_config.models_dir / "metadata_vbroken.json").write_text("{}")
    ModelRegistry(test_config.models_dir).set_active("vbroken", by="test")
    manager = admin_client.app.state.model_manager
    assert manager.sync_with_registry() is False
    assert manager.serving_version == TEST_VERSION


@pytest.mark.parametrize(
    ("admin_key", "api_key", "message"),
    [("your-secret-api-key", "k", "placeholder"), ("same-key", "same-key", "must differ")],
)
def test_admin_key_validation(test_config, admin_key, api_key, message):
    from src.api.main import validate_security_config

    test_config.admin_api_key = admin_key
    test_config.api_key = api_key
    with pytest.raises(RuntimeError, match=message):
        validate_security_config(test_config)
