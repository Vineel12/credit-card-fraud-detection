"""Keep the documentation in sync with the code.

The original docs described endpoints, settings and metrics that did not
exist. These tests fail as soon as the docs and the code disagree again.
"""

import re
from pathlib import Path

import pytest

from src.api.main import create_app
from src.utils.config import Config

ROOT = Path(__file__).resolve().parents[2]
API_DOC = (ROOT / "docs" / "API.md").read_text(encoding="utf-8")
CONFIG_DOC = (ROOT / "docs" / "CONFIGURATION.md").read_text(encoding="utf-8")
MARKDOWN_FILES = [
    ROOT / "README.md",
    ROOT / "IMPROVEMENT_PLAN.md",
    *(ROOT / "docs").rglob("*.md"),
    *(ROOT / "deployment").rglob("*.md"),
]


def _app_routes():
    app = create_app(Config(_env_file=None))
    return {(method, path) for path, ops in app.openapi()["paths"].items() for method in ops}


def _documented_routes():
    """Rows of the endpoint table: | METHOD | `path` | ..."""
    routes = set()
    for method, paths in re.findall(r"^\| (GET|POST) \| (.+?) \|", API_DOC, flags=re.M):
        for path in re.findall(r"`([^`]+)`", paths):
            routes.add((method.lower(), path))
    return routes


def test_every_api_route_is_documented():
    undocumented = _app_routes() - _documented_routes()
    assert not undocumented, f"Routes missing from docs/API.md: {sorted(undocumented)}"


def test_documented_routes_exist():
    app_paths = {path for _, path in _app_routes()} | {"/docs", "/redoc", "/openapi.json"}
    missing = {path for _, path in _documented_routes()} - app_paths
    assert not missing, f"docs/API.md documents routes that don't exist: {sorted(missing)}"


def test_every_setting_is_documented():
    missing = [name.upper() for name in Config.model_fields if name.upper() not in CONFIG_DOC]
    missing.remove("BASE_DIR")  # internal: the project root
    assert not missing, f"Settings missing from docs/CONFIGURATION.md: {missing}"


def test_documented_settings_exist():
    documented = set(re.findall(r"^\| `([A-Z_]+)`", CONFIG_DOC, flags=re.M))
    known = {name.upper() for name in Config.model_fields} | {"FORWARDED_ALLOW_IPS", "GRAFANA_ADMIN_PASSWORD"}
    assert documented <= known, f"Unknown settings in docs/CONFIGURATION.md: {sorted(documented - known)}"


def test_documented_metrics_are_exported(client, sample_transaction):
    client.post("/api/v1/predict/batch", json={"transactions": [sample_transaction] * 60})
    exported = client.get("/metrics/").text
    section = API_DOC.split("## Prometheus metrics", 1)[1]
    documented = re.findall(r"^\| `([a-z_]+)` \|", section, flags=re.M)
    assert len(documented) >= 8
    missing = [m for m in documented if m not in exported]
    assert not missing, f"docs/API.md lists metrics the app doesn't export: {missing}"


@pytest.mark.parametrize("md_file", MARKDOWN_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(md_file):
    text = md_file.read_text(encoding="utf-8")
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        path = target.split("#")[0]
        if path and not (md_file.parent / path).exists():
            broken.append(target)
    assert not broken, f"Broken links in {md_file.relative_to(ROOT)}: {broken}"
