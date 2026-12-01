"""Keep the monitoring config in sync with the app.

The original alert rules referred to metrics the app never exported, so they
could never fire. These tests fail if that happens again.
"""

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
MONITORING = ROOT / "deployment" / "monitoring"
RULES = MONITORING / "prometheus" / "alert_rules.yml"
DASHBOARD = MONITORING / "grafana" / "dashboards" / "fraud-api.json"

# Metric names in our namespaces (plus Prometheus' built-in `up`)
METRIC_RE = re.compile(r"\b(fraud_[a-z_]+|api_[a-z_]+|active_connections|up)\b")
SUFFIXES = ("_bucket", "_sum", "_count")


def _rule_expressions():
    rules = yaml.safe_load(RULES.read_text())
    return [rule for group in rules["groups"] for rule in group["rules"]]


def _dashboard_expressions():
    dashboard = json.loads(DASHBOARD.read_text())
    return [t["expr"] for p in dashboard["panels"] for t in p.get("targets", [])]


def _metric_names(expressions):
    names = set()
    for expr in expressions:
        for name in METRIC_RE.findall(expr):
            for suffix in SUFFIXES:
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
            names.add(name)
    names.discard("up")  # built into Prometheus, not exported by the app
    return names


@pytest.fixture
def exported_metrics(client, sample_transaction):
    """Metric names the running app exports once it has served traffic."""
    client.post("/api/v1/predict", json=sample_transaction)
    client.post("/api/v1/predict/batch", json={"transactions": [sample_transaction] * 60})
    text = client.get("/metrics/").text
    return {line.split("{")[0].split()[0] for line in text.splitlines() if line and not line.startswith("#")}


def _assert_exported(names, exported):
    def exists(name):
        return any(e == name or e.startswith(name + "_") for e in exported)

    missing = sorted(n for n in names if not exists(n))
    assert not missing, f"Not exported by the app: {missing}"


def test_alert_rules_are_well_formed():
    rules = _rule_expressions()
    assert len(rules) >= 5
    for rule in rules:
        assert {"alert", "expr", "labels", "annotations"} <= rule.keys(), rule.get("alert")
        assert rule["labels"]["severity"] in {"critical", "warning", "info"}
        assert rule["annotations"]["summary"]


def test_alert_rules_use_exported_metrics(exported_metrics):
    _assert_exported(_metric_names(rule["expr"] for rule in _rule_expressions()), exported_metrics)


def test_dashboard_uses_exported_metrics(exported_metrics):
    _assert_exported(_metric_names(_dashboard_expressions()), exported_metrics)


def test_dashboard_panels_have_unique_ids_and_datasource():
    dashboard = json.loads(DASHBOARD.read_text())
    ids = [p["id"] for p in dashboard["panels"]]
    assert len(ids) == len(set(ids))
    for p in dashboard["panels"]:
        if p["type"] != "row":
            assert p["datasource"]["uid"] == "prometheus"


def test_compose_mounts_existing_files():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text())
    for name, service in compose["services"].items():
        for volume in service.get("volumes", []):
            source = volume.split(":")[0]
            if source.startswith("."):
                assert (ROOT / source).exists(), f"{name}: {source} does not exist"
