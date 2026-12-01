import json
import sys

import pytest

from src import train
from tests.conftest import make_synthetic_data


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "transactions.csv"
    make_synthetic_data(n_rows=2000).to_csv(path, index=False)
    return path


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["src.train", *args])
    for var in ("FRAUD_THRESHOLD", "MODEL_VERSION"):
        monkeypatch.delenv(var, raising=False)
    train.main()


def test_cli_trains_saves_and_reports(monkeypatch, tmp_path, csv_path, capsys):
    run_cli(
        monkeypatch,
        "--data",
        str(csv_path),
        "--version",
        "v9.9",
        "--output-dir",
        str(tmp_path / "models"),
        "--report-dir",
        str(tmp_path / "reports"),
    )

    assert (tmp_path / "models" / "model_v9.9.json").exists()
    metadata = json.loads((tmp_path / "models" / "metadata_v9.9.json").read_text())
    assert metadata["format"] == "xgboost-json"
    assert "Time" not in metadata["feature_names"]

    report = (tmp_path / "reports" / "training_report_v9.9.md").read_text()
    assert "| **Test** |" in report
    assert report.isascii()  # printable on a Windows console
    assert "Training report - v9.9" in capsys.readouterr().out


def test_cli_cost_strategy_and_legacy_features(monkeypatch, tmp_path, csv_path):
    run_cli(
        monkeypatch,
        "--data",
        str(csv_path),
        "--version",
        "v9.8",
        "--output-dir",
        str(tmp_path),
        "--report-dir",
        str(tmp_path),
        "--features",
        "legacy",
        "--threshold-strategy",
        "cost",
        "--cost-fn",
        "500",
        "--cost-fp",
        "1",
        "--scale-pos-weight",
        "none",
    )

    metadata = json.loads((tmp_path / "metadata_v9.8.json").read_text())
    assert metadata["feature_names"][0] == "Time"
    metrics = metadata["training_metrics"]
    assert metrics["threshold_strategy"] == "cost"
    assert metrics["costs"] == {"missed_fraud": 500.0, "false_alarm": 1.0}
    assert metrics["scale_pos_weight"]["value"] == 1.0


def test_cli_missing_data_exits(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="Dataset not found"):
        run_cli(monkeypatch, "--data", str(tmp_path / "missing.csv"))
