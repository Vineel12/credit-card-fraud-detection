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


def test_cli_params_file_and_calibration(monkeypatch, tmp_path, csv_path):
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"max_depth": 3, "n_estimators": 150, "scale_pos_weight": 5.0}))
    run_cli(
        monkeypatch,
        "--data",
        str(csv_path),
        "--version",
        "v9.7",
        "--output-dir",
        str(tmp_path),
        "--report-dir",
        str(tmp_path),
        "--params",
        str(params),
        "--calibration",
        "platt",
    )

    metadata = json.loads((tmp_path / "metadata_v9.7.json").read_text())
    assert metadata["calibration"]["method"] == "platt"
    assert metadata["training_metrics"]["xgb_params"]["max_depth"] == 3
    assert metadata["training_metrics"]["scale_pos_weight"] == {"strategy": "params", "value": 5.0}
    report = (tmp_path / "training_report_v9.7.md").read_text()
    assert "## Calibration (platt" in report
    assert report.isascii()


def test_cli_logs_to_mlflow(monkeypatch, tmp_path, csv_path):
    mlflow = pytest.importorskip("mlflow")  # optional dependency (requirements-ml.txt)
    tracking = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking)
    monkeypatch.chdir(tmp_path)  # MLflow's default artifact folder is relative to the working directory
    run_cli(
        monkeypatch,
        "--data",
        str(csv_path),
        "--version",
        "v9.6",
        "--output-dir",
        str(tmp_path),
        "--report-dir",
        str(tmp_path),
        "--mlflow",
        "--mlflow-experiment",
        "test-exp",
    )

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking)
    experiment = client.get_experiment_by_name("test-exp")
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.data.params["version"] == "v9.6"
    assert run.data.metrics["test_pr_auc"] > 0.5
    artifacts = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert {"model_v9.6.json", "metadata_v9.6.json", "training_report_v9.6.md"} <= artifacts
