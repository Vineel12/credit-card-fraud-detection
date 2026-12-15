"""Train, evaluate and save a fraud detection model.

Examples:
    python -m src.train
    python -m src.train --version v2.4 --threshold-strategy cost --cost-fn 200 --cost-fp 5
    python -m src.train --params reports/tuning/xgb_best_params.json --calibration platt
    python -m src.train --version v2.1 --keep-duplicates    # the v2.1 split
    python -m src.train --mlflow        # also log the run to MLflow (pip install -r requirements-ml.txt)

Writes models/model_<version>.json + models/metadata_<version>.json and a
human-readable report to reports/training_report_<version>.md.
"""

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from .models.features import DEFAULT_FEATURES, LEGACY_FEATURES
from .models.fraud_detector import FraudDetector
from .utils.config import Config
from .utils.logging import setup_logging

FEATURE_SETS = {"default": DEFAULT_FEATURES, "legacy": LEGACY_FEATURES}
DEFAULT_CALIBRATION = "platt"  # chosen in reports/calibration_comparison.md


def parse_args(config: Config) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=config.data_dir / "raw" / "creditcard.csv",
        help="CSV with Time, V1..V28, Amount and Class columns",
    )
    parser.add_argument("--version", default=config.model_version, help="model version tag")
    parser.add_argument("--output-dir", type=Path, default=config.models_dir)
    parser.add_argument("--report-dir", type=Path, default=config.base_dir / "reports")
    parser.add_argument(
        "--features",
        choices=FEATURE_SETS,
        default="default",
        help="'default' = V1..V28 + Amount; 'legacy' also includes Time",
    )
    parser.add_argument(
        "--scale-pos-weight",
        choices=["tuned", "none", "sqrt", "balanced"],
        default="tuned",
        help="class weight for fraud; 'tuned' = the Optuna result (2.8). Ignored if --params sets it",
    )
    parser.add_argument("--threshold-strategy", choices=["f1", "cost"], default="f1")
    parser.add_argument("--cost-fn", type=float, default=100.0, help="cost of one missed fraud")
    parser.add_argument("--cost-fp", type=float, default=5.0, help="cost of one false alarm")
    parser.add_argument(
        "--params", type=Path, help="JSON file of XGBoost parameters (e.g. from scripts/tune_xgboost.py)"
    )
    parser.add_argument(
        "--calibration",
        choices=["platt", "isotonic", "none"],
        default=DEFAULT_CALIBRATION,
        help="map raw scores to calibrated probabilities (fitted on validation)",
    )
    parser.add_argument(
        "--split",
        choices=["random", "time"],
        default="random",
        help="'random' = stratified; 'time' = train on the earliest, test on the latest transactions",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="do not remove repeated transactions before splitting (how models up to v2.1 were trained)",
    )
    parser.add_argument("--seed", type=int, default=config.random_state)
    parser.add_argument("--mlflow", action="store_true", help="log params, metrics and artifacts to MLflow")
    parser.add_argument("--mlflow-experiment", default="fraud-detection")
    return parser.parse_args()


def format_report(version: str, data_path: Path, metrics: Dict[str, Any], seconds: float) -> str:
    """Markdown summary of a training run."""

    def row(name: str, m: Dict[str, Any]) -> str:
        cm = m["confusion_matrix"]
        return (
            f"| {name} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1_score']:.4f} | {m['recall_at_precision_90']:.4f} | "
            f"{cm['tp']} / {cm['fp']} / {cm['fn']} / {cm['tn']} | {m['cost']:,.0f} |"
        )

    val, test = metrics["validation"], metrics["test"]
    sizes = metrics["split_sizes"]
    prob = metrics["test_probability_range"]
    spw = metrics["scale_pos_weight"]
    return "\n".join(
        [
            f"# Training report - {version}",
            "",
            f"- Data: `{data_path.name}`. Split: train {sizes['train']:,} / validation {sizes['validation']:,} / test {sizes['test']:,} ({metrics.get('split_strategy', 'random')} split)",
            "- Repeated transactions: "
            + ("removed before splitting" if metrics.get("deduplicated") else "kept"),
            f"- Training time: {seconds:.1f} s, best_iteration: {metrics['best_iteration']}",
            f"- scale_pos_weight: {spw['strategy']} ({spw['value']:.1f})",
            f"- Threshold: **{test['threshold']:.4f}**, chosen on validation by `{metrics['threshold_strategy']}` "
            f"(costs: missed fraud {metrics['costs']['missed_fraud']:g}, false alarm {metrics['costs']['false_alarm']:g})",
            f"- Test probability range: min {prob['min']:.4f}, median {prob['median']:.4f}, max {prob['max']:.4f}",
            "",
            "| Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall @ P>=0.9 | TP / FP / FN / TN | Cost |",
            "|---|---|---|---|---|---|---|---|---|",
            row("Validation", val),
            row("**Test**", test),
            "",
            "The test split is used only for this report. The threshold and early stopping both use validation.",
            "",
            *format_calibration(metrics.get("calibration")),
        ]
    )


def format_calibration(calibration: Dict[str, Any] | None) -> list:
    """Report section comparing raw and calibrated probabilities on test."""
    if not calibration or calibration["method"] == "none":
        return []
    raw, cal = calibration["test_uncalibrated"], calibration["test_calibrated"]
    lines = [
        f"## Calibration ({calibration['method']}, fitted on validation)",
        "",
        "| Test split | Brier score | Log loss | Mean predicted | Observed fraud rate |",
        "|---|---|---|---|---|",
        f"| Raw scores | {raw['brier']:.6f} | {raw['log_loss']:.5f} | {raw['mean_predicted']:.5f} | {raw['observed_rate']:.5f} |",
        f"| Calibrated | {cal['brier']:.6f} | {cal['log_loss']:.5f} | {cal['mean_predicted']:.5f} | {cal['observed_rate']:.5f} |",
        "",
        "Calibrated probabilities by score band (test split):",
        "",
        "| Band | Transactions | Mean predicted | Observed fraud rate |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {b['band']} | {b['n']:,} | {b['mean_predicted']:.4f} | {b['observed_fraud_rate']:.4f} |"
        for b in cal["bands"]
    ]
    return [*lines, ""]


def log_to_mlflow(
    args: argparse.Namespace, metrics: Dict[str, Any], output_dir: Path, report_path: Path
) -> str:
    """Log one training run to MLflow; returns the run ID.

    Uses MLFLOW_TRACKING_URI if set, otherwise MLflow's default local store.
    """
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise SystemExit("--mlflow needs MLflow: pip install -r requirements-ml.txt") from exc

    mlflow.set_experiment(args.mlflow_experiment)
    with mlflow.start_run(run_name=args.version) as run:
        mlflow.log_params(
            {
                "version": args.version,
                "features": args.features,
                "threshold_strategy": args.threshold_strategy,
                "split": args.split,
                "deduplicate": not args.keep_duplicates,
                "calibration": args.calibration,
                "cost_fn": args.cost_fn,
                "cost_fp": args.cost_fp,
                "seed": args.seed,
                **{f"xgb_{k}": v for k, v in metrics["xgb_params"].items()},
            }
        )
        for split in ("validation", "test"):
            for key, value in metrics[split].items():
                if isinstance(value, int | float):
                    mlflow.log_metric(f"{split}_{key}", float(value))
        mlflow.log_metric("best_iteration", metrics["best_iteration"])
        for path in (
            output_dir / f"model_{args.version}.json",
            output_dir / f"metadata_{args.version}.json",
            report_path,
        ):
            mlflow.log_artifact(str(path))
        return run.info.run_id


def main() -> None:
    setup_logging("INFO", fmt="text")
    logger = logging.getLogger("train")

    config = Config()
    args = parse_args(config)
    config.ensure_dirs()
    config.model_version = args.version
    config.random_state = args.seed
    random.seed(args.seed)
    np.random.seed(args.seed)

    if not args.data.exists():
        raise SystemExit(f"Dataset not found at {args.data}")

    logger.info("Loading %s ...", args.data)
    df = pd.read_csv(args.data)
    logger.info("Loaded %s rows, %s frauds", f"{len(df):,}", int(df[config.target_column].sum()))

    detector = FraudDetector(config)
    started = time.time()
    metrics = detector.train(
        df,
        feature_names=FEATURE_SETS[args.features],
        scale_pos_weight=args.scale_pos_weight,
        threshold_strategy=args.threshold_strategy,
        cost_fn=args.cost_fn,
        cost_fp=args.cost_fp,
        calibration=args.calibration,
        split=args.split,
        deduplicate=not args.keep_duplicates,
        xgb_params=json.loads(args.params.read_text(encoding="utf-8")) if args.params else None,
    )
    seconds = time.time() - started

    detector.save_model(args.output_dir)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / f"training_report_{args.version}.md"
    report = format_report(args.version, args.data, metrics, seconds)
    report_path.write_text(report, encoding="utf-8")

    print("\n" + report)
    logger.info("Saved model to %s and report to %s", args.output_dir, report_path)
    if args.mlflow:
        run_id = log_to_mlflow(args, metrics, args.output_dir, report_path)
        logger.info("Logged MLflow run %s (experiment %r)", run_id, args.mlflow_experiment)


if __name__ == "__main__":
    main()
