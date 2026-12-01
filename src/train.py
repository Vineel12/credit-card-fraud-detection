"""Train, evaluate and save a fraud detection model.

Examples:
    python -m src.train
    python -m src.train --version v2.1 --threshold-strategy cost --cost-fn 200 --cost-fp 5

Writes models/model_<version>.json + models/metadata_<version>.json and a
human-readable report to reports/training_report_<version>.md.
"""

import argparse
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
    parser.add_argument("--scale-pos-weight", choices=["none", "sqrt", "balanced"], default="sqrt")
    parser.add_argument("--threshold-strategy", choices=["f1", "cost"], default="f1")
    parser.add_argument("--cost-fn", type=float, default=100.0, help="cost of one missed fraud")
    parser.add_argument("--cost-fp", type=float, default=5.0, help="cost of one false alarm")
    parser.add_argument("--seed", type=int, default=config.random_state)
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
            f"- Data: `{data_path.name}`. Split: train {sizes['train']:,} / validation {sizes['validation']:,} / test {sizes['test']:,} (stratified)",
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
        ]
    )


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
    )
    seconds = time.time() - started

    detector.save_model(args.output_dir)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / f"training_report_{args.version}.md"
    report = format_report(args.version, args.data, metrics, seconds)
    report_path.write_text(report, encoding="utf-8")

    print("\n" + report)
    logger.info("Saved model to %s and report to %s", args.output_dir, report_path)


if __name__ == "__main__":
    main()
