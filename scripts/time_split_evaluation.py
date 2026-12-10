"""Random split vs. time-based split, with identical training settings.

Usage:  python scripts/time_split_evaluation.py
Output: reports/time_split_evaluation.md

The random split mixes transactions from all 48 hours into every split, so the
model is tested on the same period it learned from. The time split trains on
the earliest 60%, validates on the next 20% and tests on the latest 20%, like
production, where the model only ever scores transactions after training.
"""

import logging
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.fraud_detector import FraudDetector  # noqa: E402
from src.utils.config import Config  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def describe_split(name: str, part: pd.DataFrame) -> str:
    hours = part["Time"] / 3600
    return (
        f"| {name} | {hours.min():.1f}–{hours.max():.1f} h | {len(part):,} | {int(part.Class.sum())} "
        f"| {part.Class.mean():.3%} |"
    )


def main() -> None:
    logging.disable(logging.INFO)
    df = pd.read_csv(ROOT / "data" / "raw" / "creditcard.csv")
    results, split_tables = {}, {}
    for strategy in ("random", "time"):
        detector = FraudDetector(Config(model_version=f"split-{strategy}"))
        train_df, val_df, test_df = detector.split_data(df, strategy)
        split_tables[strategy] = [
            describe_split("Train", train_df),
            describe_split("Validation", val_df),
            describe_split("Test", test_df),
        ]
        results[strategy] = detector.train(df, calibration="platt", split=strategy)
        t = results[strategy]["test"]
        print(
            f"{strategy:>6}: test PR-AUC {t['pr_auc']:.4f}, ROC-AUC {t['roc_auc']:.4f}, "
            f"precision {t['precision']:.4f}, recall {t['recall']:.4f}",
            flush=True,
        )

    lines = [
        "# Random split vs. time-based split",
        "",
        "`scripts/time_split_evaluation.py`. Both runs use the v2.1 setup: tuned XGBoost settings, Platt "
        "calibration and the F1 threshold, all fitted on validation. Only the split differs. "
        "Each test split was evaluated once.",
        "",
    ]
    for strategy, title in (
        ("random", "Random (stratified) split"),
        ("time", "Time split: earliest 60% / next 20% / latest 20%"),
    ):
        lines += [
            f"**{title}**",
            "",
            "| Split | Hours covered | Transactions | Frauds | Fraud rate |",
            "|---|---|---|---|---|",
            *split_tables[strategy],
            "",
        ]

    lines += [
        "## Test results",
        "",
        "| Metric | Random split | **Time split** |",
        "|---|---|---|",
    ]
    r, t = results["random"]["test"], results["time"]["test"]
    for key, label in (
        ("pr_auc", "PR-AUC"),
        ("roc_auc", "ROC-AUC"),
        ("recall_at_precision_90", "Recall @ precision >= 0.9"),
    ):
        lines.append(f"| {label} | {r[key]:.4f} | **{t[key]:.4f}** |")
    rc, tc = r["confusion_matrix"], t["confusion_matrix"]
    r_p, t_p = wilson(rc["tp"], rc["tp"] + rc["fp"]), wilson(tc["tp"], tc["tp"] + tc["fp"])
    r_r, t_r = wilson(rc["tp"], rc["tp"] + rc["fn"]), wilson(tc["tp"], tc["tp"] + tc["fn"])
    lines += [
        f"| Precision (95% CI) | {r['precision']:.3f} ({r_p[0]:.2f}–{r_p[1]:.2f}) | "
        f"**{t['precision']:.3f}** ({t_p[0]:.2f}–{t_p[1]:.2f}) |",
        f"| Recall (95% CI) | {r['recall']:.3f} ({r_r[0]:.2f}–{r_r[1]:.2f}) | "
        f"**{t['recall']:.3f}** ({t_r[0]:.2f}–{t_r[1]:.2f}) |",
        f"| F1 | {r['f1_score']:.4f} | **{t['f1_score']:.4f}** |",
        f"| Caught / false alarms / missed | {rc['tp']} / {rc['fp']} / {rc['fn']} | "
        f"**{tc['tp']} / {tc['fp']} / {tc['fn']}** |",
        f"| Threshold (chosen on validation) | {r['threshold']:.4f} | {t['threshold']:.4f} |",
        "",
    ]
    out = ROOT / "reports" / "time_split_evaluation.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
