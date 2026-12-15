"""Retrain with analyst feedback, and promote the result only if it is better.

    python -m src.retrain                   # train a candidate, promote it if it passes
    python -m src.retrain --dry-run         # compare only; save and promote nothing
    python -m src.retrain --min-labels 50 --min-improvement 0.005

Steps:
1. Rebuild the active model's train / validation / test split of the base data
   (same strategy, seed, sizes and duplicate handling, read from its metadata), so the active model
   has never seen the test rows used for the comparison.
2. Load analyst-labelled transactions from the prediction store. Drop any that
   are identical to a validation or test row: training on them would leak
   the evaluation data. Hold out the most recent share as a "recent feedback"
   check of how each model handles new traffic.
3. Train a candidate on base train + feedback (same settings as `src.train`).
4. Compare candidate and active model on the base test split, plus the recent
   feedback when it has both classes. Promote (registry -> active; running APIs
   hot-reload) only if the candidate is at least `--min-improvement` better on the
   test split and not worse on recent feedback. Otherwise keep it as a rejected
   candidate. Either way, write reports/retrain_<version>.md.
"""

import argparse
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .models.evaluation import evaluate
from .models.features import DEFAULT_FEATURES
from .models.fraud_detector import FraudDetector
from .models.registry import ModelRegistry
from .storage.prediction_store import PredictionStore
from .utils.config import RAW_FEATURE_COLUMNS, Config
from .utils.logging import setup_logging

logger = logging.getLogger("retrain")


def parse_args(config: Config) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=config.data_dir / "raw" / "creditcard.csv")
    parser.add_argument("--store", type=Path, default=config.resolved_prediction_store_path)
    parser.add_argument("--models-dir", type=Path, default=config.models_dir)
    parser.add_argument("--report-dir", type=Path, default=config.base_dir / "reports")
    parser.add_argument("--candidate-version", help="default: next minor version after the active one")
    parser.add_argument(
        "--min-labels", type=int, default=20, help="skip retraining below this many usable labels"
    )
    parser.add_argument(
        "--min-improvement", type=float, default=0.0, help="required test PR-AUC gain over the active model"
    )
    parser.add_argument("--recent-share", type=float, default=0.2, help="share of newest labels held out")
    parser.add_argument("--dry-run", action="store_true", help="compare only; save and promote nothing")
    parser.add_argument("--by", default="retrain", help="name recorded in the registry history")
    return parser.parse_args()


def next_version(active: str, models_dir: Path) -> str:
    """v2.1 -> v2.2 (skipping versions that already exist)."""
    match = re.fullmatch(r"v(\d+)\.(\d+)", active)
    major, minor = (int(match.group(1)), int(match.group(2))) if match else (2, 0)
    registry = ModelRegistry(models_dir)
    while True:
        minor += 1
        candidate = f"v{major}.{minor}"
        if not registry.has_version(candidate):
            return candidate


def feedback_frame(store_path: Path) -> pd.DataFrame:
    """Labelled transactions from the prediction store, oldest first."""
    if not store_path.exists():
        return pd.DataFrame(columns=[*RAW_FEATURE_COLUMNS, "Class", "labelled_from"])
    store = PredictionStore(store_path)
    try:
        rows = store.labelled_transactions()
    finally:
        store.close()
    records = [
        {
            **{c: r["transaction"].get(c) for c in RAW_FEATURE_COLUMNS},
            "Class": r["label"],
            "labelled_from": r["created_at"],
        }
        for r in rows
    ]
    frame = pd.DataFrame(records, columns=[*RAW_FEATURE_COLUMNS, "Class", "labelled_from"])
    return frame.dropna(subset=RAW_FEATURE_COLUMNS)


def drop_evaluation_overlap(feedback: pd.DataFrame, *evaluation: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove labelled rows identical to any validation/test row (by raw feature values)."""
    if feedback.empty:
        return feedback, 0

    def keys(frame: pd.DataFrame) -> pd.Series:
        return pd.util.hash_pandas_object(frame[RAW_FEATURE_COLUMNS].astype(float).round(6), index=False)

    held_out = set(pd.concat([keys(f) for f in evaluation]))
    leaking = keys(feedback).isin(held_out).to_numpy()
    return feedback[~leaking], int(leaking.sum())


def score(detector: FraudDetector, frame: pd.DataFrame) -> Dict[str, Any]:
    probs = np.array(detector.predict(frame)["probabilities"])
    return evaluate(frame["Class"].to_numpy(), probs, detector.threshold)


def decide(
    active: Dict[str, Any], candidate: Dict[str, Any], min_improvement: float
) -> Tuple[bool, List[str]]:
    """Promotion rule. Returns (promote?, reasons)."""
    reasons, promote = [], True
    gain = candidate["test"]["pr_auc"] - active["test"]["pr_auc"]
    if gain >= min_improvement:
        reasons.append(f"test PR-AUC {gain:+.4f} vs. active (required >= {min_improvement:+.4f})")
    else:
        promote = False
        reasons.append(f"test PR-AUC {gain:+.4f} vs. active, below the required {min_improvement:+.4f}")
    if active.get("recent") and candidate.get("recent"):
        recent_gain = candidate["recent"]["pr_auc"] - active["recent"]["pr_auc"]
        if recent_gain < 0:
            promote = False
            reasons.append(f"worse on recent feedback (PR-AUC {recent_gain:+.4f})")
        else:
            reasons.append(f"recent feedback PR-AUC {recent_gain:+.4f}")
    else:
        reasons.append("recent feedback check skipped (needs both classes in the held-out labels)")
    return promote, reasons


def write_report(path: Path, ctx: Dict[str, Any]) -> str:
    def row(name: str, m: Dict[str, Any] | None) -> str:
        if not m:
            return f"| {name} | – | – | – | – | – |"
        cm = m["confusion_matrix"]
        return (
            f"| {name} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{cm['tp']} / {cm['fp']} / {cm['fn']} |"
        )

    a, c = ctx["active_scores"], ctx["candidate_scores"]
    lines = [
        f"# Retraining report - {ctx['candidate']}",
        "",
        f"- Active model: **{ctx['active']}**. Candidate: **{ctx['candidate']}** "
        f"({'dry run, not saved' if ctx['dry_run'] else 'saved'})",
        f"- Base data: `{ctx['data']}`, {ctx['split']} split (seed {ctx['seed']}), the same as the active model, "
        "so neither model trained on the test rows",
        f"- Analyst labels: {ctx['labels_total']} in the store, {ctx['labels_leaking']} dropped because they "
        f"match validation/test rows, {ctx['labels_train']} added to training, {ctx['labels_recent']} newest "
        "held out as recent feedback",
        f"- Training time: {ctx['seconds']:.1f} s",
        "",
        "| Model / data | PR-AUC | ROC-AUC | Precision | Recall | Caught / false alarms / missed |",
        "|---|---|---|---|---|---|",
        row(f"Active {ctx['active']} - test", a["test"]),
        row(f"**Candidate {ctx['candidate']} - test**", c["test"]),
        row(f"Active {ctx['active']} - recent feedback", a.get("recent")),
        row(f"**Candidate {ctx['candidate']} - recent feedback**", c.get("recent")),
        "",
        f"## Decision: **{ctx['decision']}**",
        "",
        *[f"- {r}" for r in ctx["reasons"]],
        "",
    ]
    text = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    setup_logging("INFO", fmt="text")
    config = Config()
    args = parse_args(config)
    registry = ModelRegistry(args.models_dir)

    active_version = registry.active_version() or config.model_version
    active = FraudDetector(
        config.model_copy(update={"model_version": active_version, "models_dir": args.models_dir})
    )
    active.load_model()

    # 1. The active model's split, rebuilt exactly
    split_settings: Dict[str, Any] = {
        k: active.training_config[k]
        for k in ("random_state", "test_size", "val_size")
        if k in active.training_config
    }
    split_config = config.model_copy(update={**split_settings, "models_dir": args.models_dir})
    split_strategy = (active.training_metrics or {}).get("split_strategy") or "random"
    # Models up to v2.1 have no "deduplicated" entry: they kept repeated rows
    deduplicate = bool((active.training_metrics or {}).get("deduplicated", False))
    base = pd.read_csv(args.data)
    train_df, val_df, test_df = FraudDetector(split_config).split_data(base, split_strategy, deduplicate)

    # 2. Analyst labels
    feedback = feedback_frame(args.store)
    labels_total = len(feedback)
    feedback, leaking = drop_evaluation_overlap(feedback, val_df, test_df)
    if len(feedback) < args.min_labels:
        message = f"Only {len(feedback)} usable labels (minimum {args.min_labels}); nothing to retrain."
        logger.info(message)
        if not args.dry_run:
            registry.record_event("retrain_skipped", active_version, by=args.by, usable_labels=len(feedback))
        raise SystemExit(message)

    n_recent = int(len(feedback) * args.recent_share)
    recent = feedback.tail(n_recent) if n_recent else feedback.iloc[0:0]
    if recent["Class"].nunique() < 2:  # PR-AUC needs both classes
        recent = feedback.iloc[0:0]
    train_feedback = feedback.drop(recent.index)

    # 3. Candidate
    candidate_version = args.candidate_version or next_version(active_version, args.models_dir)
    candidate = FraudDetector(split_config.model_copy(update={"model_version": candidate_version}))
    columns = [*RAW_FEATURE_COLUMNS, "Class"]
    started = time.time()
    candidate.train(
        pd.DataFrame(),
        feature_names=active.feature_names or DEFAULT_FEATURES,
        calibration=(active.calibrator or {}).get("method", "platt"),
        split=split_strategy,
        deduplicate=deduplicate,
        splits=(pd.concat([train_df[columns], train_feedback[columns]], ignore_index=True), val_df, test_df),
    )
    seconds = time.time() - started

    # 4. Compare and decide
    active_scores = {"test": score(active, test_df), "recent": score(active, recent) if len(recent) else None}
    candidate_scores = {
        "test": candidate.training_metrics["test"],
        "recent": score(candidate, recent) if len(recent) else None,
    }
    promote, reasons = decide(active_scores, candidate_scores, args.min_improvement)
    decision = (
        ("would promote" if promote else "would reject")
        if args.dry_run
        else ("promoted" if promote else "rejected")
    )

    if not args.dry_run:
        candidate.save_model(args.models_dir)
        if promote:
            registry.set_active(candidate_version, by=args.by, reason="; ".join(reasons))
        else:
            registry.record_event("candidate_rejected", candidate_version, by=args.by, reasons=reasons)

    report = write_report(
        args.report_dir / f"retrain_{candidate_version}.md",
        {
            "active": active_version,
            "candidate": candidate_version,
            "dry_run": args.dry_run,
            "data": args.data.name,
            "split": split_strategy,
            "seed": split_config.random_state,
            "labels_total": labels_total,
            "labels_leaking": leaking,
            "labels_train": len(train_feedback),
            "labels_recent": len(recent),
            "seconds": seconds,
            "active_scores": active_scores,
            "candidate_scores": candidate_scores,
            "decision": decision,
            "reasons": reasons,
        },
    )
    print("\n" + report)


if __name__ == "__main__":
    main()
