"""Data shaping and charts for the dashboard (kept free of Streamlit calls, so testable)."""

import math
from typing import Any, Dict, List

import altair as alt
import pandas as pd

FRAUD_COLOR, LEGIT_COLOR, TOTAL_COLOR = "#d62728", "#3b7dbf", "#6b6b6b"
TOWARDS_FRAUD, TOWARDS_LEGIT, TOTAL = "towards fraud", "towards legitimate", "total"


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def waterfall_frame(explanation: Dict[str, Any], values: Dict[str, float], top_n: int = 8) -> pd.DataFrame:
    """Steps of a SHAP waterfall: baseline -> top features -> other features -> model score.

    All in log-odds of the raw (uncalibrated) model score; the last bar is
    the score the API then calibrates into `fraud_probability`.
    """
    names: List[str] = explanation["feature_names"]
    shap: List[float] = explanation["shap_values"]
    order = sorted(range(len(names)), key=lambda i: abs(shap[i]), reverse=True)
    top, rest = order[:top_n], order[top_n:]

    steps = [{"label": "baseline", "delta": explanation["expected_value"], "kind": TOTAL}]
    for i in top:
        label = f"{names[i]} = {values.get(names[i], float('nan')):.2f}"
        steps.append(
            {"label": label, "delta": shap[i], "kind": TOWARDS_FRAUD if shap[i] > 0 else TOWARDS_LEGIT}
        )
    if rest:
        other = sum(shap[i] for i in rest)
        steps.append(
            {
                "label": f"{len(rest)} other features",
                "delta": other,
                "kind": TOWARDS_FRAUD if other > 0 else TOWARDS_LEGIT,
            }
        )

    rows, running = [], 0.0
    for order_index, step in enumerate(steps):
        start = 0.0 if step["kind"] == TOTAL else running
        end = step["delta"] if step["kind"] == TOTAL else running + step["delta"]
        rows.append({**step, "start": start, "end": end, "order": order_index})
        running = end
    rows.append(
        {
            "label": "model score",
            "delta": running,
            "kind": TOTAL,
            "start": 0.0,
            "end": running,
            "order": len(steps),
        }
    )
    return pd.DataFrame(rows)


def waterfall_chart(frame: pd.DataFrame) -> alt.Chart:
    color = alt.Color(
        "kind:N",
        scale=alt.Scale(
            domain=[TOWARDS_FRAUD, TOWARDS_LEGIT, TOTAL], range=[FRAUD_COLOR, LEGIT_COLOR, TOTAL_COLOR]
        ),
        legend=alt.Legend(
            title=None, orient="top", direction="horizontal", values=[TOWARDS_FRAUD, TOWARDS_LEGIT]
        ),
    )
    return (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            # labelOverlap=False: show every feature name (Vega hides "overlapping" labels by default)
            y=alt.Y(
                "label:N",
                sort=alt.SortField("order"),
                title=None,
                axis=alt.Axis(labelOverlap=False, labelLimit=180),
            ),
            x=alt.X("start:Q", title="log-odds of fraud (raw model score)"),
            x2="end:Q",
            color=color,
            tooltip=[
                alt.Tooltip("label:N", title="step"),
                alt.Tooltip("delta:Q", format="+.3f", title="contribution"),
            ],
        )
        .properties(height=30 * len(frame))
    )


def psi_chart(top_feature_psi: Dict[str, float], threshold: float = 0.2) -> alt.LayerChart:
    frame = pd.DataFrame({"feature": list(top_feature_psi), "psi": list(top_feature_psi.values())})
    frame["status"] = frame["psi"].map(
        lambda v: "drift" if v > threshold else ("watch" if v > 0.1 else "stable")
    )
    bars = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            y=alt.Y("feature:N", sort="-x", title=None),
            x=alt.X("psi:Q", title="PSI vs. training data"),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(
                    domain=["stable", "watch", "drift"], range=["#2ca02c", "#ff9f0e", FRAUD_COLOR]
                ),
                legend=alt.Legend(title=None),
            ),
            tooltip=["feature", alt.Tooltip("psi:Q", format=".3f")],
        )
    )
    rule = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
    return bars + rule


def review_table(predictions: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "time (UTC)": p["created_at"][:19].replace("T", " "),
                "probability": round(p["fraud_probability"], 4),
                "amount": p["transaction"].get("Amount"),
                "model": p["model_version"],
                "source": p["source"],
                "prediction_id": p["prediction_id"],
            }
            for p in predictions
        ]
    )
