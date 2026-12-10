"""Fraud detection dashboard.

    streamlit run dashboard/app.py              # API at http://localhost:8000
    docker compose up dashboard                 # http://localhost:8501

Settings (environment): FRAUD_API_URL, FRAUD_API_KEY (when ENABLE_AUTH=true),
FRAUD_ADMIN_KEY (optional: shows the Models tab).
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard.charts import psi_chart, review_table, sigmoid, waterfall_chart, waterfall_frame  # noqa: E402
from dashboard.client import FEATURES, APIError, FraudAPI  # noqa: E402

EXAMPLES = {
    "Typical purchase": {**{f: 0.0 for f in FEATURES}, "Amount": 25.0},
    "Card-testing pattern": {
        **{f: 0.0 for f in FEATURES},
        "Amount": 1.0,
        "V14": -9.0,
        "V4": 6.0,
        "V10": -6.0,
        "V12": -8.0,
    },
}

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_api(url: str, api_key: str, admin_key: str) -> FraudAPI:
    return FraudAPI(url, api_key, admin_key)


# --- Sidebar: connection --------------------------------------------------------
with st.sidebar:
    st.header("Connection")
    url = st.text_input("API URL", os.environ.get("FRAUD_API_URL", "http://localhost:8000"))
    api_key = st.text_input(
        "API key",
        os.environ.get("FRAUD_API_KEY", ""),
        type="password",
        help="Only needed when the API runs with ENABLE_AUTH=true",
    )
    admin_key = st.text_input(
        "Admin key",
        os.environ.get("FRAUD_ADMIN_KEY", ""),
        type="password",
        help="Optional: shows the Models tab",
    )
    analyst = st.text_input("Your name (for reviews)", os.environ.get("FRAUD_ANALYST", "analyst"))

api = get_api(url, api_key, admin_key)
try:
    status = api.ready()
except Exception as exc:  # connection refused, DNS, ...
    st.error(f"Cannot reach the API at {url}: {exc}")
    st.stop()

with st.sidebar:
    if status.get("ready"):
        st.success(f"Connected - serving model **{status['model_version']}**")
    else:
        st.warning("API is up but no model is loaded")

st.title("🛡️ Fraud detection")
tab_names = ["Score", "Review queue", "Monitoring"] + (["Models"] if api.has_admin else [])
tabs = dict(zip(tab_names, st.tabs(tab_names), strict=True))


def show_error(exc: APIError) -> None:
    st.error(str(exc))


# --- Score ----------------------------------------------------------------------
with tabs["Score"]:
    left, right = st.columns([1, 2])
    with left:
        example = st.selectbox("Start from", [*EXAMPLES, "Custom"])
        default = EXAMPLES.get(example, st.session_state.get("custom_tx", EXAMPLES["Typical purchase"]))
        raw = st.text_area(
            "Transaction (JSON)", json.dumps(default, indent=1), height=300, key=f"tx_{example}"
        )
        if st.button("Score and explain", type="primary"):
            try:
                tx = {k: float(v) for k, v in json.loads(raw).items()}
                st.session_state["custom_tx"] = tx
                st.session_state["scored"] = (tx, api.explain(tx, num_features=10))
            except (ValueError, json.JSONDecodeError) as exc:
                st.error(f"Invalid transaction JSON: {exc}")
            except APIError as exc:
                show_error(exc)

    with right:
        if "scored" in st.session_state:
            tx, result = st.session_state["scored"]
            pred = result["prediction"]
            verdict = f"model {pred['model_version']}, flags at {pred['threshold_used']:.1%} or higher"
            if pred["is_fraud"]:
                st.error(f"🚩 **Flagged as fraud** ({verdict})")
            else:
                st.success(f"✅ **Passed** ({verdict})")
            c1, c2 = st.columns(2)
            c1.metric("Fraud probability", f"{pred['fraud_probability']:.1%}")
            c2.metric("Threshold", f"{pred['threshold_used']:.1%}")
            frame = waterfall_frame(result["explanation"], tx)
            st.altair_chart(waterfall_chart(frame), use_container_width=True)
            raw_score = sigmoid(float(frame["end"].iloc[-1]))
            st.caption(
                "Why: each bar is one feature's SHAP contribution, in log-odds of the model's raw score "
                f"(raw score {raw_score:.4f}). The API then calibrates that score into the probability above. "
                "V1-V28 are anonymised PCA components of the original card data."
            )
            st.write("Was this right? Your verdict is saved for retraining.")
            b1, b2, _ = st.columns([1, 1, 3])
            for button, verdict, label in ((b1, True, "It was fraud"), (b2, False, "It was legitimate")):
                if button.button(label, key=f"score_fb_{verdict}"):
                    try:
                        api.feedback(result["prediction_id"], verdict, analyst)
                        st.success("Feedback saved")
                    except APIError as exc:
                        show_error(exc)
        else:
            st.info("Pick an example or paste a transaction, then press **Score and explain**.")

    with st.expander("Score a CSV file (up to 1000 rows)"):
        upload = st.file_uploader("CSV with columns Time, V1..V28, Amount", type="csv")
        if upload is not None:
            df = pd.read_csv(upload)
            missing = [c for c in FEATURES if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            elif st.button("Score file"):
                rows = df[FEATURES].head(1000)
                try:
                    batch = api.predict_batch(rows.to_dict("records"))
                    out = rows.assign(
                        fraud_probability=[p["fraud_probability"] for p in batch["predictions"]],
                        flagged=[p["is_fraud"] for p in batch["predictions"]],
                    )
                    if "Class" in df.columns:
                        out["actual"] = df["Class"].head(1000).to_numpy()
                    st.write(
                        f"{batch['fraud_count']} of {batch['total_transactions']} flagged "
                        f"in {batch['processing_time_ms']:.0f} ms"
                    )
                    st.dataframe(
                        out.sort_values("fraud_probability", ascending=False), use_container_width=True
                    )
                    st.download_button("Download results", out.to_csv(index=False), "scored.csv", "text/csv")
                except APIError as exc:
                    show_error(exc)

# --- Review queue -----------------------------------------------------------------
with tabs["Review queue"]:
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    c1, c2, c3 = st.columns(3)
    flagged_only = c1.checkbox("Flagged only", value=True)
    unlabelled_only = c2.checkbox("Not reviewed yet", value=True)
    limit = c3.slider("Show", 10, 200, 50, step=10)
    try:
        queue = api.review_queue(limit, flagged_only, unlabelled_only)
    except APIError as exc:
        show_error(exc)
        queue = []
    if not queue:
        st.info("Nothing to review. Scored transactions appear here (the prediction store must be enabled).")
    else:
        st.dataframe(review_table(queue), use_container_width=True, hide_index=True)
        by_id = {p["prediction_id"]: p for p in queue}
        choice = st.selectbox(
            "Review a transaction",
            list(by_id),
            format_func=lambda pid: (
                f"{by_id[pid]['fraud_probability']:.1%} · amount {by_id[pid]['transaction'].get('Amount')} · {pid[:8]}"
            ),
        )
        item = by_id[choice]
        st.json(item["transaction"], expanded=False)
        note = st.text_input("Note (optional)", key=f"note_{choice}")
        b1, b2, _ = st.columns([2, 2, 3])
        for button, verdict, label in ((b1, True, "Confirm fraud"), (b2, False, "Not fraud")):
            if button.button(label, key=f"review_{verdict}", use_container_width=True):
                try:
                    api.feedback(choice, verdict, analyst, note)
                    # shown after the rerun, which refreshes the queue
                    st.session_state["flash"] = (
                        f"Saved: {choice[:8]} marked as {'fraud' if verdict else 'not fraud'}"
                    )
                    st.rerun()
                except APIError as exc:
                    show_error(exc)

# --- Monitoring -----------------------------------------------------------------
with tabs["Monitoring"]:
    try:
        health = api.health_metrics()
    except APIError as exc:
        show_error(exc)
        health = None
    if health:
        m = health["model"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model", m["model_version"] or "none", help=f"threshold {m['threshold']:.3f}")
        c2.metric(
            "Scored",
            f"{int(health['api']['total_predictions']):,}",
            help="transactions scored since this API process started",
        )
        c3.metric("Flag rate", f"{health['api']['fraud_rate']:.2%}", help="training data: 0.17%")
        c4.metric("Avg scoring time", f"{health['api']['avg_request_scoring_time_seconds'] * 1000:.1f} ms")

        st.subheader("Data drift")
        drift = health.get("drift", {})
        if not drift.get("enabled"):
            st.info("Drift monitoring is off for this model.")
        elif not drift.get("reported"):
            st.info(
                f"Collecting traffic: {drift['window_samples']} requests so far; PSI is reported once there are enough."
            )
        else:
            st.metric(
                "Score PSI", f"{drift['score_psi']:.3f}", help="< 0.1 stable · 0.1-0.2 watch · > 0.2 drift"
            )
            st.altair_chart(psi_chart(drift["top_feature_psi"]), use_container_width=True)

        test = (health.get("training") or {}).get("test")
        if test:
            st.subheader("At training time (held-out test split)")
            c1, c2, c3 = st.columns(3)
            c1.metric("PR-AUC", f"{test['pr_auc']:.3f}")
            c2.metric("Precision", f"{test['precision']:.1%}")
            c3.metric("Recall", f"{test['recall']:.1%}")

    st.subheader("Model vs. analysts")
    try:
        stats = api.feedback_stats()
        overall = stats["overall"]
        if not overall["labelled"]:
            st.info("No reviewed transactions yet.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Reviewed", overall["labelled"], help=f"of {stats['predictions']:,} stored predictions")
            c2.metric(
                "Precision (reviewed)", "–" if overall["precision"] is None else f"{overall['precision']:.1%}"
            )
            c3.metric("Recall (reviewed)", "–" if overall["recall"] is None else f"{overall['recall']:.1%}")
            st.caption(
                "Analysts mostly review flagged transactions, so precision here is reliable and recall is not."
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "model": v,
                            **s["confusion_matrix"],
                            "precision": s["precision"],
                            "recall": s["recall"],
                        }
                        for v, s in stats["by_model_version"].items()
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
    except APIError as exc:
        show_error(exc)

# --- Models (admin) ---------------------------------------------------------------
if "Models" in tabs:
    with tabs["Models"]:
        try:
            models = api.models()
        except APIError as exc:
            show_error(exc)
            models = None
        if models:
            st.write(
                f"Serving **{models['serving']}** · registry active: **{models['registry_active'] or '—'}** · "
                f"APIs re-check every {models['reload_interval_seconds']} s"
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "version": v["version"],
                            **(v["test_metrics"] or {}),
                            "threshold": v["threshold"],
                            "calibration": v["calibration"],
                            "modified": v["modified"][:19],
                        }
                        for v in models["versions"]
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
            with st.form("activate"):
                version = st.selectbox("Activate version", [v["version"] for v in models["versions"]])
                reason = st.text_input("Reason (kept in the history)")
                if st.form_submit_button("Activate", type="primary"):
                    try:
                        api.activate(version, reason, by=analyst)
                        st.success(f"{version} is now active")
                        st.rerun()
                    except APIError as exc:
                        show_error(exc)
            if models["events"]:
                st.subheader("History")
                st.dataframe(pd.DataFrame(models["events"][::-1]), hide_index=True, use_container_width=True)
