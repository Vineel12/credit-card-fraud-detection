"""SQLite store for scored transactions and analyst feedback.

Every prediction the API makes is stored with its input. Analysts can then
confirm or correct it (fraud / not fraud). Those labels power:
- feedback statistics: how precise the model really is on reviewed cases
- retraining (`python -m src.retrain`): confirmed labels become training data

SQLite needs no server and suits a single API host. Several processes can
read and write the same file (WAL mode); for many hosts, move to Postgres.
"""

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id     TEXT PRIMARY KEY,
    request_id        TEXT,
    created_at        TEXT NOT NULL,
    source            TEXT NOT NULL,          -- single | batch | explain
    model_version     TEXT NOT NULL,
    threshold         REAL NOT NULL,
    fraud_probability REAL NOT NULL,
    is_fraud          INTEGER NOT NULL,       -- the model's decision
    transaction_json  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions (created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_flagged ON predictions (is_fraud, created_at);

CREATE TABLE IF NOT EXISTS feedback (
    prediction_id TEXT PRIMARY KEY REFERENCES predictions (prediction_id),
    is_fraud      INTEGER NOT NULL,           -- the analyst's verdict
    analyst       TEXT,
    note          TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
"""


class PredictionNotFound(KeyError):
    """Feedback was given for a prediction ID the store doesn't know."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class PredictionStore:
    """Thread-safe access to the SQLite database (routes run in a thread pool)."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ writes

    def save_predictions(self, records: Iterable[Dict[str, Any]]) -> int:
        """Store scored transactions. Existing IDs are left unchanged."""
        rows = [
            (
                r["prediction_id"],
                r.get("request_id"),
                r.get("created_at") or _now(),
                r["source"],
                r["model_version"],
                float(r["threshold"]),
                float(r["fraud_probability"]),
                int(bool(r["is_fraud"])),
                json.dumps(r["transaction"]),
            )
            for r in records
        ]
        with self._lock, self._conn:
            cur = self._conn.executemany(
                "INSERT OR IGNORE INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
            )
        return cur.rowcount

    def record_feedback(
        self, prediction_id: str, is_fraud: bool, analyst: str | None = None, note: str | None = None
    ) -> Dict[str, Any]:
        """Store (or replace) the analyst's verdict for one prediction."""
        now = _now()
        with self._lock, self._conn:
            if not self._conn.execute(
                "SELECT 1 FROM predictions WHERE prediction_id = ?", (prediction_id,)
            ).fetchone():
                raise PredictionNotFound(prediction_id)
            self._conn.execute(
                """
                INSERT INTO feedback (prediction_id, is_fraud, analyst, note, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (prediction_id) DO UPDATE SET
                    is_fraud = excluded.is_fraud, analyst = excluded.analyst,
                    note = excluded.note, updated_at = excluded.updated_at
                """,
                (prediction_id, int(is_fraud), analyst, note, now, now),
            )
        result = self.get_prediction(prediction_id)
        if result is None:  # only possible if the row was deleted concurrently
            raise PredictionNotFound(prediction_id)
        return result

    # ------------------------------------------------------------------- reads

    _SELECT = """
        SELECT p.*, f.is_fraud AS label, f.analyst, f.note, f.updated_at AS labelled_at
        FROM predictions p LEFT JOIN feedback f USING (prediction_id)
    """

    @staticmethod
    def _to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "prediction_id": row["prediction_id"],
            "request_id": row["request_id"],
            "created_at": row["created_at"],
            "source": row["source"],
            "model_version": row["model_version"],
            "threshold": row["threshold"],
            "fraud_probability": row["fraud_probability"],
            "is_fraud": bool(row["is_fraud"]),
            "transaction": json.loads(row["transaction_json"]),
            "feedback": None
            if row["label"] is None
            else {
                "is_fraud": bool(row["label"]),
                "analyst": row["analyst"],
                "note": row["note"],
                "labelled_at": row["labelled_at"],
            },
        }

    def get_prediction(self, prediction_id: str) -> Dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(self._SELECT + " WHERE p.prediction_id = ?", (prediction_id,)).fetchone()
        return self._to_dict(row) if row else None

    def list_predictions(
        self,
        limit: int = 50,
        offset: int = 0,
        flagged_only: bool = False,
        unlabelled_only: bool = False,
        min_probability: float | None = None,
    ) -> List[Dict[str, Any]]:
        """Most recent first. Filters build an analyst review queue."""
        conditions, params = [], []
        if flagged_only:
            conditions.append("p.is_fraud = 1")
        if unlabelled_only:
            conditions.append("f.prediction_id IS NULL")
        if min_probability is not None:
            conditions.append("p.fraud_probability >= ?")
            params.append(min_probability)
        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = self._SELECT + where + " ORDER BY p.created_at DESC, p.prediction_id LIMIT ? OFFSET ?"
        with self._lock:
            rows = self._conn.execute(sql, [*params, limit, offset]).fetchall()
        return [self._to_dict(r) for r in rows]

    def feedback_stats(self) -> Dict[str, Any]:
        """How the model's decisions compare with analysts' verdicts, per model version."""
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            rows = self._conn.execute(
                """
                SELECT p.model_version,
                       SUM(p.is_fraud = 1 AND f.is_fraud = 1) AS tp,
                       SUM(p.is_fraud = 1 AND f.is_fraud = 0) AS fp,
                       SUM(p.is_fraud = 0 AND f.is_fraud = 1) AS fn,
                       SUM(p.is_fraud = 0 AND f.is_fraud = 0) AS tn
                FROM predictions p JOIN feedback f USING (prediction_id)
                GROUP BY p.model_version ORDER BY p.model_version
                """
            ).fetchall()

        def summarise(tp: int, fp: int, fn: int, tn: int) -> Dict[str, Any]:
            return {
                "labelled": tp + fp + fn + tn,
                "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
            }

        per_version = {r["model_version"]: summarise(r["tp"], r["fp"], r["fn"], r["tn"]) for r in rows}
        totals = [sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")]
        return {"predictions": total, "overall": summarise(*totals), "by_model_version": per_version}

    def labelled_transactions(self) -> List[Dict[str, Any]]:
        """All transactions with an analyst verdict, for retraining."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.transaction_json, f.is_fraud AS label, p.created_at
                FROM predictions p JOIN feedback f USING (prediction_id)
                ORDER BY p.created_at
                """
            ).fetchall()
        return [
            {
                "transaction": json.loads(r["transaction_json"]),
                "label": int(r["label"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
