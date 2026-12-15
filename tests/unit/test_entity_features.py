"""Velocity features: correct against a naive version, and never from the future."""

import numpy as np
import pandas as pd
import pytest

from scripts import ieee_entity_features as experiment
from src.models.entity_features import DAY, DEFAULT_WINDOWS, entity_key, velocity_features


@pytest.fixture
def transactions() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    return pd.DataFrame(
        {
            "entity": pd.Series(rng.integers(0, 12, n)).astype("Int64").mask(rng.random(n) < 0.1),
            # Coarse steps create many equal timestamps; the order is random.
            "time": rng.integers(0, 600, n) * 1800 + DAY,
            "amount": rng.lognormal(3, 1, n).round(2),
        }
    )


def compute(df: pd.DataFrame) -> pd.DataFrame:
    return velocity_features(df["entity"], df["time"], df["amount"], prefix="e_")


def test_matches_naive_implementation(transactions):
    result = compute(transactions)
    for i, row in transactions.iterrows():
        if pd.isna(row["entity"]):
            assert result.loc[i].isna().all()
            continue
        same = transactions["entity"].eq(row["entity"]).fillna(False).astype(bool)
        past = transactions[same & (transactions["time"] < row["time"])]
        expected = {
            "count_prior": len(past),
            "seconds_since_last": row["time"] - past["time"].max() if len(past) else np.nan,
            "amount_mean_prior": past["amount"].mean(),
            "amount_std_prior": past["amount"].std(ddof=0) if len(past) > 1 else np.nan,
            "amount_to_mean": row["amount"] / past["amount"].mean(),
        }
        for label, seconds in DEFAULT_WINDOWS.items():
            recent = past[past["time"] >= row["time"] - seconds]
            expected[f"count_{label}"] = len(recent)
            expected[f"amount_sum_{label}"] = recent["amount"].sum()
        assert set(result.columns) == {f"e_{name}" for name in expected}
        for name, value in expected.items():
            assert result.loc[i, f"e_{name}"] == pytest.approx(value, rel=1e-3, abs=1e-2, nan_ok=True), name


def test_future_transactions_change_nothing(transactions):
    cutoff = transactions["time"].median()
    past = transactions[transactions["time"] <= cutoff]
    pd.testing.assert_frame_equal(compute(transactions).loc[past.index], compute(past))


def test_all_entities_missing(transactions):
    empty = transactions.assign(entity=pd.array([pd.NA] * len(transactions), dtype="Int64"))
    result = compute(empty)
    assert list(result.columns) and set(result.columns) == set(compute(transactions).columns)
    assert result.isna().all().all()


def test_entity_key_needs_every_part():
    df = pd.DataFrame({"a": [1, 1, 2, 1], "b": [5.0, 5.0, 5.0, np.nan]})
    key = entity_key(df, ["a", "b"])
    assert key[0] == key[1] != key[2]
    assert pd.isna(key[3])


def fake_ieee(tmp_path, n=3000):
    """Same file layout as IEEE-CIS. Fraud = bursts on one card, so history must help."""
    rng = np.random.default_rng(1)
    time = np.sort(rng.integers(DAY, 60 * DAY, n))
    card = rng.integers(1000, 1300, n)
    fraud = np.zeros(n, dtype=int)
    for start in rng.choice(n - 8, 60, replace=False):
        card[start : start + 8] = card[start]
        time[start : start + 8] = time[start] + np.arange(8) * 60
        fraud[start + 2 : start + 8] = 1
    pd.DataFrame(
        {
            "TransactionID": np.arange(n),
            "isFraud": fraud,
            "TransactionDT": time,
            "TransactionAmt": rng.lognormal(3, 1, n),
            "ProductCD": rng.choice(["W", "C"], n),
            "card1": card,
            "addr1": np.where(rng.random(n) < 0.05, np.nan, card % 50),
            "P_emaildomain": rng.choice(["a.com", "b.com", None], n),
            "D1": time // DAY,
        }
    ).to_csv(tmp_path / "train_transaction.csv", index=False)
    pd.DataFrame({"TransactionID": np.arange(0, n, 4), "DeviceType": "mobile"}).to_csv(
        tmp_path / "train_identity.csv", index=False
    )


def test_experiment_end_to_end(tmp_path, capsys):
    fake_ieee(tmp_path)
    df = experiment.load(tmp_path)
    split = experiment.time_split(df)
    assert (sum(m.astype(int) for m in split.values()) == 1).all()
    assert df.loc[split["train"], "TransactionDT"].max() < df.loc[split["val"], "TransactionDT"].min()
    assert df.loc[split["val"], "TransactionDT"].max() < df.loc[split["test"], "TransactionDT"].min()

    report = experiment.run(df, {**experiment.PARAMS, "n_estimators": 60, "n_jobs": 2}, rounds=20)
    scores = [float(line.rsplit(" ", 1)[1]) for line in capsys.readouterr().out.splitlines()]
    assert len(scores) == 5
    assert scores[1] > scores[0] + 0.1
    assert scores[4] > scores[3] + 0.1
    assert "Best on validation" in report


def test_categories_come_from_training_rows_only():
    df = pd.DataFrame({"c": ["x", "y", "new"], "n": [1, 2, 3]})
    encoded = experiment.encode_categories(df, np.array([True, True, False]))
    assert encoded["c"].tolist()[:2] == [0.0, 1.0]
    assert np.isnan(encoded["c"][2])


def test_missing_files_are_explained(tmp_path):
    with pytest.raises(SystemExit, match="kaggle.com"):
        experiment.load(tmp_path)
