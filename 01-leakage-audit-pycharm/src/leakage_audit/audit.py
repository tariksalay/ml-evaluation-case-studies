"""Step by step audit: each step removes one source of leakage and re-measures the model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

TARGET = "defaulted"
BASE_FEATURES = ["income", "credit_age_years", "loan_amount", "debt_to_income", "open_accounts", "recent_inquiries"]
# known only after the loan outcome: they cannot exist at application time
POST_OUTCOME = ["days_past_due", "collections_flag"]


def load(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["application_date"])


def add_customer_rate(df: pd.DataFrame, fit_rows: pd.Series | None = None) -> pd.DataFrame:
    """Customer level default rate. With fit_rows it is computed on training rows only."""
    source = df if fit_rows is None else df[fit_rows]
    rate = source.groupby("customer_id")[TARGET].mean()
    out = df.copy()
    out["customer_default_rate"] = out["customer_id"].map(rate).fillna(source[TARGET].mean())
    return out


def evaluate(df: pd.DataFrame, features: list[str], train: pd.Series, seed: int = 0) -> dict:
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
    model.fit(df.loc[train, features], df.loc[train, TARGET])
    test = ~train
    scores = model.predict_proba(df.loc[test, features])[:, 1]
    y = df.loc[test, TARGET]
    top = scores >= np.quantile(scores, 0.9)  # the 10% the team can review by hand
    return {
        "test_rows": int(test.sum()),
        "auc": round(roc_auc_score(y, scores), 3),
        "precision_top10": round(float(y[top].mean()), 3),
        "base_rate": round(float(y.mean()), 3),
    }


def random_split(df: pd.DataFrame, seed: int = 0) -> pd.Series:
    _, test_idx = train_test_split(df.index, test_size=0.25, random_state=seed)
    return ~df.index.isin(test_idx)


def customer_split(df: pd.DataFrame, seed: int = 0) -> pd.Series:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_idx, _ = next(gss.split(df, groups=df["customer_id"]))
    return pd.Series(df.index.isin(train_idx), index=df.index)


def time_split(df: pd.DataFrame, cutoff: str = "2025-01-01") -> pd.Series:
    return df["application_date"] < pd.Timestamp(cutoff)


def run_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Remove one leak per step and re-measure on data the model has not seen."""
    leaky = add_customer_rate(df)  # computed on ALL rows, test rows included
    rnd = random_split(df)
    grp = customer_split(df)
    tim = time_split(df)
    steps = [
        ("1 inherited pipeline", leaky, BASE_FEATURES + POST_OUTCOME + ["customer_default_rate"], rnd),
        ("2 drop post outcome columns", leaky, BASE_FEATURES + ["customer_default_rate"], rnd),
        ("3 drop customer default rate", df, BASE_FEATURES, rnd),
        ("4 split by customer", df, BASE_FEATURES, grp),
        ("5 train 2023-24, test 2025", df, BASE_FEATURES, tim),
    ]
    return pd.DataFrame([{"step": name, **evaluate(data, feats, train)} for name, data, feats, train in steps])
