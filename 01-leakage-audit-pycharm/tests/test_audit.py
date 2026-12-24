import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from leakage_audit.audit import (BASE_FEATURES, POST_OUTCOME, add_customer_rate, customer_split, load,
                                 time_split)

df = load(ROOT / "data" / "loan_applications.csv")


def test_final_features_exclude_post_outcome_columns():
    assert not set(POST_OUTCOME) & set(BASE_FEATURES)


def test_customer_split_has_no_shared_customers():
    train = customer_split(df)
    assert not set(df.loc[train, "customer_id"]) & set(df.loc[~train, "customer_id"])


def test_time_split_trains_only_on_the_past():
    train = time_split(df)
    assert df.loc[train, "application_date"].max() < df.loc[~train, "application_date"].min()


def test_customer_rate_ignores_test_labels():
    train = time_split(df)
    flipped = df.copy()
    flipped.loc[~train, "defaulted"] = 1 - flipped.loc[~train, "defaulted"]
    a = add_customer_rate(df, fit_rows=train)["customer_default_rate"]
    b = add_customer_rate(flipped, fit_rows=train)["customer_default_rate"]
    pd.testing.assert_series_equal(a, b)
