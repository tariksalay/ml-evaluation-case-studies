"""Generate a synthetic loan application dataset (fully artificial, no real people)."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(2024)
n_customers = 2000
cust = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(n_customers)],
    "risk": rng.normal(0, 1, n_customers),           # hidden customer risk
    "income": rng.lognormal(10.6, 0.45, n_customers).round(-2),
    "credit_age_years": rng.gamma(4, 2.5, n_customers).round(1),
})
apps_per_customer = rng.integers(1, 6, n_customers)
rows = cust.loc[cust.index.repeat(apps_per_customer)].reset_index(drop=True)
n = len(rows)
start = np.datetime64("2023-01-01")
rows["application_date"] = start + rng.integers(0, 3 * 365, n).astype("timedelta64[D]")
rows["loan_amount"] = (rows["income"] * rng.uniform(0.1, 0.6, n)).round(-2)
rows["debt_to_income"] = np.clip(rng.normal(0.32 + 0.06 * rows["risk"], 0.1), 0.02, 0.95).round(3)
rows["open_accounts"] = rng.poisson(4 + rows["risk"].clip(-2, 2)).clip(0, 15)
rows["recent_inquiries"] = rng.poisson(1.2 + 0.5 * rows["risk"].clip(0, 3))
# risk drifts upward in 2025 (a tougher economy), so time matters
year = rows["application_date"].astype("datetime64[ns]").dt.year
logit = (-1.6 + 1.0 * rows["risk"] + 3.0 * (rows["debt_to_income"] - 0.32)
         + 0.25 * rows["recent_inquiries"] - 0.04 * rows["credit_age_years"]
         + 0.3 * (year == 2025) + rng.normal(0, 0.6, n))
rows["defaulted"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
# columns that are only known AFTER the outcome (leakage)
rows["days_past_due"] = np.where(rows["defaulted"] == 1, rng.integers(60, 200, n), rng.integers(0, 25, n))
rows["collections_flag"] = ((rows["defaulted"] == 1) & (rng.random(n) < 0.8)).astype(int)
rows["application_id"] = [f"A{i:06d}" for i in range(n)]
cols = ["application_id", "customer_id", "application_date", "income", "credit_age_years", "loan_amount",
        "debt_to_income", "open_accounts", "recent_inquiries", "days_past_due", "collections_flag", "defaulted"]
out = Path(__file__).resolve().parents[1] / "data" / "loan_applications.csv"
rows[cols].sort_values("application_date").to_csv(out, index=False)
print(f"wrote {len(rows)} rows to {out}")
