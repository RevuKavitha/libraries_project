from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_customer_data(n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic customer data for churn and revenue intelligence tasks."""
    rng = np.random.default_rng(seed)

    customer_ids = np.arange(100000, 100000 + n_samples)
    age = rng.integers(18, 75, n_samples)
    gender = rng.choice(["Male", "Female", "Other"], n_samples, p=[0.48, 0.49, 0.03])
    region = rng.choice(["North", "South", "East", "West", "Central"], n_samples)
    contract_type = rng.choice(["Monthly", "Quarterly", "Annual"], n_samples, p=[0.55, 0.2, 0.25])
    payment_method = rng.choice(["Credit Card", "UPI", "Bank Transfer", "Wallet"], n_samples)

    tenure_months = rng.integers(1, 72, n_samples)
    num_products = rng.integers(1, 8, n_samples)
    support_tickets = rng.poisson(lam=2.2, size=n_samples)
    late_payments = rng.poisson(lam=1.4, size=n_samples)
    referral_count = rng.poisson(lam=1.0, size=n_samples)
    engagement_score = np.clip(rng.normal(62, 18, n_samples), 5, 100)
    avg_session_minutes = np.clip(rng.normal(26, 9, n_samples), 2, 90)
    discount_ratio = np.clip(rng.normal(0.12, 0.08, n_samples), 0.0, 0.45)

    premium_flag = rng.choice([0, 1], n_samples, p=[0.73, 0.27])
    monthly_spend = np.clip(
        rng.normal(120, 35, n_samples)
        + premium_flag * 65
        + (contract_type == "Annual") * 22
        + num_products * 7,
        25,
        None,
    )

    days_since_last_login = np.clip(
        rng.normal(9, 7, n_samples) + support_tickets * 1.4 + late_payments * 2.1,
        0,
        90,
    )

    snapshot_date = pd.Timestamp("today").normalize() - pd.to_timedelta(
        rng.integers(0, 360, n_samples), unit="D"
    )

    # Churn probability crafted from behavioral and billing signals.
    churn_logit = (
        -2.1
        + 0.035 * days_since_last_login
        + 0.16 * support_tickets
        + 0.22 * late_payments
        - 0.018 * tenure_months
        - 0.012 * engagement_score
        - 0.25 * premium_flag
        + 0.4 * (contract_type == "Monthly")
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn_label = (rng.random(n_samples) < churn_prob).astype(int)

    # Future 3-month revenue target.
    revenue_next_3m = (
        monthly_spend * (2.4 + 0.04 * num_products + 0.01 * engagement_score)
        + (contract_type == "Annual") * 180
        + premium_flag * 220
        - churn_label * monthly_spend * 1.8
        - discount_ratio * 300
        + rng.normal(0, 85, n_samples)
    )
    revenue_next_3m = np.clip(revenue_next_3m, 60, None)

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age": age,
            "gender": gender,
            "region": region,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "tenure_months": tenure_months,
            "num_products": num_products,
            "support_tickets": support_tickets,
            "late_payments": late_payments,
            "referral_count": referral_count,
            "engagement_score": engagement_score.round(2),
            "avg_session_minutes": avg_session_minutes.round(2),
            "discount_ratio": discount_ratio.round(3),
            "is_premium": premium_flag,
            "monthly_spend": monthly_spend.round(2),
            "days_since_last_login": days_since_last_login.round(1),
            "snapshot_date": pd.to_datetime(snapshot_date),
            "churn": churn_label,
            "revenue_next_3m": revenue_next_3m.round(2),
        }
    )

    # Inject small missingness for cleaning stage realism.
    for col in ["engagement_score", "avg_session_minutes", "monthly_spend", "payment_method"]:
        missing_idx = rng.choice(df.index, size=max(1, int(0.03 * n_samples)), replace=False)
        df.loc[missing_idx, col] = np.nan

    return df


def load_or_generate_data(data_path: str | Path, n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Load CSV if present, otherwise generate and persist synthetic data."""
    data_path = Path(data_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)

    if data_path.exists():
        df = pd.read_csv(data_path, parse_dates=["snapshot_date"])
    else:
        df = generate_synthetic_customer_data(n_samples=n_samples, seed=seed)
        df.to_csv(data_path, index=False)

    return df
