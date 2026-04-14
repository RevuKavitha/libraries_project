from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURE_DROP_COLUMNS = ["customer_id", "snapshot_date", "churn", "revenue_next_3m"]


@dataclass
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: deduplicate and type cast where needed."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(subset=["customer_id"], keep="last")
    cleaned["is_premium"] = cleaned["is_premium"].astype(int)
    return cleaned


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Create extra behavior and monetization features."""
    engineered = df.copy()

    engineered["spend_per_product"] = engineered["monthly_spend"] / engineered["num_products"].clip(lower=1)
    engineered["ticket_intensity"] = engineered["support_tickets"] / engineered["tenure_months"].clip(lower=1)
    engineered["engagement_to_login_ratio"] = engineered["engagement_score"] / (
        engineered["days_since_last_login"] + 1
    )
    engineered["payment_risk_score"] = engineered["late_payments"] * (1 + engineered["discount_ratio"])

    return engineered


def split_features_targets(df: pd.DataFrame):
    X = df.drop(columns=FEATURE_DROP_COLUMNS)
    y_churn = df["churn"]
    y_revenue = df["revenue_next_3m"]
    return X, y_churn, y_revenue


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42, stratify=False) -> DataSplit:
    stratify_col = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )
    return DataSplit(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
