from __future__ import annotations

import pandas as pd


def generate_business_insights(
    df: pd.DataFrame,
    churn_probabilities,
    revenue_predictions,
    feature_importance_df: pd.DataFrame,
) -> dict:
    enriched = df.copy()
    enriched["predicted_churn_probability"] = churn_probabilities
    enriched["predicted_revenue_next_3m"] = revenue_predictions

    high_risk_customers = enriched.sort_values("predicted_churn_probability", ascending=False).head(15)

    monthly_revenue = (
        enriched.assign(month=enriched["snapshot_date"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)["monthly_spend"]
        .sum()
        .sort_values("month")
    )

    churn_rate = enriched["churn"].mean()
    avg_revenue = enriched["revenue_next_3m"].mean()

    top_features = feature_importance_df.head(5)["feature"].tolist()

    insight_lines = [
        f"High-risk segment: {len(high_risk_customers)} customers with churn probability above {high_risk_customers['predicted_churn_probability'].min():.2f} in top risk bucket.",
        f"Current churn baseline is {churn_rate:.1%}; focus retention campaigns on monthly-contract users with high support activity.",
        f"Average expected 3-month revenue per customer is {avg_revenue:,.2f}.",
        f"Top churn drivers from model: {', '.join(top_features)}.",
    ]

    return {
        "enriched_df": enriched,
        "high_risk_customers": high_risk_customers,
        "monthly_revenue": monthly_revenue,
        "insight_lines": insight_lines,
    }
