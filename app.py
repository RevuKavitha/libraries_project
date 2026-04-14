from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_generator import load_or_generate_data
from src.insights import generate_business_insights
from src.models import (
    compute_feature_importance,
    evaluate_classification_models,
    evaluate_regression_models,
    pick_best_models,
    train_classification_models,
    train_regression_models,
)
from src.preprocessing import build_preprocessor, clean_data, feature_engineering, split_data, split_features_targets
from src.visualizations import (
    plot_churn_distribution,
    plot_correlation_heatmap,
    plot_customer_segmentation,
    plot_distribution,
    plot_feature_importance,
    plot_model_comparison,
    plot_revenue_trend_interactive,
)

DATA_PATH = Path("data/customer_revenue_data.csv")


st.set_page_config(page_title="AI Revenue Intelligence", page_icon="📈", layout="wide")

st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(180deg, #f8fbff 0%, #f1f5f9 100%);
    }
    .card {
        border-radius: 18px;
        padding: 16px;
        background: #ffffff;
        box-shadow: 0 10px 20px rgba(15, 23, 42, 0.07);
        border: 1px solid rgba(2, 132, 199, 0.15);
    }
    .hero {
        padding: 14px 0 6px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_data(n_samples: int = 3000):
    df = load_or_generate_data(DATA_PATH, n_samples=n_samples)
    df = clean_data(df)
    df = feature_engineering(df)
    return df


@st.cache_resource
def train_pipeline(df: pd.DataFrame):
    X, y_churn, y_revenue = split_features_targets(df)

    churn_split = split_data(X, y_churn, stratify=True)
    revenue_split = split_data(X, y_revenue, stratify=False)

    preprocessor_churn = build_preprocessor(churn_split.X_train)
    preprocessor_revenue = build_preprocessor(revenue_split.X_train)

    clf_models = train_classification_models(preprocessor_churn, churn_split.X_train, churn_split.y_train)
    reg_models = train_regression_models(preprocessor_revenue, revenue_split.X_train, revenue_split.y_train)

    clf_scores = evaluate_classification_models(clf_models, churn_split.X_test, churn_split.y_test)
    reg_scores = evaluate_regression_models(reg_models, revenue_split.X_test, revenue_split.y_test)

    best_clf, best_reg, best_clf_name, best_reg_name = pick_best_models(
        clf_scores,
        reg_scores,
        clf_models,
        reg_models,
    )

    churn_probs = best_clf.predict_proba(X)[:, 1]
    revenue_preds = best_reg.predict(X)
    feat_imp = compute_feature_importance(best_clf, X)

    artifacts = {
        "X": X,
        "clf_scores": clf_scores,
        "reg_scores": reg_scores,
        "best_clf": best_clf,
        "best_reg": best_reg,
        "best_clf_name": best_clf_name,
        "best_reg_name": best_reg_name,
        "churn_probs": churn_probs,
        "revenue_preds": revenue_preds,
        "feature_importance": feat_imp,
    }
    return artifacts


def apply_filters(df: pd.DataFrame):
    st.sidebar.header("Filters")
    regions = st.sidebar.multiselect("Region", sorted(df["region"].dropna().unique()), default=list(sorted(df["region"].dropna().unique())))
    contracts = st.sidebar.multiselect(
        "Contract Type",
        sorted(df["contract_type"].dropna().unique()),
        default=list(sorted(df["contract_type"].dropna().unique())),
    )
    tenure = st.sidebar.slider(
        "Tenure (months)",
        int(df["tenure_months"].min()),
        int(df["tenure_months"].max()),
        (int(df["tenure_months"].min()), int(df["tenure_months"].max())),
    )

    filtered = df[
        (df["region"].isin(regions))
        & (df["contract_type"].isin(contracts))
        & (df["tenure_months"].between(tenure[0], tenure[1]))
    ].copy()
    return filtered


def overview_page(df: pd.DataFrame, artifacts: dict):
    st.markdown("<div class='hero'><h1>AI Revenue Intelligence System</h1><p>Enterprise analytics dashboard for churn and revenue intelligence.</p></div>", unsafe_allow_html=True)

    churn_rate = df["churn"].mean()
    total_revenue = df["monthly_spend"].sum()
    best_accuracy = artifacts["clf_scores"]["Accuracy"].max()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Revenue (Monthly Spend)", f"{total_revenue:,.0f}")
    c2.metric("Churn Rate", f"{churn_rate:.1%}")
    c3.metric("Best Classification Accuracy", f"{best_accuracy:.2%}")

    st.plotly_chart(plot_revenue_trend_interactive(df), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_customer_segmentation(df), use_container_width=True)
    with col2:
        st.plotly_chart(plot_churn_distribution(df), use_container_width=True)


def predictions_page(df: pd.DataFrame, artifacts: dict):
    st.header("Predictions")
    st.write(
        f"Best churn model: **{artifacts['best_clf_name']}** | Best revenue model: **{artifacts['best_reg_name']}**"
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Classification Scores")
        st.dataframe(artifacts["clf_scores"], use_container_width=True)
    with col2:
        st.subheader("Regression Scores")
        st.dataframe(artifacts["reg_scores"], use_container_width=True)

    clf_fig, reg_fig = plot_model_comparison(artifacts["clf_scores"], artifacts["reg_scores"])
    st.plotly_chart(clf_fig, use_container_width=True)
    st.plotly_chart(reg_fig, use_container_width=True)

    st.subheader("Single Customer Prediction")
    customer_id = st.selectbox("Select Customer", df["customer_id"].astype(int).tolist())
    selected = df[df["customer_id"] == customer_id].copy()

    X_selected = selected.drop(columns=["customer_id", "snapshot_date", "churn", "revenue_next_3m"])
    churn_prob = artifacts["best_clf"].predict_proba(X_selected)[0][1]
    revenue_pred = artifacts["best_reg"].predict(X_selected)[0]

    p1, p2 = st.columns(2)
    p1.metric("Predicted Churn Probability", f"{churn_prob:.1%}")
    p2.metric("Predicted Revenue (Next 3M)", f"{revenue_pred:,.2f}")

    report_df = pd.DataFrame(
        {
            "customer_id": [int(customer_id)],
            "predicted_churn_probability": [round(float(churn_prob), 4)],
            "predicted_revenue_next_3m": [round(float(revenue_pred), 2)],
        }
    )
    st.download_button(
        "Download Prediction Report",
        data=report_df.to_csv(index=False).encode("utf-8"),
        file_name="prediction_report.csv",
        mime="text/csv",
    )


def insights_page(df: pd.DataFrame, artifacts: dict):
    st.header("Insights")
    insight_payload = generate_business_insights(
        df,
        artifacts["churn_probs"],
        artifacts["revenue_preds"],
        artifacts["feature_importance"],
    )

    for line in insight_payload["insight_lines"]:
        st.info(line)

    st.subheader("High Risk Customers")
    st.dataframe(
        insight_payload["high_risk_customers"][
            [
                "customer_id",
                "region",
                "contract_type",
                "monthly_spend",
                "predicted_churn_probability",
                "predicted_revenue_next_3m",
            ]
        ],
        use_container_width=True,
    )

    st.subheader("Static Visual Analytics")
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(plot_correlation_heatmap(df))
        st.pyplot(plot_distribution(df, "monthly_spend"))
    with c2:
        st.pyplot(plot_feature_importance(artifacts["feature_importance"]))
        st.pyplot(plot_distribution(df, "revenue_next_3m"))


def main():
    df = get_data()
    filtered_df = apply_filters(df)

    if filtered_df.empty:
        st.warning("No records match current filters. Please adjust the sidebar options.")
        return

    artifacts = train_pipeline(filtered_df)

    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Go to", ["Overview", "Predictions", "Insights"])

    if page == "Overview":
        overview_page(filtered_df, artifacts)
    elif page == "Predictions":
        predictions_page(filtered_df, artifacts)
    else:
        insights_page(filtered_df, artifacts)


if __name__ == "__main__":
    main()
