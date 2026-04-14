from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns


sns.set_theme(style="whitegrid")


def plot_correlation_heatmap(df: pd.DataFrame):
    numeric_df = df.select_dtypes(include=["number"])
    corr = numeric_df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(corr, cmap="RdYlBu_r", annot=False, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    return fig


def plot_feature_importance(feature_importance_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=feature_importance_df, x="importance", y="feature", palette="crest", ax=ax)
    ax.set_title("Top Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    return fig


def plot_distribution(df: pd.DataFrame, column: str):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(df[column], kde=True, bins=30, color="#2a9d8f", ax=ax)
    ax.set_title(f"Distribution: {column}")
    fig.tight_layout()
    return fig


def plot_revenue_trend_interactive(df: pd.DataFrame):
    monthly = (
        df.assign(month=df["snapshot_date"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)["monthly_spend"]
        .sum()
        .sort_values("month")
    )
    fig = px.line(
        monthly,
        x="month",
        y="monthly_spend",
        markers=True,
        title="Interactive Revenue Trend",
        color_discrete_sequence=["#0a9396"],
    )
    fig.update_layout(xaxis_title="Month", yaxis_title="Total Monthly Spend", template="plotly_white")
    return fig


def plot_customer_segmentation(df: pd.DataFrame):
    agg = (
        df.groupby("region", as_index=False)
        .agg(avg_spend=("monthly_spend", "mean"), avg_engagement=("engagement_score", "mean"), customers=("customer_id", "count"))
    )
    fig = px.scatter(
        agg,
        x="avg_engagement",
        y="avg_spend",
        size="customers",
        color="region",
        title="Customer Segmentation by Region",
        template="plotly_white",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(xaxis_title="Average Engagement", yaxis_title="Average Monthly Spend")
    return fig


def plot_churn_distribution(df: pd.DataFrame):
    churn_counts = df["churn"].value_counts().rename(index={0: "Retained", 1: "Churned"}).reset_index()
    churn_counts.columns = ["status", "count"]
    fig = px.pie(
        churn_counts,
        names="status",
        values="count",
        hole=0.58,
        title="Churn Distribution",
        color="status",
        color_discrete_map={"Retained": "#94d2bd", "Churned": "#ee9b00"},
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig


def plot_model_comparison(classification_df: pd.DataFrame, regression_df: pd.DataFrame):
    clf_fig = px.bar(
        classification_df,
        x="Model",
        y=["Accuracy", "Precision", "Recall", "F1"],
        barmode="group",
        title="Classification Model Comparison",
        template="plotly_white",
    )

    reg_fig = px.bar(
        regression_df,
        x="Model",
        y=["RMSE", "MAE", "R2"],
        barmode="group",
        title="Regression Model Comparison",
        template="plotly_white",
    )

    return clf_fig, reg_fig
