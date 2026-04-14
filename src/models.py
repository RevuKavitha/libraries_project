from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def train_classification_models(preprocessor, X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),
    }

    trained = {}
    for name, estimator in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        trained[name] = pipeline

    return trained


def evaluate_classification_models(models, X_test, y_test) -> pd.DataFrame:
    records = []
    for name, model in models.items():
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        records.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, preds),
                "Precision": precision_score(y_test, preds, zero_division=0),
                "Recall": recall_score(y_test, preds, zero_division=0),
                "F1": f1_score(y_test, preds, zero_division=0),
                "ROC_AUC": roc_auc_score(y_test, probs),
            }
        )

    return pd.DataFrame(records).sort_values("Recall", ascending=False).reset_index(drop=True)


def train_regression_models(preprocessor, X_train, y_train):
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=350,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    trained = {}
    for name, estimator in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        trained[name] = pipeline

    return trained


def evaluate_regression_models(models, X_test, y_test) -> pd.DataFrame:
    records = []
    for name, model in models.items():
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        records.append(
            {
                "Model": name,
                "RMSE": rmse,
                "MAE": mean_absolute_error(y_test, preds),
                "R2": r2_score(y_test, preds),
            }
        )

    return pd.DataFrame(records).sort_values("RMSE", ascending=True).reset_index(drop=True)


def pick_best_models(classification_scores: pd.DataFrame, regression_scores: pd.DataFrame, clf_models, reg_models):
    best_clf_name = classification_scores.iloc[0]["Model"]
    best_reg_name = regression_scores.iloc[0]["Model"]
    return clf_models[best_clf_name], reg_models[best_reg_name], best_clf_name, best_reg_name


def compute_feature_importance(model_pipeline, X_reference: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    preprocessor = model_pipeline.named_steps["preprocessor"]
    estimator = model_pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_).ravel()
    else:
        importance = np.zeros(len(feature_names))

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importance})
    importance_df = importance_df.sort_values("importance", ascending=False).head(top_n)
    return importance_df
