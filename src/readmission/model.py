"""Model pipelines, metrics and per-prediction explanations."""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from readmission import config


def _preprocessor():
    return ColumnTransformer(
        [
            ("num", StandardScaler(), config.NUMERIC),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False),
                config.CATEGORICAL,
            ),
        ]
    )


def candidates():
    """Baseline first: the boosted model has to beat it to be chosen.

    No class re-weighting or resampling, so probabilities stay calibrated.
    """
    return {
        "logistic_regression": Pipeline(
            [("prep", _preprocessor()), ("clf", LogisticRegression(max_iter=2000, C=0.5))]
        ),
        "xgboost": Pipeline(
            [
                ("prep", _preprocessor()),
                (
                    "clf",
                    xgb.XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.02,
                        max_depth=4,
                        min_child_weight=10,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=5.0,
                        eval_metric="logloss",
                        random_state=config.SEED,
                        n_jobs=4,
                    ),
                ),
            ]
        ),
    }


def fit(pipeline, X, y):
    """Fit, and remember the average training row as the baseline for explanations."""
    pipeline.fit(X, y)
    matrix = pipeline.named_steps["prep"].transform(X)
    pipeline.named_steps["clf"].feature_means_ = matrix.mean(axis=0)
    return pipeline


def evaluate(y_true, proba, threshold):
    y_true = np.asarray(y_true)
    flagged = proba >= threshold
    hits = int((flagged & (y_true == 1)).sum())
    precision = hits / max(int(flagged.sum()), 1)
    return {
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "flag_rate": float(flagged.mean()),
        "precision_at_threshold": float(precision),
        "recall_at_threshold": float(hits / max(int(y_true.sum()), 1)),
        "lift_at_threshold": float(precision / y_true.mean()),
    }


def contributions(pipeline, X):
    """Log-odds contribution of each original feature, one row per record.

    Uses TreeSHAP for XGBoost. For the linear model it is
    coefficient x (value - training average), so 0 means "same as average".
    """
    prep, clf = pipeline.named_steps["prep"], pipeline.named_steps["clf"]
    matrix = prep.transform(X)
    if isinstance(clf, xgb.XGBClassifier):
        values = clf.get_booster().predict(xgb.DMatrix(matrix), pred_contribs=True)[:, :-1]
    else:
        values = (matrix - clf.feature_means_) * clf.coef_[0]

    owners = []
    for name in prep.get_feature_names_out():
        raw = name.split("__", 1)[1]
        owners.append(next(f for f in config.FEATURES if raw == f or raw.startswith(f + "_")))
    return pd.DataFrame(values, columns=owners).T.groupby(level=0).sum().T
