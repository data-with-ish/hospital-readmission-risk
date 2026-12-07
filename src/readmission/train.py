"""Train, select, evaluate and save the model.

    python -m readmission.train                # real data (data/diabetic_data.csv)
    python -m readmission.train --synthetic    # smoke test, no download needed
"""

import argparse
import json
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit

from readmission import config, data, model
from readmission.synthetic import make_synthetic


def split_by_patient(df):
    """60/20/20 split where a patient appears in only one part (prevents leakage)."""
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=config.SEED)
    rest_idx, test_idx = next(outer.split(df, groups=df[config.GROUP]))
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=config.SEED)
    train_idx, val_idx = next(inner.split(rest, groups=rest[config.GROUP]))
    return rest.iloc[train_idx], rest.iloc[val_idx], test


def subgroup_audit(test, proba, threshold, min_rows=200, min_events=20):
    rows = []
    for column in config.AUDIT_COLUMNS:
        for value in sorted(test[column].unique()):
            mask = (test[column] == value).to_numpy()
            y = test.loc[mask, config.TARGET]
            if mask.sum() < min_rows or y.sum() < min_events or y.nunique() < 2:
                continue
            metrics = model.evaluate(y, proba[mask], threshold)
            rows.append(
                {"attribute": column, "group": value, "mean_predicted": proba[mask].mean()}
                | metrics
            )
    return pd.DataFrame(rows)


def log_to_mlflow(name, params, metrics, artifact_dir):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{config.ROOT / 'mlflow.db'}")
    mlflow.set_experiment("readmission-risk")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(artifact_dir))


def train(raw, source, artifact_dir=config.ARTIFACT_DIR, capacity=0.10, track=True):
    df = data.build_cohort(raw)
    train_df, val_df, test_df = split_by_patient(df)

    fitted, scores = {}, {}
    for name, pipeline in model.candidates().items():
        model.fit(pipeline, train_df[config.FEATURES], train_df[config.TARGET])
        val_proba = pipeline.predict_proba(val_df[config.FEATURES])[:, 1]
        fitted[name] = pipeline
        scores[name] = float(average_precision_score(val_df[config.TARGET], val_proba))
        print(f"{name:22s} validation PR-AUC = {scores[name]:.4f}")

    best = max(scores, key=scores.get)
    pipeline = fitted[best]

    # Threshold = the top `capacity` share of validation patients, i.e. what a
    # care-management team can actually follow up on.
    val_proba = pipeline.predict_proba(val_df[config.FEATURES])[:, 1]
    threshold = float(np.quantile(val_proba, 1 - capacity))

    test_proba = pipeline.predict_proba(test_df[config.FEATURES])[:, 1]
    metrics = model.evaluate(test_df[config.TARGET], test_proba, threshold)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": best,
        "data_source": source,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "threshold": threshold,
        "capacity": capacity,
        "validation_pr_auc": scores,
        "test_metrics": metrics,
        "rows": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
    }
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, artifact_dir / "model.joblib")
    (artifact_dir / "metrics.json").write_text(json.dumps(metadata, indent=2))

    subgroup_audit(test_df, test_proba, threshold).to_csv(
        artifact_dir / "subgroup_audit.csv", index=False
    )
    importance = model.contributions(pipeline, test_df[config.FEATURES].head(2000))
    importance.abs().mean().sort_values(ascending=False).rename("mean_abs_contribution").to_csv(
        artifact_dir / "feature_importance.csv", index_label="feature"
    )
    deciles = pd.DataFrame({"predicted": test_proba, "observed": test_df[config.TARGET].to_numpy()})
    deciles["decile"] = pd.qcut(deciles["predicted"].rank(method="first"), 10, labels=False) + 1
    deciles.groupby("decile")[["predicted", "observed"]].mean().to_csv(
        artifact_dir / "calibration.csv"
    )

    if track:
        log_to_mlflow(
            best,
            {"model": best, "data_source": source, "capacity": capacity},
            {k: v for k, v in metrics.items() if k != "n"},
            artifact_dir,
        )
    return metadata


def share(text):
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1, for example 0.10")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="use generated demo data")
    parser.add_argument("--capacity", type=share, default=0.10, help="share of patients to flag")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    if args.synthetic:
        raw, source = make_synthetic(), "synthetic"
        raw = raw.replace({"race": {"?": None}})
    else:
        if not config.RAW_CSV.exists():
            print("Downloading dataset from UCI ...")
            data.download()
        raw, source = data.load_raw(), "uci"

    result = train(raw, source, capacity=args.capacity, track=not args.no_mlflow)
    print(json.dumps(result["test_metrics"], indent=2))
    print(f"Selected: {result['model_name']} | data: {source}")


if __name__ == "__main__":
    main()
