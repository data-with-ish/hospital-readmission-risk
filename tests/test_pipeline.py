import argparse

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from readmission import config, data, model
from readmission.api import Encounter, app
from readmission.synthetic import make_synthetic
from readmission.train import share, split_by_patient, train

EXAMPLE = Encounter.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    path = tmp_path_factory.mktemp("artifacts")
    train(make_synthetic(rows=3000), "synthetic", artifact_dir=path, track=False)
    return path


@pytest.fixture
def client(artifacts, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(artifacts / "model.joblib"))
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    ("code", "group"),
    [
        ("250.83", "diabetes"),
        ("428", "circulatory"),
        ("V58", "other"),
        (None, "missing"),
        ("inf", "other"),
        ("1e999", "other"),
    ],
)
def test_diagnosis_group(code, group):
    assert data.diagnosis_group(code) == group


def test_cohort_drops_expired_and_labels_only_30_day():
    raw = make_synthetic(rows=500)
    cohort = data.build_cohort(raw)
    assert (
        not cohort["discharge_disposition_id"].astype(int).isin(config.EXCLUDED_DISCHARGE_IDS).any()
    )
    assert (cohort[config.TARGET] == (cohort["readmitted"] == "<30")).all()


def test_no_patient_leaks_across_splits():
    train_df, val_df, test_df = split_by_patient(data.build_cohort(make_synthetic(rows=2000)))
    ids = [set(part[config.GROUP]) for part in (train_df, val_df, test_df)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_sensitive_attributes_are_not_features():
    assert not set(config.AUDIT_COLUMNS) & set(config.FEATURES)


def test_contributions_add_up_to_the_prediction(artifacts):
    pipeline = joblib.load(artifacts / "model.joblib")["pipeline"]
    rows = data.build_cohort(make_synthetic(rows=200))[config.FEATURES]
    proba = pipeline.predict_proba(rows)[:, 1]
    log_odds = np.log(proba / (1 - proba))
    # Contributions plus one constant bias term must rebuild the model output.
    bias = log_odds - model.contributions(pipeline, rows).sum(axis=1).to_numpy()
    assert np.ptp(bias) < 1e-3


def test_health_and_predict(client):
    assert client.get("/health").json()["data_source"] == "synthetic"
    body = client.post("/predict", json=EXAMPLE).json()
    assert 0 <= body["risk_probability"] <= 1
    assert len(body["top_factors"]) == 5


@pytest.mark.parametrize(
    "change", [{"time_in_hospital": 99}, {"age": "75"}, {"discharge_disposition_id": 11}, {"x": 1}]
)
def test_bad_input_is_rejected(client, change):
    assert client.post("/predict", json=EXAMPLE | change).status_code == 422


def test_missing_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "none.joblib"))
    with TestClient(app) as test_client:
        assert test_client.get("/health").status_code == 503


def test_missing_values_survive_loading(tmp_path):
    csv = tmp_path / "x.csv"
    pd.DataFrame({"race": ["?"], "A1Cresult": ["None"]}).to_csv(csv, index=False)
    loaded = data.load_raw(csv)
    assert pd.isna(loaded.loc[0, "race"])
    assert loaded.loc[0, "A1Cresult"] == "None"


@pytest.mark.parametrize("name", ["logistic_regression", "xgboost"])
def test_both_models_explain_and_load_from_csv(name, tmp_path):
    csv = tmp_path / "raw.csv"
    make_synthetic(rows=1500).to_csv(csv, index=False)
    cohort = data.build_cohort(data.load_raw(csv))
    pipeline = model.fit(
        model.candidates()[name], cohort[config.FEATURES], cohort[config.TARGET]
    )
    rows = cohort[config.FEATURES].head(100)
    proba = pipeline.predict_proba(rows)[:, 1]
    parts = model.contributions(pipeline, rows)
    assert set(parts.columns) == set(config.FEATURES)
    assert np.ptp(np.log(proba / (1 - proba)) - parts.sum(axis=1).to_numpy()) < 1e-3


def test_nan_body_is_rejected_without_echoing_input(client):
    response = client.post(
        "/predict", content='{"age": NaN}', headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert all("input" not in item for item in response.json()["detail"])


@pytest.mark.parametrize("value", ["0", "1", "1.5", "-0.1", "nan"])
def test_capacity_must_be_a_share(value):
    with pytest.raises(argparse.ArgumentTypeError):
        share(value)


def test_linear_explanations_are_relative_to_the_average_patient():
    cohort = data.build_cohort(make_synthetic(rows=3000))
    X, y = cohort[config.FEATURES], cohort[config.TARGET]
    pipeline = model.fit(model.candidates()["logistic_regression"], X, y)
    before = model.contributions(pipeline, X)
    assert np.abs(before.mean()).max() < 1e-6

    # Moving a constant between one category group and the intercept changes no
    # prediction, so it must not change any explanation either.
    prep, clf = pipeline.named_steps["prep"], pipeline.named_steps["clf"]
    group = [n.startswith("cat__change_") for n in prep.get_feature_names_out()]
    proba = pipeline.predict_proba(X)[:, 1]
    clf.coef_[0, group] += 2.0
    clf.intercept_ -= 2.0
    assert np.allclose(pipeline.predict_proba(X)[:, 1], proba)
    assert np.allclose(model.contributions(pipeline, X), before)
