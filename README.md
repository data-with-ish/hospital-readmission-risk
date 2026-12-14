# Hospital Readmission Risk Service

Predicts the chance that a patient with diabetes is **readmitted within 30 days** of discharge,
flags the highest-risk patients for follow-up, and explains each score through a REST API.

## The problem

Care-management teams can only call a limited number of patients after discharge. This service
ranks discharges by risk so that limited capacity goes where it is most likely to matter.
By default the threshold flags about the top 10% (`--capacity`).

## Architecture

```
UCI CSV -> cohort rules -> features -> patient-level split -> LogReg vs XGBoost
        -> artifacts (model, metrics, audit, calibration) -> FastAPI -> Docker
```

## Quick start

Requires Python 3.12+. On macOS, XGBoost also needs `brew install libomp`.

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -c constraints.txt -e ".[dev,tracking]"
python -m readmission.train        # downloads the UCI data on first run
pytest -q
uvicorn readmission.api:app        # open http://localhost:8000/docs
```

If the automatic download fails, download the zip from the UCI page linked under
[Data](#data) and put `diabetic_data.csv` in a `data/` folder.

No download or just trying it out: `python -m readmission.train --synthetic`.
Synthetic results are meaningless clinically; the API reports `data_source` so you can tell.

Score the sample patient:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" -d @docs/example_request.json
```

Docker (after training): `docker build -t readmission-risk . && docker run -p 8000:8000 readmission-risk`

MLflow runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Results

Training writes these to `artifacts/`:

| File | Contents |
|---|---|
| `metrics.json` | ROC-AUC, PR-AUC, Brier score, precision, recall and lift on held-out patients |
| `calibration.csv` | Predicted vs observed rate by risk decile |
| `feature_importance.csv` | Mean absolute contribution per feature |
| `subgroup_audit.csv` | Performance by race and gender |

<!-- results:start -->
## Results on real data

Held-out test set of 19,802 hospital stays. 11.2% were readmitted within 30 days.

| Metric | Value |
|---|---|
| ROC AUC | 0.666 |
| PR AUC (a random ranking scores 0.112) | 0.222 |
| Stays flagged for follow-up | 10.0% |
| Readmitted among flagged | 26.4% |
| Share of all readmissions caught | 23.6% |
| Lift over random selection | 2.4x |

Accuracy is modest, which limits how this could be used: most readmissions are not flagged.

| Model | Validation PR AUC |
|---|---|
| logistic regression | 0.212 |
| xgboost | 0.223 |

Selected model: **xgboost**.

![Readmission rate by risk group](docs/results/risk_deciles.png)
![Top drivers](docs/results/drivers.png)
![Calibration](docs/results/calibration.png)
![Recall by group](docs/results/recall_by_group.png)

<!-- results:end -->

## Design decisions

- **Patient-level split.** Patients have repeat encounters; a random row split would leak.
- **Death and hospice discharges removed.** Including them would distort the label.
- **Baseline must be beaten.** The model with the better validation PR-AUC is chosen.
- **No resampling or class weights.** The output is used as a probability.
- **PR-AUC and lift over accuracy.** The outcome is rare, so accuracy misleads.
- **Race and gender are not inputs.** They are used only to audit performance. This alone
  does not guarantee fairness, since other features can act as proxies.
- **Explanations** are TreeSHAP (XGBoost) or coefficient x (value - training average)
  (logistic regression), in log-odds relative to an average patient. They describe the model,
  not causes of readmission.

## Limitations

- Data is from 130 US hospitals, 1999-2008, uses ICD-9 codes and covers diabetes encounters.
  Practice has changed since then.
- Expect modest accuracy: social factors and post-discharge care are not in the data.
- Not validated for clinical use. This is a portfolio project, not a medical device.

## Next steps

Time-based validation, hyperparameter search with grouped cross-validation, drift
monitoring, authentication and request logging for the API.

## Data

[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296),
UCI Machine Learning Repository. The data is not committed to this repository.
