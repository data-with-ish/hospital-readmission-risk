"""REST service that scores one discharge at a time."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from readmission import config, data, model

AgeBand = Literal[
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)",
]
Dose = Literal["No", "Steady", "Up", "Down"]


class Encounter(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "age": "[70-80)",
                "admission_type_id": 1,
                "discharge_disposition_id": 1,
                "admission_source_id": 7,
                "time_in_hospital": 6,
                "num_lab_procedures": 52,
                "num_procedures": 1,
                "num_medications": 18,
                "number_outpatient": 0,
                "number_emergency": 1,
                "number_inpatient": 3,
                "number_diagnoses": 9,
                "diag_1": "428",
                "max_glu_serum": "None",
                "A1Cresult": ">8",
                "insulin": "Down",
                "change": "Ch",
                "diabetesMed": "Yes",
            }
        },
    )

    age: AgeBand
    admission_type_id: int = Field(ge=1, le=8)
    discharge_disposition_id: int = Field(ge=1, le=30)
    admission_source_id: int = Field(ge=1, le=26)
    time_in_hospital: int = Field(ge=1, le=14)
    num_lab_procedures: int = Field(ge=0, le=200)
    num_procedures: int = Field(ge=0, le=20)
    num_medications: int = Field(ge=0, le=100)
    number_outpatient: int = Field(ge=0, le=100)
    number_emergency: int = Field(ge=0, le=100)
    number_inpatient: int = Field(ge=0, le=50)
    number_diagnoses: int = Field(ge=1, le=20)
    diag_1: str | None = None
    max_glu_serum: Literal["None", "Norm", ">200", ">300"] = "None"
    A1Cresult: Literal["None", "Norm", ">7", ">8"] = "None"
    insulin: Dose = "No"
    change: Literal["No", "Ch"] = "No"
    diabetesMed: Literal["No", "Yes"] = "No"


class Factor(BaseModel):
    feature: str
    value: str
    contribution: float


class Prediction(BaseModel):
    risk_probability: float
    flag_for_follow_up: bool
    threshold: float
    top_factors: list[Factor]
    model_name: str
    data_source: str


def model_path():
    return Path(os.getenv("MODEL_PATH", config.ARTIFACT_DIR / "model.joblib"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Only load artifacts you built yourself: joblib files can execute code.
    path = model_path()
    app.state.bundle = joblib.load(path) if path.exists() else None
    yield


app = FastAPI(title="Hospital Readmission Risk Service", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    # Do not echo the input back: it is patient data, and NaN cannot be serialized.
    detail = [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health(request: Request):
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(503, "No model found. Run: python -m readmission.train")
    meta = bundle["metadata"]
    return {
        "status": "ok",
        "model_name": meta["model_name"],
        "data_source": meta["data_source"],
        "trained_at": meta["trained_at"],
    }


@app.post("/predict", response_model=Prediction)
def predict(encounter: Encounter, request: Request):
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(503, "No model found. Run: python -m readmission.train")
    if encounter.discharge_disposition_id in config.EXCLUDED_DISCHARGE_IDS:
        raise HTTPException(422, "Death and hospice discharges are outside the model's scope.")

    pipeline, meta = bundle["pipeline"], bundle["metadata"]
    features = data.add_features(pd.DataFrame([encounter.model_dump()]))[config.FEATURES]
    probability = float(pipeline.predict_proba(features)[0, 1])
    parts = model.contributions(pipeline, features).iloc[0]
    top = parts.reindex(parts.abs().sort_values(ascending=False).index).head(5)
    return Prediction(
        risk_probability=round(probability, 4),
        flag_for_follow_up=probability >= meta["threshold"],
        threshold=round(meta["threshold"], 4),
        top_factors=[
            Factor(feature=name, value=str(features.iloc[0][name]), contribution=round(float(v), 4))
            for name, v in top.items()
        ],
        model_name=meta["model_name"],
        data_source=meta["data_source"],
    )
