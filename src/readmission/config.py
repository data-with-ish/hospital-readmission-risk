"""Shared constants: paths, feature lists and cohort rules."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
RAW_CSV = DATA_DIR / "diabetic_data.csv"

SEED = 42
TARGET = "readmitted_30d"
GROUP = "patient_nbr"

# Discharge codes for death or hospice: these patients cannot be readmitted
# in the usual sense, so keeping them would bias the model.
EXCLUDED_DISCHARGE_IDS = (11, 13, 14, 19, 20, 21)

NUMERIC = [
    "age_mid",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

CATEGORICAL = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "diag_group",
    "max_glu_serum",
    "A1Cresult",
    "insulin",
    "change",
    "diabetesMed",
]

FEATURES = NUMERIC + CATEGORICAL

# Never used as model inputs; used only to audit performance by subgroup.
AUDIT_COLUMNS = ["race", "gender"]
