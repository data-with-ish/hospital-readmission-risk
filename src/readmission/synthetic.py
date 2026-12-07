"""Synthetic data with the UCI column layout, for tests and CI only.

Metrics computed on this data say nothing about real patients.
"""

import numpy as np
import pandas as pd


def make_synthetic(rows=6000, seed=42):
    rng = np.random.default_rng(seed)
    inpatient = rng.poisson(0.6, rows)
    emergency = rng.poisson(0.2, rows)
    stay = rng.integers(1, 15, rows)
    age = rng.integers(2, 10, rows) * 10
    insulin = rng.choice(["No", "Steady", "Up", "Down"], rows, p=[0.47, 0.30, 0.11, 0.12])
    logit = -3.0 + 0.55 * inpatient + 0.25 * emergency + 0.05 * stay + 0.3 * (insulin == "Down")
    early = rng.random(rows) < 1 / (1 + np.exp(-logit))
    later = np.where(rng.random(rows) < 0.4, ">30", "NO")

    return pd.DataFrame(
        {
            "encounter_id": np.arange(1, rows + 1),
            "patient_nbr": rng.integers(1, int(rows * 0.7), rows),
            "race": rng.choice(["Caucasian", "AfricanAmerican", "Hispanic", "?"], rows),
            "gender": rng.choice(["Female", "Male"], rows),
            "age": [f"[{a}-{a + 10})" for a in age],
            "admission_type_id": rng.integers(1, 4, rows),
            "discharge_disposition_id": rng.choice([1, 3, 6, 11], rows, p=[0.7, 0.15, 0.13, 0.02]),
            "admission_source_id": rng.choice([1, 7], rows),
            "time_in_hospital": stay,
            "num_lab_procedures": rng.integers(1, 80, rows),
            "num_procedures": rng.integers(0, 7, rows),
            "num_medications": rng.integers(1, 40, rows),
            "number_outpatient": rng.poisson(0.4, rows),
            "number_emergency": emergency,
            "number_inpatient": inpatient,
            "diag_1": rng.choice(["250.02", "428", "486", "574", "599", "V58"], rows),
            "number_diagnoses": rng.integers(1, 10, rows),
            "max_glu_serum": rng.choice(["None", "Norm", ">200"], rows, p=[0.9, 0.05, 0.05]),
            "A1Cresult": rng.choice(["None", "Norm", ">7", ">8"], rows, p=[0.8, 0.06, 0.05, 0.09]),
            "insulin": insulin,
            "change": rng.choice(["No", "Ch"], rows),
            "diabetesMed": rng.choice(["No", "Yes"], rows, p=[0.23, 0.77]),
            "readmitted": np.where(early, "<30", later),
        }
    )
