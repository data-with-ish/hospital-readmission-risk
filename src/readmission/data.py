"""Download, load and clean the encounter data."""

import io
import urllib.request
import zipfile

import pandas as pd

from readmission import config

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)


def download(dest=config.RAW_CSV):
    """Fetch diabetic_data.csv from the UCI Machine Learning Repository."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UCI_URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    member = next(n for n in archive.namelist() if n.endswith("diabetic_data.csv"))
    dest.write_bytes(archive.read(member))
    return dest


def load_raw(path=config.RAW_CSV):
    # "None" is a real category (test not ordered); only "?" means missing.
    return pd.read_csv(path, na_values=["?"], keep_default_na=False, low_memory=False)


def diagnosis_group(code):
    """Collapse an ICD-9 code into a clinical group."""
    if code is None or pd.isna(code) or str(code).strip() in ("", "?"):
        return "missing"
    text = str(code).strip()
    if text[0] in "VEve":
        return "other"
    try:
        number = int(float(text))
    except (ValueError, OverflowError):
        return "other"
    if number == 250:
        return "diabetes"
    if 390 <= number <= 459 or number == 785:
        return "circulatory"
    if 460 <= number <= 519 or number == 786:
        return "respiratory"
    if 520 <= number <= 579 or number == 787:
        return "digestive"
    if 580 <= number <= 629 or number == 788:
        return "genitourinary"
    if 800 <= number <= 999:
        return "injury"
    if 710 <= number <= 739:
        return "musculoskeletal"
    if 140 <= number <= 239:
        return "neoplasm"
    return "other"


def age_midpoint(band):
    """'[70-80)' -> 75."""
    low, high = str(band).strip("[)").split("-")
    return (int(low) + int(high)) / 2


def add_features(df):
    """Feature engineering shared by training and serving."""
    out = df.copy()
    out["age_mid"] = out["age"].map(age_midpoint)
    out["diag_group"] = out["diag_1"].map(diagnosis_group)
    for column in config.CATEGORICAL:
        out[column] = out[column].astype("object").fillna("missing").astype(str)
    return out


def build_cohort(raw):
    """Apply inclusion rules and create the 30-day readmission label."""
    df = raw[~raw["discharge_disposition_id"].isin(config.EXCLUDED_DISCHARGE_IDS)].copy()
    df[config.TARGET] = (df["readmitted"] == "<30").astype(int)
    for column in config.AUDIT_COLUMNS:
        df[column] = df[column].fillna("missing")
    return add_features(df).reset_index(drop=True)
