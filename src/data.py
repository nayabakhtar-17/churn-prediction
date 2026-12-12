"""Load, clean and validate Telco churn data."""
from functools import lru_cache

import pandas as pd

from src.config import (CATEGORICAL, DATA_PATH, FEATURES, ID_COL, MAX_UPLOAD_ROWS,
                        NUMERIC, TARGET)

_SENIOR = {"0": "No", "0.0": "No", "no": "No", "1": "Yes", "1.0": "Yes", "yes": "Yes"}


def load_raw(path=DATA_PATH):
    """Read the raw CSV exactly as downloaded."""
    return pd.read_csv(path)


def clean_features(df):
    """Return a copy with tidy text, 'Yes/No' SeniorCitizen and numeric columns.

    TotalCharges is blank (a space) for 11 customers with tenure 0 in the
    original file; to_numeric(errors="coerce") turns those into NaN, which the
    pipeline imputes using TRAINING data only.
    """
    out = df.copy()
    out.columns = out.columns.str.strip()
    for col in CATEGORICAL:
        if col in out.columns:
            out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    if "SeniorCitizen" in out.columns:
        out["SeniorCitizen"] = out["SeniorCitizen"].astype(str).str.strip().str.lower().map(_SENIOR)
    for col in NUMERIC:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def get_xy(df):
    """Split a raw dataframe into features X and a 0/1 target y (1 = churned)."""
    cleaned = clean_features(df)
    y = (cleaned[TARGET].astype(str).str.strip() == "Yes").astype(int)
    return cleaned[FEATURES], y


@lru_cache(maxsize=1)
def allowed_values():
    """Category values seen in the training data, used to validate user input."""
    cleaned = clean_features(load_raw())
    return {col: sorted(cleaned[col].dropna().unique().tolist()) for col in CATEGORICAL}


def row_problems(cleaned):
    """Text describing what is wrong with each row ('' means the row is fine)."""
    allowed = allowed_values()
    problems = pd.Series("", index=cleaned.index, dtype=object)
    for col in NUMERIC:
        bad = cleaned[col].lt(0)
        if col != "TotalCharges":          # a blank TotalCharges is legitimate (new customer)
            bad = bad | cleaned[col].isna()
        problems.loc[bad] = problems.loc[bad] + f"{col} is missing or negative; "
    for col in CATEGORICAL:
        bad = ~cleaned[col].isin(allowed[col])
        problems.loc[bad] = problems.loc[bad] + f"{col} has an unknown value; "
    return problems


def validate_upload(df):
    """Check an uploaded CSV. Returns (errors, cleaned_dataframe_or_None)."""
    if df is None or df.empty:
        return ["The file has no rows."], None
    cleaned = clean_features(df)
    missing = [c for c in FEATURES if c not in cleaned.columns]
    if missing:
        return [f"Missing required column(s): {', '.join(missing)}. "
                f"Use the sample CSV as a template (the {ID_COL} column is optional)."], None
    if len(cleaned) > MAX_UPLOAD_ROWS:
        return [f"The file has {len(cleaned):,} rows; the limit is {MAX_UPLOAD_ROWS:,}."], None
    return [], cleaned
