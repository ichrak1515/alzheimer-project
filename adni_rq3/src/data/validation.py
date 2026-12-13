"""Validation checks that fail early on malformed or leaky data."""
from __future__ import annotations

import pandas as pd


def validate_merged_data(df: pd.DataFrame) -> None:
    required = {"RID", "VISCODE_NORM", "VISIT_MONTH", "CDGLOBAL"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Merged data is missing required columns: {missing}")
    if df["RID"].isna().any():
        raise ValueError("RID contains missing values.")
    if df[["RID", "VISCODE_NORM"]].assign(
        VISCODE_NORM=df["VISCODE_NORM"].astype(object)
    ).duplicated().any():
        raise ValueError("Duplicate participant/visit rows detected.")
    cdr = pd.to_numeric(df["CDGLOBAL"], errors="coerce")
    # Cleaned CDR global scores should lie in [0, 4] (missing values are NaN).
    invalid = cdr.notna() & ~cdr.between(0, 4)
    if invalid.any():
        raise ValueError("CDGLOBAL contains values outside the expected range 0-4.")


def validate_labels(labels_df: pd.DataFrame) -> None:
    required = {"RID", "LABEL"}
    missing = sorted(required - set(labels_df.columns))
    if missing:
        raise ValueError(f"Labels are missing required columns: {missing}")
    if labels_df["RID"].duplicated().any():
        raise ValueError("labels_df contains duplicate participant IDs.")
    labels = set(pd.to_numeric(labels_df["LABEL"], errors="coerce").dropna().unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"LABEL must contain only 0 or 1; found {sorted(labels)}")


def validate_split_disjoint(train_rids, val_rids, test_rids) -> None:
    train, val, test = map(set, (train_rids, val_rids, test_rids))
    if train & val or train & test or val & test:
        raise ValueError("Train, validation, and test participant IDs overlap.")
