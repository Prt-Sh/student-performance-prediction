"""Data loading, cleaning, deduplication, encoding, scaling, and splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from data.generate_dataset import ensure_dataset
from src.config import (
    CATEGORICAL_FEATURES,
    CLASS_ORDER,
    DATASET_PATH,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_BOUNDS,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)


@dataclass
class PreparedData:
    """Container for cleaned, split datasets and fitted label encoder."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: Any
    y_test: Any
    label_encoder: LabelEncoder
    cleaning_summary: dict[str, int]
    cleaned_df: pd.DataFrame


def load_raw_data(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the student performance CSV, generating it first if missing."""
    path = ensure_dataset(output_path=dataset_path)
    df = pd.read_csv(path)

    required_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Dataset at {path} is missing required columns: {sorted(missing_cols)}"
        )
    return df


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean, validate, and deduplicate the raw student dataset.

    Steps:
    1. Remove exact duplicate rows and duplicate student_id entries.
    2. Normalize whitespace and casing on categorical & target columns.
    3. Drop rows with missing or unrecognized target labels.
    4. Coerce numeric columns and clip out-of-range values to NaN for imputation.
    """
    initial_rows = len(df)
    cleaned = df.copy()

    # 1. Deduplication
    cleaned = cleaned.drop_duplicates()
    if ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=[ID_COLUMN], keep="first")
    duplicates_removed = initial_rows - len(cleaned)

    # 2. Standardize categorical and target text
    for col in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].apply(
                lambda x: str(x).strip().title()
                if pd.notna(x) and str(x).strip().lower() not in {"", "nan", "none"}
                else pd.NA
            )

    # 3. Validate target column
    before_target_filter = len(cleaned)
    cleaned = cleaned[cleaned[TARGET_COLUMN].isin(CLASS_ORDER)].copy()
    invalid_targets_removed = before_target_filter - len(cleaned)

    # 4. Coerce numeric columns and enforce plausible bounds
    for col in NUMERIC_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        low, high = NUMERIC_BOUNDS[col]
        cleaned.loc[(cleaned[col] < low) | (cleaned[col] > high), col] = pd.NA

    missing_values_count = int(cleaned[FEATURE_COLUMNS].isna().sum().sum())
    cleaned = cleaned.reset_index(drop=True)

    summary = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "invalid_targets_removed": invalid_targets_removed,
        "final_rows": len(cleaned),
        "missing_values_count": missing_values_count,
    }
    return cleaned, summary


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def prepare_train_test_data(
    dataset_path: Path = DATASET_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> PreparedData:
    """Load, clean, encode target, and perform a stratified train/test split."""
    raw_df = load_raw_data(dataset_path=dataset_path)
    cleaned_df, cleaning_summary = clean_data(raw_df)

    # Exclude ID_COLUMN and TARGET_COLUMN
    X = cleaned_df[FEATURE_COLUMNS].copy()
    y_raw = cleaned_df[TARGET_COLUMN].copy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded,
    )

    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        label_encoder=label_encoder,
        cleaning_summary=cleaning_summary,
        cleaned_df=cleaned_df,
    )
