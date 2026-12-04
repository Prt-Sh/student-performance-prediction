"""Realistic synthetic dataset generator for Student Performance Prediction.

Generates a reproducible CSV dataset (1,200 rows, random_state=42) with
student academic, behavioral, and subject-level indicators, including a small
realistic fraction (~2.5%) of missing values and ~2% duplicate rows so the
preprocessing pipeline actively demonstrates imputation and deduplication.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running directly as `python data/generate_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATASET_PATH,
    DEFAULT_DATASET_ROWS,
    FEATURE_COLUMNS,
    RANDOM_SEED,
    ensure_directories,
)


def _score_to_performance_category(score: float) -> str:
    """Map a composite academic score (0-100) to a performance category."""
    if score < 55.0:
        return "Needs Improvement"
    if score < 75.0:
        return "Average Performance"
    return "Good Performance"


def generate_student_dataset(
    n_rows: int = DEFAULT_DATASET_ROWS,
    seed: int = RANDOM_SEED,
    missing_rate: float = 0.025,
    duplicate_rate: float = 0.02,
) -> pd.DataFrame:
    """Generate a realistic student performance dataset with exact schema.

    Args:
        n_rows: Total number of rows in the output CSV (default: 1200).
        seed: Random seed for reproducibility (default: 42).
        missing_rate: Fraction of feature cells set to NaN (~2.5%).
        duplicate_rate: Fraction of rows that are duplicates (~2.0%).

    Returns:
        A pandas DataFrame with 10 exact columns matching project guidelines.
    """
    rng = np.random.default_rng(seed)

    n_duplicates = max(1, int(round(n_rows * duplicate_rate)))
    n_unique = n_rows - n_duplicates

    # Latent academic engagement factor creates realistic correlations
    engagement = rng.normal(loc=0.0, scale=1.0, size=n_unique)

    attendance_percentage = np.clip(
        76.0 + 11.5 * engagement + rng.normal(0.0, 8.0, size=n_unique),
        40.0,
        100.0,
    ).round(1)

    daily_study_hours = np.clip(
        3.6 + 1.45 * engagement + rng.normal(0.0, 1.0, size=n_unique),
        0.5,
        8.0,
    ).round(1)

    previous_exam_marks = np.clip(
        64.0 + 12.5 * engagement + rng.normal(0.0, 10.0, size=n_unique),
        25.0,
        100.0,
    ).round(1)

    assignment_completion = np.clip(
        72.0 + 13.0 * engagement + rng.normal(0.0, 10.0, size=n_unique),
        20.0,
        100.0,
    ).round(1)

    participation_latent = engagement + rng.normal(0.0, 0.95, size=n_unique)
    classroom_participation = np.where(
        participation_latent < -0.55,
        "Low",
        np.where(participation_latent < 0.60, "Medium", "High"),
    )

    math_score = np.clip(
        63.0 + 13.5 * engagement + rng.normal(0.0, 11.0, size=n_unique),
        0.0,
        100.0,
    ).round(1)

    science_score = np.clip(
        64.0 + 12.5 * engagement + rng.normal(0.0, 10.5, size=n_unique),
        0.0,
        100.0,
    ).round(1)

    english_score = np.clip(
        66.0 + 11.0 * engagement + rng.normal(0.0, 10.0, size=n_unique),
        0.0,
        100.0,
    ).round(1)

    participation_bonus = np.where(
        classroom_participation == "High",
        4.0,
        np.where(classroom_participation == "Medium", 1.5, -2.5),
    )
    study_effect = 4.2 * np.log1p(daily_study_hours)

    composite_score = (
        0.16 * attendance_percentage
        + 0.18 * previous_exam_marks
        + 0.14 * assignment_completion
        + 0.16 * math_score
        + 0.15 * science_score
        + 0.13 * english_score
        + study_effect
        + participation_bonus
        + rng.normal(0.0, 3.0, size=n_unique)
    )

    performance_category = [
        _score_to_performance_category(float(s)) for s in composite_score
    ]

    student_ids = [f"STU{idx:04d}" for idx in range(1, n_unique + 1)]

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "attendance_percentage": attendance_percentage,
            "daily_study_hours": daily_study_hours,
            "previous_exam_marks": previous_exam_marks,
            "assignment_completion": assignment_completion,
            "classroom_participation": classroom_participation,
            "math_score": math_score,
            "science_score": science_score,
            "english_score": english_score,
            "performance_category": performance_category,
        }
    )

    # Inject a small realistic fraction (~2.5%) of missing values in feature columns
    if missing_rate > 0:
        for col in FEATURE_COLUMNS:
            mask = rng.random(n_unique) < missing_rate
            df.loc[mask, col] = np.nan

    # Append realistic duplicate rows to reach n_rows total
    if n_duplicates > 0:
        dup_indices = rng.choice(n_unique, size=n_duplicates, replace=False)
        dup_rows = df.iloc[dup_indices].copy()
        df = pd.concat([df, dup_rows], ignore_index=True)

    return df


def ensure_dataset(
    output_path: Path = DATASET_PATH,
    n_rows: int = DEFAULT_DATASET_ROWS,
    seed: int = RANDOM_SEED,
    force: bool = False,
) -> Path:
    """Ensure the CSV dataset exists at `output_path`, generating it if needed."""
    ensure_directories()
    if output_path.exists() and not force:
        return output_path

    df = generate_student_dataset(n_rows=n_rows, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[Dataset] Generated {len(df):,} student records at: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a realistic student performance CSV dataset."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_DATASET_ROWS,
        help=f"Number of rows to generate (default: {DEFAULT_DATASET_ROWS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing dataset if it already exists.",
    )
    args = parser.parse_args()

    path = ensure_dataset(
        output_path=DATASET_PATH,
        n_rows=args.rows,
        seed=args.seed,
        force=args.force,
    )
    df = pd.read_csv(path)
    print(f"[Dataset] Ready: {path} ({df.shape[0]} rows, {df.shape[1]} columns)")
    print(f"[Dataset] Total missing feature cells: {int(df[FEATURE_COLUMNS].isna().sum().sum())}")
    print(f"[Dataset] Exact duplicate rows: {int(df.duplicated().sum())}")
    print("[Dataset] Class distribution:")
    print(df["performance_category"].value_counts().to_string())


if __name__ == "__main__":
    main()
