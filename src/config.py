"""Central configuration for the Student Performance Prediction System.

Defines project paths, feature schemas, class labels, model training
hyperparameters, and personalized recommendation rules.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Base directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EDA_OUTPUT_DIR = OUTPUTS_DIR / "eda"
EVAL_OUTPUT_DIR = OUTPUTS_DIR / "evaluation"

# File paths
DATASET_PATH = DATA_DIR / "student_performance.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_student_model.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.joblib"
COMPARISON_CSV_PATH = EVAL_OUTPUT_DIR / "model_comparison.csv"
COMPARISON_TXT_PATH = EVAL_OUTPUT_DIR / "model_comparison_report.txt"
CONFUSION_MATRICES_PATH = EVAL_OUTPUT_DIR / "confusion_matrices.png"

# Reproducibility and split settings
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.20"))
CV_FOLDS = int(os.getenv("CV_FOLDS", "5"))
DEFAULT_DATASET_ROWS = int(os.getenv("DATASET_ROWS", "1200"))

# Dataset schema
ID_COLUMN = "student_id"
TARGET_COLUMN = "performance_category"

NUMERIC_FEATURES: list[str] = [
    "attendance_percentage",
    "daily_study_hours",
    "previous_exam_marks",
    "assignment_completion",
    "math_score",
    "science_score",
    "english_score",
]

CATEGORICAL_FEATURES: list[str] = [
    "classroom_participation",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

SUBJECT_COLUMNS: list[str] = [
    "math_score",
    "science_score",
    "english_score",
]

CATEGORICAL_CHOICES: dict[str, list[str]] = {
    "classroom_participation": ["Low", "Medium", "High"],
}

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "attendance_percentage": (0.0, 100.0),
    "daily_study_hours": (0.0, 16.0),
    "previous_exam_marks": (0.0, 100.0),
    "assignment_completion": (0.0, 100.0),
    "math_score": (0.0, 100.0),
    "science_score": (0.0, 100.0),
    "english_score": (0.0, 100.0),
}

# Ordered performance category labels
CLASS_ORDER: list[str] = [
    "Needs Improvement",
    "Average Performance",
    "Good Performance",
]

# Personalized observation & recommendation rules
RECOMMENDATION_RULES: list[dict[str, Any]] = [
    {
        "feature": "attendance_percentage",
        "condition": lambda v: v < 75.0,
        "observation": "Attendance percentage ({val:.1f}%) is below the recommended 75% threshold.",
        "suggestion": "Prioritize attending at least 85% of classes; consistent attendance strongly improves retention.",
    },
    {
        "feature": "daily_study_hours",
        "condition": lambda v: v < 2.5,
        "observation": "Daily self-study time ({val:.1f} hrs/day) is relatively low.",
        "suggestion": "Establish a focused daily study routine of 3.0-4.0 hours using structured time blocks.",
    },
    {
        "feature": "previous_exam_marks",
        "condition": lambda v: v < 60.0,
        "observation": "Previous exam marks ({val:.1f}/100) indicate foundational topic gaps.",
        "suggestion": "Review prerequisite concepts from earlier units and schedule weekly revision checkpoints.",
    },
    {
        "feature": "assignment_completion",
        "condition": lambda v: v < 75.0,
        "observation": "Assignment completion ({val:.1f}%) shows gaps in regular coursework practice.",
        "suggestion": "Complete pending assignments on time and break larger tasks into daily milestones.",
    },
    {
        "feature": "classroom_participation",
        "condition": lambda v: str(v).strip().lower() == "low",
        "observation": "Classroom participation is Low, which can limit active engagement and feedback.",
        "suggestion": "Participate actively in class discussions, ask clarifying questions, and join peer study groups.",
    },
]

SUBJECT_ADVICE: dict[str, str] = {
    "math_score": "Math is your lowest-scoring subject ({score:.1f}/100). Dedicate extra daily time to step-by-step problem sets and timed practice.",
    "science_score": "Science is your lowest-scoring subject ({score:.1f}/100). Focus on core conceptual understanding, diagrams, and applied numericals.",
    "english_score": "English is your lowest-scoring subject ({score:.1f}/100). Practice structured writing, reading comprehension, and vocabulary exercises.",
}


def ensure_directories() -> None:
    """Create required project output and model directories if absent."""
    for directory in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, EDA_OUTPUT_DIR, EVAL_OUTPUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
