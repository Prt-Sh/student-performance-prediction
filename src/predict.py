"""Interactive CLI application for live student performance predictions,
observations, and personalized improvement suggestions.
"""

from __future__ import annotations

from typing import Any

import joblib
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    CATEGORICAL_CHOICES,
    CLASS_ORDER,
    FEATURE_COLUMNS,
    LABEL_ENCODER_PATH,
    MODEL_METADATA_PATH,
    NUMERIC_BOUNDS,
    RECOMMENDATION_RULES,
    SUBJECT_ADVICE,
    SUBJECT_COLUMNS,
)

# Exact ordered prompt definitions matching submission guidelines
INPUT_SPEC: list[tuple[str, str, str]] = [
    ("attendance_percentage", "Attendance Percentage (0-100)", "numeric"),
    ("daily_study_hours", "Daily Study Hours (0-16)", "numeric"),
    ("previous_exam_marks", "Previous Exam Marks (0-100)", "numeric"),
    ("assignment_completion", "Assignment Completion Percentage (0-100)", "numeric"),
    ("classroom_participation", "Classroom Participation", "categorical"),
    ("math_score", "Math Score (0-100)", "numeric"),
    ("science_score", "Science Score (0-100)", "numeric"),
    ("english_score", "English Score (0-100)", "numeric"),
]


def load_model_artifacts() -> tuple[Any, Any, dict[str, Any]]:
    """Load the saved best model pipeline, label encoder, and metadata."""
    if not BEST_MODEL_PATH.exists() or not LABEL_ENCODER_PATH.exists():
        raise FileNotFoundError(
            "Trained model artifacts not found. Please run training first:\n"
            "  python main.py --train"
        )

    pipeline = joblib.load(BEST_MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    metadata = joblib.load(MODEL_METADATA_PATH) if MODEL_METADATA_PATH.exists() else {}
    return pipeline, label_encoder, metadata


def generate_observations_and_suggestions(
    student_data: dict[str, Any],
    predicted_category: str,
) -> tuple[list[str], list[str]]:
    """Evaluate student indicators against domain rules and subject scores to
    produce key observations and personalized recommendations.
    """
    observations: list[str] = []
    suggestions: list[str] = []

    for rule in RECOMMENDATION_RULES:
        feat = rule["feature"]
        val = student_data[feat]
        if rule["condition"](val):
            observations.append(rule["observation"].format(val=val))
            suggestions.append(rule["suggestion"])

    # Positive reinforcement when key metrics are strong
    if student_data["attendance_percentage"] >= 85.0:
        observations.append(
            f"Strong attendance ({student_data['attendance_percentage']:.1f}%) supports consistent learning."
        )
    if student_data["daily_study_hours"] >= 4.0:
        observations.append(
            f"Dedicated daily study routine ({student_data['daily_study_hours']:.1f} hrs/day)."
        )
    if student_data["assignment_completion"] >= 85.0:
        observations.append(
            f"High assignment completion ({student_data['assignment_completion']:.1f}%)."
        )
    if str(student_data["classroom_participation"]).strip().lower() == "high":
        observations.append("Active classroom participation strengthens conceptual clarity.")

    # Identify lowest-scoring subject among Math, Science, and English
    subject_scores = {subj: float(student_data[subj]) for subj in SUBJECT_COLUMNS}
    lowest_subject = min(subject_scores, key=subject_scores.get)
    lowest_score = subject_scores[lowest_subject]
    subject_label = lowest_subject.replace("_score", "").title()

    observations.append(
        f"Lowest subject score is {subject_label} ({lowest_score:.1f}/100) compared to "
        f"Math ({subject_scores['math_score']:.1f}), Science ({subject_scores['science_score']:.1f}), "
        f"and English ({subject_scores['english_score']:.1f})."
    )
    if lowest_score < 85.0 or predicted_category != "Good Performance":
        suggestions.append(SUBJECT_ADVICE[lowest_subject].format(score=lowest_score))

    if not suggestions:
        suggestions.append(
            "Maintain your balanced study schedule and challenge yourself with advanced practice problems across all subjects."
        )

    return observations, suggestions


def predict_single(
    student_data: dict[str, Any],
    pipeline: Any | None = None,
    label_encoder: Any | None = None,
) -> dict[str, Any]:
    """Run prediction, probability estimation, and feedback generation for one student."""
    if pipeline is None or label_encoder is None:
        pipeline, label_encoder, _ = load_model_artifacts()

    input_df = pd.DataFrame([{col: student_data[col] for col in FEATURE_COLUMNS}])
    pred_encoded = pipeline.predict(input_df)[0]
    predicted_category = str(label_encoder.inverse_transform([pred_encoded])[0])

    probabilities: dict[str, float] = {}
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        raw_probs = {
            str(cls): float(prob)
            for cls, prob in zip(label_encoder.classes_, probs)
        }
        probabilities = {cls: raw_probs.get(cls, 0.0) for cls in CLASS_ORDER}

    observations, suggestions = generate_observations_and_suggestions(
        student_data, predicted_category
    )

    return {
        "predicted_category": predicted_category,
        "probabilities": probabilities,
        "observations": observations,
        "suggestions": suggestions,
    }


def _prompt_numeric(feature: str, prompt_label: str) -> float:
    """Prompt the user for a validated numeric feature within configured bounds."""
    low, high = NUMERIC_BOUNDS[feature]
    while True:
        raw = input(f"  {prompt_label}: ").strip()
        try:
            val = float(raw)
        except ValueError:
            print("    Invalid input. Please enter a numeric value.")
            continue

        if low <= val <= high:
            return val
        print(f"    Value out of range. Please enter a value between {low:g} and {high:g}.")


def _prompt_categorical(feature: str, prompt_label: str) -> str:
    """Prompt the user for a validated categorical feature (case-insensitive)."""
    choices = CATEGORICAL_CHOICES[feature]
    lookup = {c.lower(): c for c in choices}
    choices_str = "/".join(choices)

    while True:
        raw = input(f"  {prompt_label} ({choices_str}): ").strip().lower()
        if raw in lookup:
            return lookup[raw]
        print(f"    Invalid choice. Please enter one of: {', '.join(choices)}.")


def _collect_student_input() -> dict[str, Any]:
    """Collect all 8 required student features interactively from the terminal."""
    print("\nEnter Student Details:")
    print("-" * 56)
    record: dict[str, Any] = {}
    for feat, prompt_label, kind in INPUT_SPEC:
        if kind == "numeric":
            record[feat] = _prompt_numeric(feat, prompt_label)
        else:
            record[feat] = _prompt_categorical(feat, prompt_label)
    return record


def _print_prediction_report(result: dict[str, Any]) -> None:
    """Display the formatted prediction, probabilities, observations, and suggestions."""
    category = result["predicted_category"]
    probs = result["probabilities"]

    print("\n" + "=" * 68)
    print(f"PREDICTED PERFORMANCE CATEGORY : {category.upper()}")
    print("=" * 68)

    if probs:
        print("Class Probabilities:")
        for cls in CLASS_ORDER:
            pct = probs.get(cls, 0.0) * 100
            bar = "#" * int(round(pct / 5))
            print(f"  - {cls:<20}: {pct:5.1f}%  {bar}")

    print("\nKey Observations:")
    for obs in result["observations"]:
        print(f"  * {obs}")

    print("\nPersonalized Suggestions:")
    for idx, sug in enumerate(result["suggestions"], start=1):
        print(f"  {idx}. {sug}")
    print("=" * 68 + "\n")


def run_interactive_cli() -> None:
    """Launch the interactive terminal loop for live student predictions."""
    try:
        pipeline, label_encoder, metadata = load_model_artifacts()
    except FileNotFoundError as exc:
        print(f"\n[Error] {exc}\n")
        return

    model_name = metadata.get("best_model_name", "Saved Classifier")
    print("\n" + "=" * 68)
    print("AI-POWERED STUDENT PERFORMANCE PREDICTION — INTERACTIVE CLI")
    print(f"Active Model: {model_name}")
    print("=" * 68)

    while True:
        student_data = _collect_student_input()
        result = predict_single(
            student_data, pipeline=pipeline, label_encoder=label_encoder
        )
        _print_prediction_report(result)

        again = input("Predict another student? (y/n): ").strip().lower()
        if again not in {"y", "yes"}:
            print("Exiting prediction mode.\n")
            break


if __name__ == "__main__":
    run_interactive_cli()
