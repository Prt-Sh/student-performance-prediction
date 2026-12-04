"""Model training, cross-validation, evaluation, and artifact persistence."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BEST_MODEL_PATH,
    CLASS_ORDER,
    COMPARISON_CSV_PATH,
    COMPARISON_TXT_PATH,
    CONFUSION_MATRICES_PATH,
    CV_FOLDS,
    DATASET_PATH,
    EVAL_OUTPUT_DIR,
    FEATURE_COLUMNS,
    LABEL_ENCODER_PATH,
    MODEL_METADATA_PATH,
    RANDOM_SEED,
    ensure_directories,
)
from src.preprocess import build_preprocessor, prepare_train_test_data


def _get_candidate_models() -> dict[str, Any]:
    """Return the dictionary of candidate classifiers to train and compare."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_SEED,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=5,
            random_state=RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }


def _slugify(name: str) -> str:
    """Convert a model display name into a filesystem-safe lowercase slug."""
    return name.lower().replace(" ", "_")


def _save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: list[str],
    model_name: str,
    output_path: Path,
) -> None:
    """Save an annotated confusion matrix heatmap for a single model."""
    short_labels = [lbl.replace(" ", "\n") for lbl in labels]
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        linewidths=0.5,
        cbar=False,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("True Category")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_combined_confusion_matrices(
    cms: dict[str, np.ndarray],
    labels: list[str],
    output_path: Path,
) -> None:
    """Save side-by-side confusion matrices for all evaluated models."""
    short_labels = [lbl.replace(" ", "\n") for lbl in labels]
    fig, axes = plt.subplots(1, len(cms), figsize=(6.0 * len(cms), 5.0))
    if len(cms) == 1:
        axes = [axes]

    for ax, (model_name, cm) in zip(axes, cms.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=short_labels,
            yticklabels=short_labels,
            linewidths=0.5,
            cbar=False,
            ax=ax,
        )
        ax.set_title(model_name, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle(
        "Model Confusion Matrices Comparison",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    """Train candidate models with Stratified K-Fold CV, evaluate on test set,
    save comparison reports/plots, and persist the best model pipeline.
    """
    ensure_directories()
    data = prepare_train_test_data(dataset_path=dataset_path)

    X_train, X_test = data.X_train, data.X_test
    y_train, y_test = data.y_train, data.y_test
    le = data.label_encoder

    ordered_labels = [lbl for lbl in CLASS_ORDER if lbl in le.classes_]
    ordered_indices = le.transform(ordered_labels)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    candidates = _get_candidate_models()

    results_rows: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    classification_reports: dict[str, str] = {}

    print("\n" + "=" * 76)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 76)
    print(
        f"Cleaned Rows: {data.cleaning_summary['final_rows']} "
        f"(Duplicates removed: {data.cleaning_summary['duplicates_removed']}, "
        f"Missing cells imputed: {data.cleaning_summary['missing_values_count']})"
    )
    print(
        f"Training samples: {len(X_train)} | Test samples: {len(X_test)} | "
        f"CV folds: {CV_FOLDS}"
    )

    for model_name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clone(estimator)),
            ]
        )

        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_weighted": "f1_weighted"},
            n_jobs=-1,
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        test_acc = accuracy_score(y_test, y_pred)
        test_prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        test_rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        test_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        cv_acc_mean = float(np.mean(cv_scores["test_accuracy"]))
        cv_acc_std = float(np.std(cv_scores["test_accuracy"]))
        cv_f1_mean = float(np.mean(cv_scores["test_f1_weighted"]))

        cm = confusion_matrix(y_test, y_pred, labels=ordered_indices)
        cm_path = EVAL_OUTPUT_DIR / f"confusion_matrix_{_slugify(model_name)}.png"
        _save_confusion_matrix_plot(cm, ordered_labels, model_name, cm_path)

        cls_report = classification_report(
            y_test,
            y_pred,
            labels=ordered_indices,
            target_names=ordered_labels,
            digits=4,
            zero_division=0,
        )

        trained_pipelines[model_name] = pipeline
        confusion_matrices[model_name] = cm
        classification_reports[model_name] = cls_report

        results_rows.append(
            {
                "Model": model_name,
                "CV_Accuracy_Mean": round(cv_acc_mean, 4),
                "CV_Accuracy_Std": round(cv_acc_std, 4),
                "CV_F1_Weighted": round(cv_f1_mean, 4),
                "Test_Accuracy": round(float(test_acc), 4),
                "Test_Precision": round(float(test_prec), 4),
                "Test_Recall": round(float(test_rec), 4),
                "Test_F1": round(float(test_f1), 4),
            }
        )

    _save_combined_confusion_matrices(
        confusion_matrices,
        ordered_labels,
        CONFUSION_MATRICES_PATH,
    )

    comparison_df = (
        pd.DataFrame(results_rows)
        .sort_values(by=["Test_F1", "CV_Accuracy_Mean"], ascending=False)
        .reset_index(drop=True)
    )

    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)

    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["Model"])
    best_pipeline = trained_pipelines[best_model_name]

    # Persist artifacts
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    metadata = {
        "best_model_name": best_model_name,
        "metrics": best_row.to_dict(),
        "feature_columns": FEATURE_COLUMNS,
        "classes": list(le.classes_),
        "ordered_classes": ordered_labels,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }
    joblib.dump(metadata, MODEL_METADATA_PATH)

    # Build and save text evaluation report
    report_lines = [
        "STUDENT PERFORMANCE PREDICTION — MODEL EVALUATION REPORT",
        "=" * 76,
        f"Generated (UTC) : {metadata['trained_at_utc']}",
        f"Dataset Rows    : {data.cleaning_summary['final_rows']} "
        f"(Train: {len(X_train)}, Test: {len(X_test)})",
        f"CV Strategy     : {CV_FOLDS}-Fold Stratified Cross-Validation",
        f"Target Classes  : {', '.join(ordered_labels)}",
        "",
        "MODEL COMPARISON TABLE",
        "-" * 76,
        comparison_df.to_string(index=False),
        "",
        f"SELECTED BEST MODEL: {best_model_name} "
        f"(Test F1 = {best_row['Test_F1']:.4f}, Test Accuracy = {best_row['Test_Accuracy']:.4f})",
        "",
        "DETAILED CLASSIFICATION REPORTS (TEST SET)",
        "-" * 76,
    ]
    for model_name in comparison_df["Model"]:
        report_lines.append(f"\n[{model_name}]")
        report_lines.append(classification_reports[model_name])

    report_text = "\n".join(report_lines)
    COMPARISON_TXT_PATH.write_text(report_text, encoding="utf-8")

    # Print summary to terminal
    print("\nModel Comparison (sorted by Test F1):")
    print(comparison_df.to_string(index=False))
    print(f"\nBest Model Selected : {best_model_name}")
    print(f"Saved Pipeline      : {BEST_MODEL_PATH}")
    print(f"Saved Label Encoder : {LABEL_ENCODER_PATH}")
    print(f"Saved Metadata      : {MODEL_METADATA_PATH}")
    print(f"Saved Comparison    : {COMPARISON_CSV_PATH}")
    print(f"Saved Text Report   : {COMPARISON_TXT_PATH}")
    print(f"Saved Plots         : {EVAL_OUTPUT_DIR}")
    print("=" * 76 + "\n")

    return {
        "comparison_df": comparison_df,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "metadata": metadata,
    }


if __name__ == "__main__":
    train_and_evaluate()
