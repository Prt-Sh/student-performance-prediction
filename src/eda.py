"""Exploratory Data Analysis (EDA) module.

Generates high-resolution (300 DPI) visualizations in `outputs/eda/` and prints
dataset summary statistics to the terminal.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    CLASS_ORDER,
    DATASET_PATH,
    EDA_OUTPUT_DIR,
    NUMERIC_FEATURES,
    SUBJECT_COLUMNS,
    TARGET_COLUMN,
    ensure_directories,
)
from src.preprocess import clean_data, load_raw_data

CATEGORY_PALETTE = {
    "Needs Improvement": "#d95f5f",
    "Average Performance": "#e8a838",
    "Good Performance": "#4caf7d",
}


def _configure_style() -> None:
    """Apply consistent, publication-ready Matplotlib/Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook", palette="muted")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def _plot_category_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot counts and percentages for the three performance_category classes."""
    order = [c for c in CLASS_ORDER if c in df[TARGET_COLUMN].unique()]
    counts = df[TARGET_COLUMN].value_counts().reindex(order, fill_value=0)
    total = len(df)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[CATEGORY_PALETTE[c] for c in order],
        edgecolor="black",
        alpha=0.9,
    )
    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100 if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.012,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_title("Student Performance Category Distribution")
    ax.set_xlabel("Performance Category")
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, counts.max() * 1.18)

    fig.tight_layout()
    out_path = out_dir / "01_performance_category_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_numeric_distributions(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot histograms with KDE curves for all 7 numeric modeling features."""
    n_cols = 3
    n_rows = (len(NUMERIC_FEATURES) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes_flat = axes.flatten()

    for idx, col in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[idx]
        sns.histplot(df[col].dropna(), bins=20, kde=True, color="#5b8db8", ax=ax)
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    for idx in range(len(NUMERIC_FEATURES), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Numeric Feature Distributions", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = out_dir / "02_numeric_distributions.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot correlation heatmap across all numeric academic indicators."""
    corr = df[NUMERIC_FEATURES].corr()

    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Numeric Feature Correlation Matrix")
    fig.tight_layout()
    out_path = out_dir / "03_correlation_heatmap.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_subject_scores_by_category(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot grouped comparison of math, science, and english scores across categories."""
    order = [c for c in CLASS_ORDER if c in df[TARGET_COLUMN].unique()]
    melted = df.melt(
        id_vars=[TARGET_COLUMN],
        value_vars=SUBJECT_COLUMNS,
        var_name="Subject",
        value_name="Score",
    )
    melted["Subject"] = melted["Subject"].str.replace("_score", "", regex=False).str.title()

    fig, ax = plt.subplots(figsize=(10.5, 6))
    sns.boxplot(
        data=melted,
        x="Subject",
        y="Score",
        hue=TARGET_COLUMN,
        hue_order=order,
        palette=CATEGORY_PALETTE,
        ax=ax,
    )
    ax.set_title("Grouped Subject-Wise Score Comparison Across Performance Categories")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Score (0-100)")
    ax.legend(title="Performance Category", loc="lower right")

    fig.tight_layout()
    out_path = out_dir / "04_subject_scores_by_category.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_participation_and_study_habits(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot classroom participation breakdown and attendance/study habits by category."""
    order = [c for c in CLASS_ORDER if c in df[TARGET_COLUMN].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Stacked percentage bar chart for classroom_participation
    ctab = pd.crosstab(df["classroom_participation"], df[TARGET_COLUMN], normalize="index") * 100
    ctab = ctab.reindex(index=["Low", "Medium", "High"], columns=order, fill_value=0)
    ctab.plot(
        kind="bar",
        stacked=True,
        color=[CATEGORY_PALETTE[c] for c in order],
        edgecolor="black",
        alpha=0.9,
        ax=axes[0],
    )
    axes[0].set_title("Classroom Participation vs. Performance Category")
    axes[0].set_xlabel("Classroom Participation")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="Performance Category", loc="upper right", fontsize=8.5)

    # Right: Attendance percentage by performance_category
    sns.boxplot(
        data=df,
        x=TARGET_COLUMN,
        y="attendance_percentage",
        hue=TARGET_COLUMN,
        order=order,
        palette=CATEGORY_PALETTE,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Attendance Percentage by Performance Category")
    axes[1].set_xlabel("Performance Category")
    axes[1].set_ylabel("Attendance Percentage (%)")

    fig.tight_layout()
    out_path = out_dir / "05_participation_and_attendance.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_eda(dataset_path: Path = DATASET_PATH, output_dir: Path = EDA_OUTPUT_DIR) -> list[Path]:
    """Run full Exploratory Data Analysis and save all charts to `output_dir`."""
    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()

    raw_df = load_raw_data(dataset_path=dataset_path)
    df, summary = clean_data(raw_df)

    print("\n" + "=" * 68)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 68)
    print(f"Raw rows loaded       : {summary['initial_rows']}")
    print(f"Duplicates removed    : {summary['duplicates_removed']}")
    print(f"Cleaned rows          : {summary['final_rows']} x {df.shape[1]} columns")
    print(f"Missing feature cells : {summary['missing_values_count']} (handled via imputation)")
    print("\nPerformance Category Distribution:")
    for cls in CLASS_ORDER:
        cnt = int((df[TARGET_COLUMN] == cls).sum())
        pct = (cnt / len(df)) * 100 if len(df) else 0.0
        print(f"  - {cls:<20}: {cnt:>4} ({pct:5.1f}%)")

    print("\nMean Subject Scores by Performance Category:")
    subject_means = df.groupby(TARGET_COLUMN)[SUBJECT_COLUMNS].mean().reindex(CLASS_ORDER)
    print(subject_means.round(2).to_string())

    saved_paths = [
        _plot_category_distribution(df, output_dir),
        _plot_numeric_distributions(df, output_dir),
        _plot_correlation_heatmap(df, output_dir),
        _plot_subject_scores_by_category(df, output_dir),
        _plot_participation_and_study_habits(df, output_dir),
    ]

    print(f"\nSaved {len(saved_paths)} high-resolution (300 DPI) EDA plots to: {output_dir}")
    for path in saved_paths:
        print(f"  -> {path.name}")
    print("=" * 68 + "\n")
    return saved_paths


if __name__ == "__main__":
    run_eda()
