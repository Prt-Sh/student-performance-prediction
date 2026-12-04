"""Unified CLI entry point for the AI-Powered Student Performance Prediction System.

Supports both command-line flags (--eda, --train, --predict, --all) and an
interactive terminal menu when invoked without arguments.
"""

from __future__ import annotations

import argparse
import sys

from data.generate_dataset import ensure_dataset
from src.config import DATASET_PATH, ensure_directories
from src.eda import run_eda
from src.predict import run_interactive_cli
from src.train import train_and_evaluate


def _run_all() -> None:
    """Execute the full pipeline: dataset check, EDA, training, and interactive CLI."""
    ensure_directories()
    ensure_dataset(output_path=DATASET_PATH)
    run_eda(dataset_path=DATASET_PATH)
    train_and_evaluate(dataset_path=DATASET_PATH)
    run_interactive_cli()


def _interactive_menu() -> None:
    """Display an interactive terminal menu when no CLI flags are provided."""
    ensure_directories()
    while True:
        print("\n" + "=" * 60)
        print("  AI-POWERED STUDENT PERFORMANCE PREDICTION SYSTEM")
        print("=" * 60)
        print("  1. Generate / Verify Dataset")
        print("  2. Run Exploratory Data Analysis (EDA)")
        print("  3. Train & Evaluate Models (LR, DT, RF + CV)")
        print("  4. Launch Interactive Prediction CLI")
        print("  5. Run Full Pipeline (EDA -> Train -> Predict)")
        print("  0. Exit")
        print("-" * 60)

        choice = input("Select an option [0-5]: ").strip()
        if choice == "1":
            path = ensure_dataset(output_path=DATASET_PATH)
            print(f"[Dataset] Verified at: {path}")
        elif choice == "2":
            run_eda(dataset_path=DATASET_PATH)
        elif choice == "3":
            train_and_evaluate(dataset_path=DATASET_PATH)
        elif choice == "4":
            run_interactive_cli()
        elif choice == "5":
            _run_all()
        elif choice == "0":
            print("Goodbye!")
            break
        else:
            print("Invalid selection. Please choose a number between 0 and 5.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags."""
    parser = argparse.ArgumentParser(
        description="AI-Powered Student Performance Prediction System (CLI)"
    )
    parser.add_argument(
        "--eda",
        action="store_true",
        help="Run Exploratory Data Analysis and save plots to outputs/eda/.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train & evaluate Logistic Regression, Decision Tree, and Random Forest.",
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Launch the interactive CLI for live student predictions.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run EDA, model training, and then launch the interactive prediction CLI.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.all:
        _run_all()
        return

    if not (args.eda or args.train or args.predict):
        _interactive_menu()
        return

    ensure_directories()
    ensure_dataset(output_path=DATASET_PATH)

    if args.eda:
        run_eda(dataset_path=DATASET_PATH)
    if args.train:
        train_and_evaluate(dataset_path=DATASET_PATH)
    if args.predict:
        run_interactive_cli()


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting.")
        sys.exit(0)
