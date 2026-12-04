# AI-Powered Student Performance Prediction System

A modular, production-quality, command-line Machine Learning project in Python that predicts student academic performance categories (**Needs Improvement**, **Average Performance**, **Good Performance**) from attendance, study habits, coursework, classroom participation, and subject scores, and generates personalized observations and actionable improvement suggestions.

---

## 1. Project Overview

The **AI-Powered Student Performance Prediction System** is an end-to-end terminal-based Machine Learning pipeline designed for academic analytics and early student intervention. It automates dataset generation/loading, data cleaning (deduplication and missing-value imputation), Exploratory Data Analysis (EDA), multi-model training with Stratified K-Fold Cross-Validation, and interactive CLI predictions with rule-based diagnostic feedback.

---

## 2. Problem Statement

Educational institutions often identify struggling students only after final examinations, leaving little time for corrective academic support. Manual tracking across attendance, assignments, classroom engagement, and multiple subject scores is time-consuming and prone to oversight. There is a need for an automated, interpretable, command-line prediction system that classifies student performance early and provides targeted, subject-specific study recommendations.

---

## 3. Objectives

- Build a clean, modular Python CLI pipeline with zero external web/database dependencies.
- Demonstrate rigorous preprocessing: deduplication, missing-value imputation, feature scaling, and one-hot encoding inside a leak-free `ColumnTransformer` pipeline.
- Conduct Exploratory Data Analysis (EDA) to uncover relationships between study habits, subject scores, and academic performance categories.
- Train, cross-validate, and compare **Logistic Regression**, **Decision Tree**, and **Random Forest** classifiers using 5-Fold Stratified Cross-Validation.
- Persist the best-performing model pipeline and provide an interactive terminal predictor with personalized observations and subject-targeted advice.

---

## 4. Key Features

- **Reproducible Dataset Generator**: Creates a 1,200-row realistic dataset (`random_state=42`) with ~2.5% missing values and ~2% duplicate rows to actively validate preprocessing.
- **Automated Preprocessing Pipeline**: Handles deduplication, range validation, median/mode imputation, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`, and stratified 80/20 splitting.
- **Publication-Quality EDA**: Saves 5 high-resolution (300 DPI) visualizations to `outputs/eda/`, including a grouped subject-wise comparison (`math_score`, `science_score`, `english_score`).
- **Multi-Model Evaluation & Selection**: Compares Logistic Regression, Decision Tree, and Random Forest via 5-Fold Stratified CV and test-set metrics (Accuracy, Precision, Recall, Weighted F1) and saves confusion matrices and reports.
- **Interactive CLI Predictor**: Validates all 8 student inputs in the terminal, outputs predicted category probabilities, and identifies the lowest-scoring subject among Math, Science, and English for targeted study advice.

---

## 5. Technologies & Libraries Used

| Category | Tools / Libraries |
| :--- | :--- |
| **Language** | Python 3.10+ (verified on Python 3.15.0) |
| **Data Manipulation** | `pandas`, `numpy` |
| **Machine Learning** | `scikit-learn` (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `LabelEncoder`, `StratifiedKFold`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`) |
| **Visualization** | `matplotlib`, `seaborn` |
| **Model Persistence** | `joblib` |
| **Configuration** | `python-dotenv`, `argparse` |

---

## 6. Dataset Details & Provenance

### Dataset Schema (`data/student_performance.csv`)
The raw dataset contains **1,200 rows** and **10 columns** (`random_state=42`), including **24** exact duplicate rows and **248** missing feature cells (~2.5%) that are cleaned and imputed by `src/preprocess.py` (leaving **1,176** unique records for 80/20 stratified splitting: 940 train / 236 test).

| Column | Type | Range / Values | Role |
| :--- | :--- | :--- | :--- |
| `student_id` | String | `STU0001`–`STU1176` | Identifier (excluded from training; used for deduplication) |
| `attendance_percentage` | Float | `40.0`–`100.0` | Numeric modeling feature |
| `daily_study_hours` | Float | `0.5`–`8.0` | Numeric modeling feature |
| `previous_exam_marks` | Float | `25.0`–`100.0` | Numeric modeling feature |
| `assignment_completion` | Float | `20.0`–`100.0` | Numeric modeling feature |
| `classroom_participation` | Categorical | `Low`, `Medium`, `High` | Categorical modeling feature |
| `math_score` | Float | `0.0`–`100.0` | Numeric modeling feature |
| `science_score` | Float | `0.0`–`100.0` | Numeric modeling feature |
| `english_score` | Float | `0.0`–`100.0` | Numeric modeling feature |
| `performance_category` | Target | `Needs Improvement`, `Average Performance`, `Good Performance` | Target label |

### Target Class Definitions & Distribution (Cleaned: 1,176 Rows)
- **Needs Improvement**: Composite academic score `< 55.0` — **238** students (**20.2%**)
- **Average Performance**: Composite academic score `55.0–74.9` — **534** students (**45.4%**)
- **Good Performance**: Composite academic score `>= 75.0` — **404** students (**34.4%**)

### Provenance & Benchmark References
- **Synthetic Generator (`data/generate_dataset.py`)**: All records in `data/student_performance.csv` are synthetically generated using a deterministic NumPy generator (`random_state=42`) that models realistic correlations between attendance, study hours, coursework completion, participation, and subject scores. No real student PII is used.
- **Public Benchmark Inspiration & Licensing**: The feature design and evaluation methodology are inspired by standard open-access educational benchmarks:
  - **UCI Machine Learning Repository — Student Performance Dataset** (Cortez & Silva, 2008; CC BY 4.0 license) — widely used for academic grade and performance classification research.
  - **Kaggle — Students Performance in Exams Dataset** (public domain / CC0 educational benchmark) — standard reference for multi-subject (`Math`, `Reading/English`, `Science`) score analysis.

---

## 7. Installation & Execution Steps

1. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. *(Optional)* **Configure environment variables**:
   Copy `.env.example` to `.env` to customize `RANDOM_SEED`, `TEST_SIZE`, `CV_FOLDS`, or `DATASET_ROWS`.

4. **Run the pipeline**:
   ```bash
   # Regenerate dataset (optional; pre-generated CSV is already included)
   python data/generate_dataset.py --force

   # Run Exploratory Data Analysis (saves 5 PNGs to outputs/eda/)
   python main.py --eda

   # Train & evaluate models (saves artifacts to models/ and outputs/evaluation/)
   python main.py --train

   # Launch interactive CLI predictor
   python main.py --predict

   # Or run the interactive menu / full pipeline
   python main.py
   python main.py --all
   ```

---

## 8. Updated Model Evaluation Results & Sample Terminal Output

### Model Comparison (`outputs/evaluation/model_comparison.csv`)
Evaluated on a stratified 80/20 split (940 train / 236 test) with 5-Fold Stratified Cross-Validation:

| Model | CV Accuracy (Mean ± Std) | CV F1 (Weighted) | Test Accuracy | Test Precision | Test Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.8723 ± 0.0269` | `0.8720` | `0.8941` | `0.8943` | `0.8941` | **`0.8941`** |
| **Random Forest** | `0.8468 ± 0.0280` | `0.8465` | `0.8898` | `0.8923` | `0.8898` | `0.8900` |
| **Decision Tree** | `0.7734 ± 0.0349` | `0.7733` | `0.8051` | `0.8154` | `0.8051` | `0.8063` |

**Selected Best Model**: `Logistic Regression` (saved to `models/best_student_model.joblib` with metadata in `models/model_metadata.joblib`).

### Sample Interactive Terminal Output (`python -m src.predict`)
```text
====================================================================
AI-POWERED STUDENT PERFORMANCE PREDICTION — INTERACTIVE CLI
Active Model: Logistic Regression
====================================================================

Enter Student Details:
--------------------------------------------------------
  Attendance Percentage (0-100): 72
  Daily Study Hours (0-16): 2.0
  Previous Exam Marks (0-100): 58
  Assignment Completion Percentage (0-100): 70
  Classroom Participation (Low/Medium/High): Low
  Math Score (0-100): 52
  Science Score (0-100): 61
  English Score (0-100): 68

====================================================================
PREDICTED PERFORMANCE CATEGORY : AVERAGE PERFORMANCE
====================================================================
Class Probabilities:
  - Needs Improvement   :   7.7%  ##
  - Average Performance :  92.3%  ##################
  - Good Performance    :   0.0%  

Key Observations:
  * Attendance percentage (72.0%) is below the recommended 75% threshold.
  * Daily self-study time (2.0 hrs/day) is relatively low.
  * Previous exam marks (58.0/100) indicate foundational topic gaps.
  * Assignment completion (70.0%) shows gaps in regular coursework practice.
  * Classroom participation is Low, which can limit active engagement and feedback.
  * Lowest subject score is Math (52.0/100) compared to Math (52.0), Science (61.0), and English (68.0).

Personalized Suggestions:
  1. Prioritize attending at least 85% of classes; consistent attendance strongly improves retention.
  2. Establish a focused daily study routine of 3.0-4.0 hours using structured time blocks.
  3. Review prerequisite concepts from earlier units and schedule weekly revision checkpoints.
  4. Complete pending assignments on time and break larger tasks into daily milestones.
  5. Participate actively in class discussions, ask clarifying questions, and join peer study groups.
  6. Math is your lowest-scoring subject (52.0/100). Dedicate extra daily time to step-by-step problem sets and timed practice.
====================================================================
```

---

## 9. Screenshots & Visual Gallery

### Exploratory Data Analysis (`outputs/eda/`)
- **Performance Category Distribution**  
  ![Performance Category Distribution](outputs/eda/01_performance_category_distribution.png)
- **Numeric Feature Distributions**  
  ![Numeric Feature Distributions](outputs/eda/02_numeric_distributions.png)
- **Feature Correlation Matrix**  
  ![Feature Correlation Matrix](outputs/eda/03_correlation_heatmap.png)
- **Grouped Subject-Wise Score Comparison Across Categories**  
  ![Subject Scores by Performance Category](outputs/eda/04_subject_scores_by_category.png)
- **Classroom Participation & Attendance vs. Performance Category**  
  ![Participation and Attendance](outputs/eda/05_participation_and_attendance.png)

### Model Evaluation (`outputs/evaluation/`)
- **Side-by-Side Confusion Matrices**  
  ![Model Confusion Matrices](outputs/evaluation/confusion_matrices.png)

### Terminal Execution Screenshots (Submission Placeholders)
> Replace or add captured terminal screenshots below for academic submission:
> - `[Placeholder] Terminal Screenshot 1: python main.py --eda`
> - `[Placeholder] Terminal Screenshot 2: python main.py --train`
> - `[Placeholder] Terminal Screenshot 3: python main.py --predict`
