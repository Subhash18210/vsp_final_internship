# Week 3 — Supervised Prediction Comparison

## Project Overview & Folder Structure
This folder contains the Week 3 practical assignment (**Supervised Prediction Comparison**) comparing supervised regression and classification models using scikit-learn pipelines, validation splits, held-out evaluations, boundary tests, and visualizations.

- `walkthrough/walkthrough_supervised.py` — Separate walkthrough reproduction script demonstrating baseline classification (`load_iris`) and regression (`load_diabetes`, single BMI feature) using `Pipeline`, `StandardScaler`, `DummyRegressor`, `LinearRegression`, and `LogisticRegression`.
- `supervised_comparison.py` — Independent practical task comparing regression models on a 20-row synthetic numeric dataset and classification pipelines on the built-in `wine` dataset, plus boundary/regression tests in `run_tests()`.
- `regression_comparison.png` — Synthetic data scatter plot, fitted curves (`Dummy`, `Linear`, `Polynomial deg=2`), and 5-fold CV RMSE comparison.
- `classification_comparison.png` — Scaled classifier 5-fold Stratified CV accuracy bars and held-out confusion matrix for the selected `SVM (RBF, Scaled)` pipeline.
- `sample_output.txt` — Recorded terminal output from running both scripts.
- `Submission_Text.txt` — Ready-to-submit project title and work summary.

## Data Provenance & Dependencies
- **Data Provenance:**
  - **Regression:** Self-created synthetic numeric dataset of 20 rows (`hours_practiced` from `0.5` to `10.0` vs. simulated `exam_score = 28 + 11.5*hours - 0.48*hours^2 + Gaussian noise`, deterministic `default_rng(42)`).
  - **Classification:** Built-in scikit-learn `load_wine` dataset (178 samples, 13 chemical measurements, 3 cultivar classes).
  - **Walkthrough Baseline:** Built-in scikit-learn `load_iris` and `load_diabetes` datasets.
- **Dependencies:** Python 3.12+, `numpy`, `pandas`, `scikit-learn`, and `matplotlib`.

## Execution Instructions
1. Install dependencies (if not already installed):
   ```bash
   pip install numpy pandas scikit-learn matplotlib
   ```
2. Reproduce the baseline walkthrough:
   ```bash
   python week-03/walkthrough/walkthrough_supervised.py
   ```
3. Run the independent comparison, generate charts, and execute tests:
   ```bash
   python week-03/supervised_comparison.py
   ```

## Feature/Target Definitions & Why Outputs Differ
- **Regression (`hours_practiced` -> `exam_score`):**
  - **Features & Target:** 1 continuous input feature (`hours_practiced`) predicting 1 continuous numeric target (`exam_score`).
  - **Why output is numeric:** Regression estimates a quantity along a continuous real-valued scale where numerical differences and ordering are meaningful (e.g., `70.05` vs `38.33`).
- **Classification (`load_wine`, 13 chemical features -> cultivar `class_0`/`class_1`/`class_2`):**
  - **Features & Target:** 13 continuous chemical measurements (`alcohol`, `malic_acid`, ..., `proline`) predicting 1 discrete class label (`class_0`, `class_1`, `class_2`).
  - **Why output is a category:** Classification assigns an observation to one of a finite set of mutually exclusive groups; class indices (`0, 1, 2`) are identifiers, not magnitudes on a continuous measurement scale.

## Validation & Held-out Results
### 1. Synthetic Regression (15-row Dev 5-Fold CV -> 5-row Held-out)
- `Dummy (Mean)`: CV RMSE = `19.0148`, MAE = `17.0453`, R2 = `-10.3040`
- `Linear Regression`: CV RMSE = `3.9914`, MAE = `3.1486`, R2 = `0.3203`
- `Polynomial (deg=2)`: **CV RMSE = `2.6282`, MAE = `2.2060`, R2 = `0.8341`** *(Selected)*
- `Polynomial (deg=6, overfit check)`: CV RMSE = `5.2643`, MAE = `3.4988`, R2 = `0.8148`
- **Selected Model Held-out Performance (`n=5`):** `Polynomial (deg=2)` achieved **RMSE = `2.1354`, R2 = `0.9922`** (e.g., `hours=0.5 -> actual 34.30, pred 32.84`; `hours=4.5 -> actual 69.99, pred 70.05`).

### 2. Wine Classification (142-row Dev 5-Fold Stratified CV -> 36-row Held-out)
- `SVM (RBF, Scaled)`: **Mean CV Accuracy = `0.9862` (std `0.0189`)** *(Selected)*
- `Logistic Regression (Scaled)`: Mean CV Accuracy = `0.9791` (std `0.0310`)
- `KNN (k=5, Scaled)`: Mean CV Accuracy = `0.9507` (std `0.0394`)
- **Selected Model Held-out Performance (`n=36`):** `SVM (RBF, Scaled)` achieved **Accuracy = `0.9722` (35/36 correct)** — 12/12 `class_0`, 14/14 `class_1`, 9/10 `class_2` (1 `class_2` predicted as `class_1`).

## Key Observations & Limitations
1. **Importance of Scaling Inside Pipelines (Diagnostic Error/Observation):** Without `StandardScaler`, KNN 5-fold CV accuracy drops sharply from `0.9507` to `0.7047`, and `LogisticRegression(max_iter=200)` triggers a `ConvergenceWarning` with CV accuracy dropping to `0.9232`. This happens because `proline` spans ~278–1680 while `nonflavanoid_phenols` spans ~0.13–0.66, causing unscaled Euclidean distances and optimizer gradients to be dominated by large-magnitude features. Wrapping `StandardScaler` inside `Pipeline` prevents test leakage and resolves both issues.
2. **Bias-Variance Tradeoff in Regression:** `Polynomial (deg=2)` captures the diminishing-returns curvature better than `Linear Regression` (`2.63` vs `3.99` CV RMSE), whereas `Polynomial (deg=6)` increases CV RMSE (`5.26`) due to overfitting small folds.
3. **Dataset Limits & Deployment Disclaimer:** The synthetic regression set has only 20 noisily simulated points and the `wine` dataset contains only 178 samples across 3 classic Italian wine cultivars. **High validation/held-out scores on these small benchmark datasets do not imply equivalent performance on unrelated real-world deployments** (where domain shift, measurement noise, and unseen classes occur).

## Testing Evidence
All 6 assertions in `run_tests()` passed after the final edit:
- `PASS [Normal]`: `Polynomial (deg=2)` beats `DummyRegressor` and achieves `R2 > 0.90` on held-out examples.
- `PASS [Normal]`: All scaled `wine` classifiers reach `>= 95%` CV accuracy and outperform unscaled KNN (`0.7047`).
- `PASS [Boundary]`: Empty input `[]` raises `ValueError` cleanly via `safe_predict_score()`.
- `PASS [Boundary]`: Single-item (`5.0 -> 73.64`) and zero (`0.0 -> 27.12`) inputs predict cleanly.
- `PASS [Boundary]`: Negative input (`-2.5`) is rejected cleanly with `ValueError`.
- `PASS [Regression/Boundary]`: Duplicate rows added to training data fit cleanly and keep predictions deterministic.
