# Week 4 — Evaluation and Decision Tree

## Project Overview & Folder Structure
This folder contains the Week 4 Mini-Lab assignment (**Evaluation and Decision Tree**) covering stratified splitting, shallow vs. unrestricted decision trees, development-fold grid search (`max_depth` and `min_samples_leaf`), held-out evaluation with confusion matrix and error analysis, separate numeric regression metrics, and boundary/regression tests.

- `walkthrough/walkthrough_tree_eval.py` — Separate walkthrough reproduction script demonstrating baseline `DecisionTreeClassifier` depth comparison (`1, 3, None`), confusion matrix, and classification report on `load_iris`, plus MAE/RMSE/R2 on a 5-point numeric sample.
- `decision_tree_eval.py` — Independent practical task on `load_wine` comparing depths `1, 3, 5, None`, running a 9-configuration `GridSearchCV` (`max_depth in [1, 3, 5]`, `min_samples_leaf in [1, 3, 5]`), evaluating the selected tree on the locked held-out test set, computing manual vs. scikit-learn regression metrics on an 8-point numeric example, and running `run_tests()`.
- `tree_depth_grid.png` — Two-panel visualization of Train vs. Development CV Macro-F1 across depths (`1, 3, 5, None`) and the `max_depth x min_samples_leaf` grid heatmap.
- `heldout_confusion_matrix.png` — Annotated held-out confusion matrix for the selected `DecisionTreeClassifier`.
- `sample_output.txt` — Recorded terminal output from both scripts.
- `Submission_Text.txt` — Ready-to-submit project title and work summary.

## Data Provenance & Dependencies
- **Data Provenance:**
  - **Classification:** Built-in scikit-learn `load_wine` dataset (178 samples, 13 chemical features, 3 cultivar classes: `class_0`, `class_1`, `class_2`).
  - **Numeric Regression Example:** Self-created synthetic 8-pair numeric arrays (`y_true` and `y_pred`) for standalone MAE/MSE/RMSE/R2 validation.
  - **Walkthrough Baseline:** Built-in scikit-learn `load_iris` dataset (150 samples, 4 features, 3 classes) and a 5-pair numeric sample.
- **Dependencies:** Python 3.12+, `numpy`, `pandas`, `scikit-learn`, and `matplotlib`.

## Execution Instructions
1. Install dependencies (if not already installed):
   ```bash
   pip install numpy pandas scikit-learn matplotlib
   ```
2. Reproduce the baseline walkthrough:
   ```bash
   python week-04/walkthrough/walkthrough_tree_eval.py
   ```
3. Run the independent evaluation, generate plots, and run automated tests:
   ```bash
   python week-04/decision_tree_eval.py
   ```

## Split Strategy, Pipeline Settings & Why Test Is Not for Tuning
- **Split Strategy:** `train_test_split(..., test_size=0.20, stratify=y, random_state=42)` creates a **142-sample Development split (80%)** and a **36-sample Held-out Test split (20%)**, preserving class proportions (`class_0`: 59 total -> 47 dev / 12 test; `class_1`: 71 total -> 57 dev / 14 test; `class_2`: 48 total -> 38 dev / 10 test).
- **Development Validation Settings:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` inside `cross_validate` and `GridSearchCV` over `DecisionTreeClassifier(random_state=42)` with `max_depth in [1, 3, 5]` and `min_samples_leaf in [1, 3, 5]` (scoring `f1_macro` and `accuracy`, refitting on `f1_macro`). No feature scaling is required because decision trees split on single-feature monotonic thresholds.
- **Why the Final Test Set Is Not a Tuning Dataset:** Every time hyperparameters are chosen based on held-out test performance, test-set noise leaks into model selection. That turns the test set into an extra validation set and produces an **optimistically biased** estimate of unseen performance. Therefore, all depth/leaf-size comparisons and selections occur strictly on the 5 development folds, and the held-out set (`n=36`) is evaluated once at the end.

## Candidate Results, Selected Tree & Held-Out Metrics
### 1. Shallow vs. Unrestricted Trees (5-Fold Dev CV)
| `max_depth` | Train Acc | Dev CV Acc | Train Macro-F1 | Dev CV Macro-F1 |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `0.6743` | `0.6268` | `0.5300` | `0.4928` |
| `3` | `0.9965` | `0.8951` | `0.9968` | `0.8987` |
| `5` | `1.0000` | `0.9022` | `1.0000` | `0.9055` |
| `None` | `1.0000` | `0.9022` | `1.0000` | `0.9055` |

### 2. Grid Search Results (`max_depth` x `min_samples_leaf`)
- **Selected Configuration:** `{'max_depth': 5, 'min_samples_leaf': 1}` (Mean Dev CV Macro-F1 = `0.9055`, Mean Dev CV Accuracy = `0.9022`).
- Regularized alternatives (`max_depth=3, min_samples_leaf=1` -> Dev Macro-F1 `0.8987`; `min_samples_leaf=5` -> Dev Macro-F1 `0.8984`) show slightly lower training-to-validation gap (`0.9739` vs `0.8984`).

### 3. Held-Out Test Evaluation (`n=36`)
- **Held-out Accuracy:** `0.9444` (34/36 correct)
- **Held-out Macro F1:** `0.9457`
- **Labeled Confusion Matrix:**
  - `True_class_0`: `11` predicted `class_0`, `1` predicted `class_1`, `0` predicted `class_2` (`precision=1.0000`, `recall=0.9167`, `F1=0.9565`)
  - `True_class_1`: `0` predicted `class_0`, `14` predicted `class_1`, `0` predicted `class_2` (`precision=0.8750`, `recall=1.0000`, `F1=0.9333`)
  - `True_class_2`: `0` predicted `class_0`, `1` predicted `class_1`, `9` predicted `class_2` (`precision=1.0000`, `recall=0.9000`, `F1=0.9474`)

### 4. Separate Numeric Regression Metrics (`n=8`)
- `y_true = [12.0, 18.5, 25.0, 31.0, 38.5, 44.0, 50.5, 57.0]`
- `y_pred = [13.2, 17.8, 26.5, 29.5, 39.0, 42.2, 52.0, 55.5]`
- Both manual formulas and `sklearn.metrics` yield: **MAE = `1.2750`**, **MSE = `1.8025`**, **RMSE = `1.3426`**, **R2 = `0.9917`**.

## Key Observations & Class Error Analysis
1. **Severe Underfitting at `max_depth=1`:** With 3 classes and a single split (`depth=1`), a tree has only 2 leaves, making it mathematically impossible to predict all 3 classes simultaneously—so one class gets zero predictions and Dev Macro-F1 collapses to `0.4928`.
2. **Overfitting Gap at `depth=5` / `None`:** Both `max_depth=5` and `max_depth=None` memorize the training folds (`Train Macro-F1 = 1.0000`) while Dev CV Macro-F1 plateaus at `0.9055`, showing ~9.5 percentage points of variance gap on small folds.
3. **Explaining Held-out Misclassifications (`2` mistakes):**
   - **Class 0 misclassified as Class 1 (`dataset idx=38`):** This sample has `color_intensity=3.70`, `proline=1020.0`, and `flavanoids=2.64`. Because the tree's root split checks `color_intensity <= 3.82`, this borderline `class_0` sample is routed down the left branch (where `class_1` dominates unless `ash > 3.00` or `od280/od315 > 3.73`) instead of reaching the right-branch `proline > 724.50 -> class_0` leaf.
   - **Class 2 misclassified as Class 1 (`dataset idx=134`):** This sample has `color_intensity=5.45` and `flavanoids=0.58`, routing to `alcalinity_of_ash <= 17.65 -> class_1` due to an axis-aligned threshold boundary overlap with `class_1`.

## Testing Evidence
All 6 assertions in `run_tests()` passed after the final edit:
- `PASS [Normal]`: Depth 1 underfitting (`< 0.70`), depth 3 gain (`> 0.85`), unrestricted `Train Macro-F1 = 1.0`, and held-out Macro-F1 (`>= 0.85`) verified.
- `PASS [Normal]`: Manual MAE, RMSE, and R2 match `sklearn.metrics` exactly.
- `PASS [Regression]`: Development and held-out indices are strictly disjoint and preserve all 3 classes.
- `PASS [Boundary]`: Empty input arrays raise `ValueError` cleanly.
- `PASS [Boundary]`: Single-item (`n=1`) and constant-target (`[5, 5, 5]`) inputs compute MAE/RMSE and return `r2=None` safely without division-by-zero errors.
- `PASS [Boundary]`: Zero, negative, and duplicate numeric entries compute accurately.
