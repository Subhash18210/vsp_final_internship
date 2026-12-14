# Week 2 — Mathematics & Statistics for Machine Learning: Study-time Statistics

## Project Overview & Folder Structure
This folder contains the Week 2 Mini-Lab assignment covering descriptive statistics, vector operations, covariance/correlation, gradient descent optimization across learning rates, outlier sensitivity, and constant-vector edge-case handling.

- `walkthrough/walkthrough_baseline.py` — Separate walkthrough reproduction script using the baseline paired sample (`study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`, `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`).
- `study_time_stats.py` — Independent practical task using a new 8-day dataset, step-by-step calculations, gradient descent comparison (`lr=0.01` vs `lr=0.1`), outlier test (`5.2 -> 25.0`), constant-vector division-by-zero test (`[5]*8`), plot generation, and `run_tests()` assertions.
- `loss_vs_iteration.png` — Plot comparing MSE loss across iterations for `lr=0.01` and `lr=0.1` on both raw and standardized features.
- `outlier_impact.png` — Bar chart comparing baseline vs. outlier summary statistics.
- `sample_output.txt` — Recorded terminal output from running both scripts.
- `Submission_Text.txt` — Ready-to-submit project title and work summary.

## Data Provenance & Dependencies
- **Data Provenance:** All datasets are self-created synthetic 8-element paired numeric lists (`study_hours = [1.2, 1.8, 2.4, 2.8, 3.3, 3.9, 4.5, 5.2]` and `quiz_marks = [44, 51, 58, 63, 70, 76, 84, 91]` for the independent task; `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]` and `[42, 48, 55, 62, 68, 74, 81, 88]` for the walkthrough baseline). No external files or real student records are used.
- **Dependencies:** Python 3.12+, `numpy`, and `matplotlib`.

## Execution Instructions
1. Install dependencies (if not already installed):
   ```bash
   pip install numpy matplotlib
   ```
2. Reproduce the baseline walkthrough:
   ```bash
   python week-02/walkthrough/walkthrough_baseline.py
   ```
3. Run the independent mini-lab script, generate plots, and run all assertions:
   ```bash
   python week-02/study_time_stats.py
   ```

## Variance Convention & Calculation Summary
Both variance conventions are computed explicitly so there is no ambiguity:
- **Population Variance (`ddof=0`)**: divides the sum of squared deviations by `N = 8` (`sigma^2 = sum((x_i - mean)^2) / N`).
- **Sample Variance (`ddof=1`, Bessel's correction)**: divides by `N - 1 = 7` (`s^2 = sum((x_i - mean)^2) / (N - 1)`), producing an unbiased variance estimate for a sample.

### Recorded Results (Independent 8-Day Dataset)
- **Daily Study Hours** `[1.2, 1.8, 2.4, 2.8, 3.3, 3.9, 4.5, 5.2]`:
  - Mean = `3.1375`, Median = `3.0500` (`(2.80 + 3.30) / 2`)
  - Population Variance (`ddof=0`) = `1.6148` | Population Std Dev = `1.2708`
  - Sample Variance (`ddof=1`) = `1.8455` | Sample Std Dev = `1.3585`
- **Quiz Marks** `[44, 51, 58, 63, 70, 76, 84, 91]`:
  - Mean = `67.1250`, Median = `66.5000`
  - Population Variance (`ddof=0`) = `229.6094` | Population Std Dev = `15.1529`
  - Sample Variance (`ddof=1`) = `262.4107` | Sample Std Dev = `16.1991`
- **Dot Product & Association**:
  - Small vector dot product `u . v` (`[2.0, 3.5, 1.5] . [4.0, 2.0, 6.0]`) = `24.0000`
  - Paired vector dot product `study_hours . quiz_marks` = `1838.8000`
  - Population Covariance (`ddof=0`) = `19.2453` | Sample Covariance (`ddof=1`) = `21.9946`
  - Pearson Correlation `r` = `0.999459`
  - **Causation Disclaimer:** A high positive Pearson `r` only shows a strong linear association in this synthetic sample; **correlation does not imply causation** (confounding factors such as prior background, study quality, or topic difficulty are not measured).

## Key Observations (Gradient Descent, Outliers, and Edge Cases)
1. **Learning Rate Sensitivity & Divergence (`lr=0.01` vs `lr=0.1`):**
   - On raw unscaled `study_hours`, `lr=0.01` converges smoothly from MSE `4735.3750` to `50.8114` over 100 iterations (`w=17.1483, b=10.8486`).
   - Increasing to `lr=0.1` on raw unscaled `study_hours` **diverges immediately** (exceeding `1e8` by iteration 15) because the gradient step overshoots the quadratic curvature (`2 * mean(x^2) ≈ 22.8`, so `lr=0.1` exceeds the stability threshold).
   - After z-score standardization of `study_hours`, both rates remain stable, and `lr=0.1` reaches MSE `0.2485` in 100 steps compared to `86.9635` for `lr=0.01` (visualized in `loss_vs_iteration.png`).
2. **Outlier Interpretation (`5.2 -> 25.0`):**
   - Replacing the single highest value `5.2` with `25.0` increases the **mean** from `3.1375` to `5.6125` (+78.9%) and causes **sample variance** to explode nearly **34x** from `1.8455` to `62.5184` (and sample std dev from `1.3585` to `7.9069`).
   - Meanwhile, the **median** stays completely unchanged at `3.0500` because it depends only on the middle two sorted values (`2.8` and `3.3`), and Pearson `r` drops from `0.9995` to `0.6990` because the outlier breaks linearity (see `outlier_impact.png`).
3. **Constant Vector Division-by-Zero Guard (`[5, 5, 5, 5, 5, 5, 5, 5]`):**
   - A constant vector has zero variance and zero standard deviation (`pop_std = 0.0`, `sample_std = 0.0`).
   - Calling standard correlation or z-score formulas blindly would divide by zero (`0 / 0` or `x / 0`). `safe_covariance_and_correlation()` and `safe_zscore()` check `std == 0.0` upfront and return `None` with an explicit diagnostic message.

## Testing Evidence
All 5 automated assertions in `run_tests()` passed after the final edit:
- `PASS [Normal]`: Verified `N=8` descriptive statistics and `sample_var > pop_var` (`ddof=1` vs `ddof=0`).
- `PASS [Normal]`: Verified small-vector dot product (`24.0`) and Pearson correlation within `[-1, 1]`.
- `PASS [Boundary]`: Verified `lr=0.01` reduces loss on raw scale while `lr=0.1` triggers divergence detection.
- `PASS [Boundary]`: Verified outlier (`5.2 -> 25.0`) leaves median unchanged (`3.05`) while sharply increasing mean and variance.
- `PASS [Boundary]`: Verified constant vector `[5]*8` reports zero standard deviation and safely avoids division-by-zero in correlation and z-score standardization.
