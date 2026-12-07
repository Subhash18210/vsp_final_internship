# Expense Data Cleaning & Exploratory Analysis

## Project Overview
This project implements the Week 1 Data Preprocessing assignment (**Expense Data Cleaning & Exploratory Analysis**) using Python, NumPy, Pandas, and Matplotlib. It audits a messy fictional expense dataset (`expenses.csv`), applies reproducible cleaning and validation rules, exports the cleaned data (`clean.csv`), computes category-wise and overall summary statistics, generates a labelled bar chart (`category_expenses.png`), and verifies normal and boundary behaviors with automated assertions.

### File List
- `expenses.csv` — Original raw expense dataset (15 rows, 5 columns) with intentional data-quality issues (missing values, exact duplicates, inconsistent casing/whitespace, mixed date formats, and zero/negative boundary amounts).
- `expense_analysis.py` — End-to-end Python preprocessing, exploratory analysis, visualization, and `run_tests()` verification script.
- `clean.csv` — Cleaned and validated dataset (11 rows, 5 columns) exported without row indices.
- `category_expenses.png` — Labelled bar chart of total expenses by category.
- `README.md` — Project documentation, observations, limitations, and testing evidence.
- `Submission_Text.txt` — Ready-to-submit project title and work summary for the assignment form.

## Setup and Run Instructions
1. Install required dependencies:
   ```bash
   pip install pandas numpy matplotlib
   ```
2. Run the preprocessing and analysis pipeline:
   ```bash
   python expense_analysis.py
   ```
   Running the script prints the raw data audit, cleaning summary, category-wise and overall statistics, generates `clean.csv` and `category_expenses.png`, and executes `run_tests()`.

## Observations from Cleaned Data & Category Totals
- **Raw vs. Cleaned Volume:** Out of 15 raw rows (3 missing values: 1 in `Category`, 2 in `Amount`; 2 exact duplicate rows), removing 2 exact duplicates and flagging/excluding 2 invalid boundary entries (`Amount <= 0`: `$0.00` pharmacy entry and `-$50.00` refund error) leaves **11 valid cleaned expense records**.
- **Category Totals & Summary Statistics:**

| Category | Total ($) | Count | Mean ($) | Median ($) | Max ($) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Food | 121.70 | 4 | 30.42 | 22.50 | 64.20 |
| Utilities | 99.98 | 2 | 49.99 | 49.99 | 49.99 |
| Shopping | 85.00 | 1 | 85.00 | 85.00 | 85.00 |
| Transport | 53.75 | 2 | 26.88 | 26.88 | 35.00 |
| Entertainment | 28.00 | 1 | 28.00 | 28.00 | 28.00 |
| Uncategorized | 15.40 | 1 | 15.40 | 15.40 | 15.40 |

- **Overall Expense Metrics:** Total = **$403.83**, Mean = **$36.71**, Median = **$28.00**, Max = **$85.00** (Shopping — Running shoes).
- **Key Takeaways:**
  - **Food** accounts for the highest total spend (**$121.70**, ~30.1% of total spend) and the highest transaction count (4 entries), driven mainly by grocery shopping ($64.20).
  - **Utilities** is the second-largest category (**$99.98** across 2 bills) after imputing the missing electricity bill with the category median ($49.99).
  - **Shopping** has the largest single purchase (**$85.00**), making the overall mean ($36.71) noticeably higher than the median ($28.00).

## Limitations of the Dataset and Cleaning Logic
- **Small Sample Size:** With 15 raw rows (11 valid rows after cleaning), category-level statistics (such as single-item categories like Shopping, Entertainment, and Uncategorized) have limited statistical power.
- **Median Imputation Assumptions:** Imputing missing `Amount` values with the category median assumes the missing transaction resembles typical spending in that category (e.g., imputing the electricity bill with the internet bill's $49.99 median may under- or over-estimate the true utility bill).
- **Exclusion of Non-Positive Entries:** Flagging and excluding all `Amount <= 0` rows treats negative entries (like refunds or reversals) as invalid expenses rather than netting them against category totals.
- **Title Case Normalization Side Effects:** Applying `.str.title()` turns acronyms like `UPI` into `Upi`; domain-specific acronym mapping would be needed for production reporting.

## Testing Evidence
All assertions in `run_tests()` passed after the final script run:

- **Normal Cases:**
  - `PASS [Normal]: Cleaned dataset is non-empty with expected schema.` — Verified 11 rows and exact columns `['Date', 'Category', 'Description', 'Amount', 'Payment_Method']`.
  - `PASS [Normal]: Category totals match overall total ($403.83).` — Verified grouped category totals sum accurately to the row-level total.
- **Boundary Cases:**
  - `PASS [Boundary]: Missing Category filled with 'Uncategorized' and missing Amounts imputed.` — Verified zero `NaN` values remain in `clean.csv` and missing `Category` maps to `"Uncategorized"`.
  - `PASS [Boundary]: Exact duplicates dropped and text casing/whitespace normalized.` — Verified the 2 exact duplicate rows are removed and `Category` / `Payment_Method` values are trimmed and Title-Cased.
  - `PASS [Boundary]: Zero/negative amounts flagged & excluded; dates normalized to YYYY-MM-DD.` — Verified `0.0` and `-50.0` rows are flagged and excluded, all cleaned amounts are `> 0`, and all dates match `^\d{4}-\d{2}-\d{2}$`.
  - `PASS [Boundary]: Synthetic edge-case (dedup + negative exclusion + overall median fallback) passed.` — Verified that when a category has no valid amounts for its own median, imputation safely falls back to the overall positive median (`40.0`).
