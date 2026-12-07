"""Week 1 Data Preprocessing: Expense Data Cleaning & Exploratory Analysis."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
RAW_CSV_PATH = BASE_DIR / "expenses.csv"
CLEAN_CSV_PATH = BASE_DIR / "clean.csv"
CHART_PATH = BASE_DIR / "category_expenses.png"


def audit_data(df: pd.DataFrame) -> dict:
    """Print and return a quick audit of the raw expense dataset."""
    audit_info = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_by_col": df.isna().sum().to_dict(),
        "total_missing": int(df.isna().sum().sum()),
        "exact_duplicates": int(df.duplicated().sum()),
    }
    print("=== RAW DATA AUDIT ===")
    print(f"Shape: {audit_info['rows']} rows x {audit_info['columns']} columns")
    print("Missing values per column:")
    for col, cnt in audit_info["missing_by_col"].items():
        print(f"  - {col}: {cnt}")
    print(f"Exact duplicate rows: {audit_info['exact_duplicates']}")
    print()
    return audit_info


def normalize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace and normalize casing across string columns."""
    out = df.copy()
    for col in ["Date", "Description"]:
        out[col] = out[col].astype("string").str.strip()

    for col in ["Category", "Payment_Method"]:
        # Preserve missing values while stripping and applying Title Case
        cleaned = out[col].astype("string").str.strip()
        cleaned = cleaned.replace("", pd.NA)
        out[col] = cleaned.str.title()

    return out


def clean_expenses(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean raw expense data and return (cleaned_df, flagged_invalid_df)."""
    cleaned = normalize_text_columns(df)

    # Normalize Date to YYYY-MM-DD
    parsed_dates = pd.to_datetime(cleaned["Date"], format="mixed", errors="coerce")
    cleaned["Date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # Drop exact duplicate rows
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(cleaned)

    # Fill missing Category values with "Uncategorized"
    cleaned["Category"] = cleaned["Category"].fillna("Uncategorized")
    cleaned["Payment_Method"] = cleaned["Payment_Method"].fillna("Unknown")

    # Convert Amount to numeric
    cleaned["Amount"] = pd.to_numeric(cleaned["Amount"], errors="coerce")

    # Flag and exclude zero/negative boundary amounts before computing medians
    invalid_mask = cleaned["Amount"].notna() & (cleaned["Amount"] <= 0)
    flagged_invalid = cleaned.loc[invalid_mask].copy()
    flagged_invalid["Invalid_Reason"] = np.where(
        flagged_invalid["Amount"] == 0,
        "Zero amount",
        "Negative amount",
    )
    cleaned = cleaned.loc[~invalid_mask].copy().reset_index(drop=True)

    # Impute missing Amount using positive category median, falling back to overall median
    category_medians = cleaned.groupby("Category")["Amount"].transform("median")
    overall_median = float(np.nanmedian(cleaned["Amount"].to_numpy(dtype=float)))
    cleaned["Amount"] = cleaned["Amount"].fillna(category_medians).fillna(overall_median)
    cleaned["Amount"] = cleaned["Amount"].round(2)

    # Sort chronologically for readability
    cleaned = cleaned.sort_values(["Date", "Category", "Description"]).reset_index(drop=True)

    print("=== CLEANING SUMMARY ===")
    print(f"Exact duplicate rows removed: {duplicates_removed}")
    print(f"Invalid boundary rows flagged & excluded (Amount <= 0): {len(flagged_invalid)}")
    if not flagged_invalid.empty:
        for _, row in flagged_invalid.iterrows():
            print(
                f"  - Flagged: {row['Date']} | {row['Category']} | "
                f"{row['Description']} | Amount={row['Amount']} ({row['Invalid_Reason']})"
            )
    print(f"Final cleaned rows: {len(cleaned)}")
    print()
    return cleaned, flagged_invalid


def compute_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute category-wise totals and overall summary statistics."""
    category_totals = (
        df.groupby("Category", as_index=False)["Amount"]
        .agg(Total="sum", Count="count", Mean="mean", Median="median", Max="max")
        .sort_values("Total", ascending=False)
        .reset_index(drop=True)
    )
    for col in ["Total", "Mean", "Median", "Max"]:
        category_totals[col] = category_totals[col].round(2)

    amounts = df["Amount"].to_numpy(dtype=float)
    overall_stats = {
        "total": round(float(np.sum(amounts)), 2),
        "mean": round(float(np.mean(amounts)), 2),
        "median": round(float(np.median(amounts)), 2),
        "max": round(float(np.max(amounts)), 2),
        "min": round(float(np.min(amounts)), 2),
    }

    print("=== CATEGORY-WISE EXPENSE SUMMARY ===")
    print(category_totals.to_string(index=False))
    print("\n=== OVERALL EXPENSE STATS ===")
    print(
        f"Total: {overall_stats['total']:.2f} | "
        f"Mean: {overall_stats['mean']:.2f} | "
        f"Median: {overall_stats['median']:.2f} | "
        f"Max: {overall_stats['max']:.2f}"
    )
    print()
    return category_totals, overall_stats


def plot_category_expenses(category_totals: pd.DataFrame, output_path: Path) -> None:
    """Plot and save a labelled bar chart of total expenses by category."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(
        category_totals["Category"],
        category_totals["Total"],
        color="#2b6cb0",
        edgecolor="#1a365d",
        linewidth=0.8,
        zorder=3,
    )

    ax.set_title("Total Expenses by Category (Cleaned Data)", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Expense Category", fontsize=11)
    ax.set_ylabel("Total Amount ($)", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    plt.xticks(rotation=20, ha="right")

    # Add exact value labels on top of each bar
    max_val = float(category_totals["Total"].max()) if not category_totals.empty else 1.0
    ax.set_ylim(0, max_val * 1.18)
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + max_val * 0.02,
            f"${height:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="semibold",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved bar chart to: {output_path.name}")


def run_tests(raw_df: pd.DataFrame, clean_df: pd.DataFrame, flagged_df: pd.DataFrame, category_totals: pd.DataFrame) -> None:
    """Run assertion checks for normal and boundary cases."""
    print("\n=== RUNNING TESTS ===")

    # Normal case 1: Non-empty cleaned output and required columns
    assert not clean_df.empty, "Cleaned dataframe should not be empty."
    expected_cols = ["Date", "Category", "Description", "Amount", "Payment_Method"]
    assert list(clean_df.columns) == expected_cols, f"Unexpected columns: {list(clean_df.columns)}"
    print("PASS [Normal]: Cleaned dataset is non-empty with expected schema.")

    # Normal case 2: Valid positive totals and accurate aggregation
    total_from_rows = round(float(clean_df["Amount"].sum()), 2)
    total_from_cats = round(float(category_totals["Total"].sum()), 2)
    assert total_from_rows > 0, "Total expenses must be positive."
    assert np.isclose(total_from_rows, total_from_cats), "Category totals must sum to overall total."
    print(f"PASS [Normal]: Category totals match overall total (${total_from_rows:.2f}).")

    # Boundary case 1: Missing values handled (no NaNs remain; Uncategorized applied; medians imputed)
    assert raw_df.isna().sum().sum() > 0, "Raw data should contain missing values for test coverage."
    assert clean_df.isna().sum().sum() == 0, "Cleaned data must not contain missing values."
    assert "Uncategorized" in clean_df["Category"].values, "Missing Category must map to 'Uncategorized'."
    print("PASS [Boundary]: Missing Category filled with 'Uncategorized' and missing Amounts imputed.")

    # Boundary case 2: Exact duplicates removed and text casing/whitespace normalized
    assert raw_df.duplicated().sum() >= 2, "Raw data should include at least 2 exact duplicate rows."
    assert clean_df.duplicated().sum() == 0, "Cleaned data must have zero duplicates."
    assert all(cat == cat.strip().title() for cat in clean_df["Category"]), "Category casing/whitespace invalid."
    assert all(pm == pm.strip().title() for pm in clean_df["Payment_Method"]), "Payment_Method casing/whitespace invalid."
    print("PASS [Boundary]: Exact duplicates dropped and text casing/whitespace normalized.")

    # Boundary case 3: Zero and negative amounts flagged & excluded, dates formatted YYYY-MM-DD
    assert len(flagged_df) >= 2, "Zero and negative boundary rows should be flagged."
    assert (flagged_df["Amount"] <= 0).all(), "Flagged rows must have Amount <= 0."
    assert (clean_df["Amount"] > 0).all(), "Cleaned data must contain strictly positive amounts."
    assert clean_df["Date"].str.match(r"^\d{4}-\d{2}-\d{2}$").all(), "All dates must match YYYY-MM-DD."
    print("PASS [Boundary]: Zero/negative amounts flagged & excluded; dates normalized to YYYY-MM-DD.")

    # Boundary case 4: Synthetic edge-case test (all amounts missing in a category -> fallback to overall median)
    synthetic = pd.DataFrame({
        "Date": ["2026-11-10", "2026-11-10", "2026-11-11", "2026-11-12"],
        "Category": [" travel ", "TRAVEL", None, "Bills"],
        "Description": ["Taxi", "Taxi", "Snack", "Water"],
        "Amount": [40.0, 40.0, -10.0, np.nan],
        "Payment_Method": [" upi ", "UPI", "cash", "card"],
    })
    syn_clean, syn_flagged = clean_expenses(synthetic)
    assert len(syn_flagged) == 1 and syn_flagged.iloc[0]["Amount"] == -10.0
    assert len(syn_clean) == 2
    assert syn_clean.loc[syn_clean["Category"] == "Bills", "Amount"].iloc[0] == 40.0
    print("PASS [Boundary]: Synthetic edge-case (dedup + negative exclusion + overall median fallback) passed.")


def main() -> None:
    """Execute the full expense preprocessing and exploratory analysis pipeline."""
    raw_df = pd.read_csv(RAW_CSV_PATH)
    audit_data(raw_df)

    clean_df, flagged_df = clean_expenses(raw_df)
    clean_df.to_csv(CLEAN_CSV_PATH, index=False)
    print(f"Exported cleaned dataset to: {CLEAN_CSV_PATH.name}\n")

    category_totals, _ = compute_summary(clean_df)
    plot_category_expenses(category_totals, CHART_PATH)
    run_tests(raw_df, clean_df, flagged_df, category_totals)


if __name__ == "__main__":
    main()
