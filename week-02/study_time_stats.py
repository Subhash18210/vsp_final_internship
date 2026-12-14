"""Week 2 Mini-Lab: Mathematics & Statistics for Machine Learning (Study-time Statistics)."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
LOSS_PLOT_PATH = BASE_DIR / "loss_vs_iteration.png"
OUTLIER_PLOT_PATH = BASE_DIR / "outlier_impact.png"


def summarize_vector(values: np.ndarray, label: str, show_steps: bool = False) -> dict:
    """Compute mean, median, population/sample variance, and standard deviation."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    sorted_arr = np.sort(arr)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    deviations = arr - mean_val
    sq_sum = float(np.sum(deviations ** 2))

    # Variance convention: ddof=0 divides by N (population), ddof=1 divides by N-1 (sample)
    pop_var = float(np.var(arr, ddof=0))
    sample_var = float(np.var(arr, ddof=1)) if n > 1 else 0.0
    pop_std = float(np.sqrt(pop_var))
    sample_std = float(np.sqrt(sample_var))

    if show_steps:
        print(f"--- Step-by-Step Descriptive Statistics: {label} ---")
        print(f"Values (N={n}): {arr.tolist()}")
        print(f"Sorted values : {sorted_arr.tolist()}")
        print(f"1) Mean = sum(x) / N = {np.sum(arr):.2f} / {n} = {mean_val:.4f}")
        mid_low, mid_high = sorted_arr[n // 2 - 1], sorted_arr[n // 2]
        print(f"2) Median (even N={n}) = ({mid_low:.2f} + {mid_high:.2f}) / 2 = {median_val:.4f}")
        print(f"3) Sum of squared deviations sum((x_i - mean)^2) = {sq_sum:.4f}")
        print(f"4) Population Variance (ddof=0, / N)   = {sq_sum:.4f} / {n} = {pop_var:.4f} | Pop Std = {pop_std:.4f}")
        print(f"5) Sample Variance     (ddof=1, / N-1) = {sq_sum:.4f} / {n - 1} = {sample_var:.4f} | Sample Std = {sample_std:.4f}")
        print()

    return {
        "n": n,
        "mean": mean_val,
        "median": median_val,
        "pop_var": pop_var,
        "sample_var": sample_var,
        "pop_std": pop_std,
        "sample_std": sample_std,
    }


def dot_product_with_steps(a: np.ndarray, b: np.ndarray, name_a: str, name_b: str) -> float:
    """Compute dot product of two vectors and print term-by-term products."""
    vec_a = np.asarray(a, dtype=float)
    vec_b = np.asarray(b, dtype=float)
    if vec_a.shape != vec_b.shape:
        raise ValueError(f"Vector shapes must match, got {vec_a.shape} and {vec_b.shape}")
    products = vec_a * vec_b
    total = float(np.dot(vec_a, vec_b))
    terms = " + ".join(f"({x:g}*{y:g})" for x, y in zip(vec_a, vec_b))
    print(f"Dot product ({name_a} . {name_b}):")
    print(f"  {terms} = {total:.4f}")
    return total


def safe_covariance_and_correlation(x: np.ndarray, y: np.ndarray) -> dict:
    """Compute population/sample covariance and Pearson correlation safely (handling zero std)."""
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    n = len(arr_x)
    dx = arr_x - np.mean(arr_x)
    dy = arr_y - np.mean(arr_y)
    cross_sum = float(np.sum(dx * dy))

    pop_cov = cross_sum / n
    sample_cov = cross_sum / (n - 1) if n > 1 else 0.0
    std_x = float(np.std(arr_x, ddof=0))
    std_y = float(np.std(arr_y, ddof=0))

    if std_x == 0.0 or std_y == 0.0:
        return {
            "pop_cov": pop_cov,
            "sample_cov": sample_cov,
            "pearson_r": None,
            "note": "Division-by-zero avoided: at least one vector has zero standard deviation.",
        }

    pearson_r = pop_cov / (std_x * std_y)
    return {
        "pop_cov": pop_cov,
        "sample_cov": sample_cov,
        "pearson_r": float(pearson_r),
        "note": "Correlation measures linear association only; it does not imply causation.",
    }


def safe_zscore(values: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Standardize a vector using population std, guarding against zero variance."""
    arr = np.asarray(values, dtype=float)
    std_val = float(np.std(arr, ddof=0))
    if std_val == 0.0:
        return None, "Zero standard deviation detected; z-score standardization skipped to avoid division by zero."
    return (arr - float(np.mean(arr))) / std_val, "Standardized successfully."


def run_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    iterations: int = 100,
    divergence_cap: float = 1e8,
) -> dict:
    """Run batch gradient descent for y_hat = w*x + b under MSE loss."""
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    n = len(arr_x)
    w, b = 0.0, 0.0
    losses = []
    diverged = False

    for _ in range(iterations):
        y_pred = w * arr_x + b
        err = y_pred - arr_y
        loss = float(np.mean(err ** 2))
        if not np.isfinite(loss) or loss > divergence_cap:
            diverged = True
            losses.append(min(loss, divergence_cap) if np.isfinite(loss) else divergence_cap)
            break
        losses.append(loss)
        dw = float((2.0 / n) * np.dot(err, arr_x))
        db = float((2.0 / n) * np.sum(err))
        w -= learning_rate * dw
        b -= learning_rate * db

    return {
        "lr": learning_rate,
        "losses": losses,
        "w": w,
        "b": b,
        "diverged": diverged,
        "steps_completed": len(losses),
    }


def plot_loss_comparison(
    raw_001: dict,
    raw_01: dict,
    scaled_001: dict,
    scaled_01: dict,
    output_path: Path,
) -> None:
    """Plot MSE loss vs iteration for lr=0.01 and lr=0.1 on raw and standardized features."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left panel: Raw unscaled study_hours (shows divergence at lr=0.1)
    ax0 = axes[0]
    ax0.plot(range(1, len(raw_001["losses"]) + 1), raw_001["losses"], label="lr = 0.01 (converges)", color="#2b6cb0", linewidth=2)
    ax0.plot(range(1, len(raw_01["losses"]) + 1), raw_01["losses"], label="lr = 0.1 (diverges)", color="#c53030", linestyle="--", marker="o", markersize=4, linewidth=2)
    ax0.set_yscale("log")
    ax0.set_title("Raw Study Hours: lr=0.01 vs lr=0.1 (Log MSE)", fontsize=11.5, fontweight="bold")
    ax0.set_xlabel("Iteration")
    ax0.set_ylabel("MSE Loss (log scale)")
    ax0.grid(True, linestyle="--", alpha=0.45)
    ax0.legend()

    # Right panel: Standardized study_hours (shows faster convergence at lr=0.1)
    ax1 = axes[1]
    ax1.plot(range(1, len(scaled_001["losses"]) + 1), scaled_001["losses"], label="lr = 0.01", color="#2b6cb0", linewidth=2)
    ax1.plot(range(1, len(scaled_01["losses"]) + 1), scaled_01["losses"], label="lr = 0.1", color="#2f855a", linewidth=2)
    ax1.set_title("Standardized Study Hours: lr=0.01 vs lr=0.1", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("MSE Loss")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend()

    fig.suptitle("Gradient Descent Loss vs. Iteration Comparison", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved loss comparison plot to: {output_path.name}")


def plot_outlier_impact(baseline_stats: dict, outlier_stats: dict, output_path: Path) -> None:
    """Plot baseline vs outlier statistics to visualize sensitivity of mean and std dev vs median."""
    metrics = ["Mean", "Median", "Sample Std Dev", "Sample Variance"]
    base_vals = [
        baseline_stats["mean"],
        baseline_stats["median"],
        baseline_stats["sample_std"],
        baseline_stats["sample_var"],
    ]
    out_vals = [
        outlier_stats["mean"],
        outlier_stats["median"],
        outlier_stats["sample_std"],
        outlier_stats["sample_var"],
    ]

    x_idx = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x_idx - width / 2, base_vals, width, label="Baseline (5.2 hrs max)", color="#2b6cb0")
    b2 = ax.bar(x_idx + width / 2, out_vals, width, label="Outlier (5.2 -> 25.0 hrs)", color="#dd6b20")

    ax.set_title("Outlier Impact on Study-Hour Summary Statistics", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Value")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend()

    max_h = max(out_vals)
    ax.set_ylim(0, max_h * 1.18)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max_h * 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved outlier comparison plot to: {output_path.name}")


def run_tests() -> None:
    """Run assertion checks for normal, outlier, and constant-vector boundary cases."""
    print("\n=== RUNNING AUTOMATED TESTS ===")
    study = np.array([1.2, 1.8, 2.4, 2.8, 3.3, 3.9, 4.5, 5.2])
    marks = np.array([44, 51, 58, 63, 70, 76, 84, 91], dtype=float)

    # Normal case 1: 8 values and sample variance > population variance
    stats = summarize_vector(study, "test_study")
    assert stats["n"] == 8, "Expected 8 daily study-hour values."
    assert stats["sample_var"] > stats["pop_var"], "Sample variance (ddof=1) must exceed population variance (ddof=0)."
    print("PASS [Normal]: 8-value descriptive statistics and variance conventions (ddof=0 vs ddof=1) verified.")

    # Normal case 2: Dot product and Pearson correlation bounds
    u = np.array([2.0, 3.5, 1.5])
    v = np.array([4.0, 2.0, 6.0])
    assert np.isclose(float(np.dot(u, v)), 24.0), "Small vector dot product mismatch."
    rel = safe_covariance_and_correlation(study, marks)
    assert rel["pearson_r"] is not None and -1.0 <= rel["pearson_r"] <= 1.0 and rel["pearson_r"] > 0.99
    print("PASS [Normal]: Dot product and Pearson correlation within valid bounds verified.")

    # Normal/Boundary case 3: Gradient descent behavior for lr=0.01 vs lr=0.1
    gd_001 = run_gradient_descent(study, marks, learning_rate=0.01, iterations=100)
    gd_01 = run_gradient_descent(study, marks, learning_rate=0.1, iterations=100)
    assert not gd_001["diverged"] and gd_001["losses"][-1] < gd_001["losses"][0]
    assert gd_01["diverged"], "Expected lr=0.1 on unscaled study_hours to diverge."
    print("PASS [Boundary]: lr=0.01 converges on raw scale while lr=0.1 diverges (overshooting).")

    # Boundary case 4: Outlier impact (mean & variance jump; median stays fixed)
    outlier_study = study.copy()
    outlier_study[-1] = 25.0
    out_stats = summarize_vector(outlier_study, "test_outlier")
    assert np.isclose(out_stats["median"], stats["median"]), "Median should remain unchanged when max value becomes extreme."
    assert out_stats["mean"] > stats["mean"] * 1.5, "Mean should jump sharply with 25.0 outlier."
    assert out_stats["sample_var"] > stats["sample_var"] * 10.0, "Variance should explode with 25.0 outlier."
    print("PASS [Boundary]: Outlier test confirmed median stability vs sharp mean/variance jump.")

    # Boundary case 5: Constant vector (zero std, clean division-by-zero handling)
    const_vec = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    const_stats = summarize_vector(const_vec, "test_constant")
    assert const_stats["pop_std"] == 0.0 and const_stats["sample_std"] == 0.0
    const_rel = safe_covariance_and_correlation(const_vec, marks)
    assert const_rel["pearson_r"] is None, "Constant vector correlation must return None cleanly."
    z_vec, msg = safe_zscore(const_vec)
    assert z_vec is None and "zero" in msg.lower()
    print("PASS [Boundary]: Constant vector [5]*8 handled zero-division cleanly.")


def main() -> None:
    """Execute Week 2 study-time statistics, gradient descent comparison, outlier & boundary tests."""
    # Self-created synthetic 8-day dataset (distinct from walkthrough baseline)
    study_hours = np.array([1.2, 1.8, 2.4, 2.8, 3.3, 3.9, 4.5, 5.2], dtype=float)
    quiz_marks = np.array([44.0, 51.0, 58.0, 63.0, 70.0, 76.0, 84.0, 91.0], dtype=float)

    print("=== INDEPENDENT TASK: STUDY-TIME STATISTICS ===")
    study_stats = summarize_vector(study_hours, "Daily Study Hours", show_steps=True)
    summarize_vector(quiz_marks, "Quiz Marks", show_steps=True)

    print("=== VECTOR DOT PRODUCT, COVARIANCE & CORRELATION ===")
    small_a = np.array([2.0, 3.5, 1.5])
    small_b = np.array([4.0, 2.0, 6.0])
    dot_product_with_steps(small_a, small_b, "u", "v")
    dot_product_with_steps(study_hours, quiz_marks, "study_hours", "quiz_marks")

    rel = safe_covariance_and_correlation(study_hours, quiz_marks)
    print(f"Population Covariance (ddof=0): {rel['pop_cov']:.4f}")
    print(f"Sample Covariance     (ddof=1): {rel['sample_cov']:.4f}")
    print(f"Pearson Correlation (r)       : {rel['pearson_r']:.6f}")
    print(f"Note: {rel['note']}\n")

    print("=== GRADIENT DESCENT COMPARISON (lr=0.01 vs lr=0.1) ===")
    raw_001 = run_gradient_descent(study_hours, quiz_marks, learning_rate=0.01, iterations=100)
    raw_01 = run_gradient_descent(study_hours, quiz_marks, learning_rate=0.1, iterations=100)
    print(
        f"Raw scale | lr=0.01 -> steps={raw_001['steps_completed']}, "
        f"start_loss={raw_001['losses'][0]:.4f}, end_loss={raw_001['losses'][-1]:.4f}, "
        f"w={raw_001['w']:.4f}, b={raw_001['b']:.4f}"
    )
    print(
        f"Raw scale | lr=0.1  -> diverged={raw_01['diverged']} at step={raw_01['steps_completed']}, "
        f"start_loss={raw_01['losses'][0]:.4f}, final_recorded_loss={raw_01['losses'][-1]:.4e}"
    )

    scaled_hours, _ = safe_zscore(study_hours)
    scaled_001 = run_gradient_descent(scaled_hours, quiz_marks, learning_rate=0.01, iterations=100)
    scaled_01 = run_gradient_descent(scaled_hours, quiz_marks, learning_rate=0.1, iterations=100)
    print(
        f"Standardized | lr=0.01 -> start_loss={scaled_001['losses'][0]:.4f}, "
        f"end_loss={scaled_001['losses'][-1]:.4f}, w={scaled_001['w']:.4f}, b={scaled_001['b']:.4f}"
    )
    print(
        f"Standardized | lr=0.1  -> start_loss={scaled_01['losses'][0]:.4f}, "
        f"end_loss={scaled_01['losses'][-1]:.4f}, w={scaled_01['w']:.4f}, b={scaled_01['b']:.4f}\n"
    )

    plot_loss_comparison(raw_001, raw_01, scaled_001, scaled_01, LOSS_PLOT_PATH)

    print("\n=== OUTLIER SENSITIVITY TEST (5.2 -> 25.0) ===")
    study_outlier = study_hours.copy()
    study_outlier[-1] = 25.0
    outlier_stats = summarize_vector(study_outlier, "Study Hours with Outlier (25.0)", show_steps=True)
    outlier_rel = safe_covariance_and_correlation(study_outlier, quiz_marks)
    print(
        f"Comparison (Baseline -> Outlier): "
        f"Mean {study_stats['mean']:.4f} -> {outlier_stats['mean']:.4f} | "
        f"Median {study_stats['median']:.4f} -> {outlier_stats['median']:.4f} | "
        f"Sample Var {study_stats['sample_var']:.4f} -> {outlier_stats['sample_var']:.4f} | "
        f"Pearson r {rel['pearson_r']:.4f} -> {outlier_rel['pearson_r']:.4f}"
    )
    plot_outlier_impact(study_stats, outlier_stats, OUTLIER_PLOT_PATH)

    print("\n=== CONSTANT VECTOR TEST ([5, 5, 5, 5, 5, 5, 5, 5]) ===")
    const_vec = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    const_stats = summarize_vector(const_vec, "Constant Vector", show_steps=False)
    const_rel = safe_covariance_and_correlation(const_vec, quiz_marks)
    _, z_msg = safe_zscore(const_vec)
    print(
        f"Constant Vector: Mean={const_stats['mean']:.2f}, Median={const_stats['median']:.2f}, "
        f"Pop Var={const_stats['pop_var']:.2f}, Sample Var={const_stats['sample_var']:.2f}, "
        f"Pop Std={const_stats['pop_std']:.2f}"
    )
    print(f"Correlation guard: pearson_r={const_rel['pearson_r']} ({const_rel['note']})")
    print(f"Z-score guard    : {z_msg}")

    run_tests()


if __name__ == "__main__":
    main()
