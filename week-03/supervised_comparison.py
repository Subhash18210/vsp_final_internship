"""Week 3 Mini-Lab: Supervised Prediction Comparison (Regression & Classification)."""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parent
REG_PLOT_PATH = BASE_DIR / "regression_comparison.png"
CLF_PLOT_PATH = BASE_DIR / "classification_comparison.png"


def make_synthetic_regression_data() -> tuple[np.ndarray, np.ndarray]:
    """Create a 20-row deterministic synthetic numeric dataset (practice hours -> test score)."""
    hours = np.array([
        0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0,
        5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0,
    ], dtype=float)
    rng = np.random.default_rng(42)
    noise = rng.normal(loc=0.0, scale=2.2, size=len(hours))
    # Diminishing-returns curved numeric relationship capped below 100
    scores = 28.0 + 11.5 * hours - 0.48 * (hours ** 2) + noise
    return hours.reshape(-1, 1), np.round(scores, 2)


def validate_prediction_inputs(X: np.ndarray | list, allow_zero: bool = True, allow_negative: bool = False) -> np.ndarray:
    """Validate numeric prediction input arrays for boundary cases (empty, zero, negative)."""
    arr = np.asarray(X, dtype=float)
    if arr.size == 0:
        raise ValueError("Input array cannot be empty.")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains NaN or infinite values.")
    if not allow_zero and np.any(arr == 0):
        raise ValueError("Zero values are not permitted for this input.")
    if not allow_negative and np.any(arr < 0):
        raise ValueError("Negative values (e.g., negative study hours) are not permitted.")
    return arr


def safe_predict_score(model, hours_input: np.ndarray | list) -> np.ndarray:
    """Predict numeric scores after validating input boundary conditions."""
    valid_X = validate_prediction_inputs(hours_input, allow_zero=True, allow_negative=False)
    return model.predict(valid_X)


def evaluate_regression_models() -> dict:
    """Compare Dummy, Linear, and Polynomial regression pipelines on the same dev split."""
    X, y = make_synthetic_regression_data()
    # Split into development set (15 rows evaluated via 5-fold CV) and held-out set (5 rows)
    X_dev, X_heldout, y_dev, y_heldout = train_test_split(X, y, test_size=0.25, random_state=42)

    models = {
        "Dummy (Mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Polynomial (deg=2)": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("reg", LinearRegression()),
        ]),
        "Polynomial (deg=6, overfit check)": Pipeline([
            ("poly", PolynomialFeatures(degree=6, include_bias=False)),
            ("scaler", StandardScaler()),
            ("reg", LinearRegression()),
        ]),
    }

    print("=== PART 1: SYNTHETIC REGRESSION COMPARISON ===")
    print(f"Dataset: 20 synthetic rows | Feature: hours_practiced | Target: numeric exam_score")
    print(f"Splits : development={len(X_dev)} (5-Fold CV), held-out={len(X_heldout)}")
    print("Note   : Regression output is continuous/numeric because exam_score represents a measurable quantity.\n")

    print("Development Validation Results (5-Fold CV on Dev Split):")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    val_results = []
    for name, model in models.items():
        neg_mse = cross_val_score(model, X_dev, y_dev, cv=kf, scoring="neg_mean_squared_error")
        neg_mae = cross_val_score(model, X_dev, y_dev, cv=kf, scoring="neg_mean_absolute_error")
        r2_scores = cross_val_score(model, X_dev, y_dev, cv=kf, scoring="r2")
        rmse = float(np.sqrt(-np.mean(neg_mse)))
        mae = float(-np.mean(neg_mae))
        r2 = float(np.mean(r2_scores))
        val_results.append({"Model": name, "Val_RMSE": rmse, "Val_MAE": mae, "Val_R2": r2})

    val_df = pd.DataFrame(val_results).sort_values("Val_RMSE").reset_index(drop=True)
    print(val_df.to_string(index=False))

    # Select best model from development CV (Polynomial deg=2) and refit on full dev set
    best_name = val_df.iloc[0]["Model"]
    best_model = models[best_name]
    best_model.fit(X_dev, y_dev)
    heldout_preds = best_model.predict(X_heldout)
    heldout_rmse = float(np.sqrt(mean_squared_error(y_heldout, heldout_preds)))
    heldout_r2 = float(r2_score(y_heldout, heldout_preds))
    print(f"\nSelected Regressor: {best_name}")
    print(f"Held-out Evaluation (n={len(X_heldout)}): RMSE={heldout_rmse:.4f}, R2={heldout_r2:.4f}")
    for h_val, actual, pred in zip(X_heldout.ravel(), y_heldout, heldout_preds):
        print(f"  hours={h_val:4.1f} -> actual={actual:6.2f}, predicted={pred:6.2f}")
    print()

    # Refit the three main models on X_dev for clean curve visualization
    plot_models = {
        "Dummy (Mean)": DummyRegressor(strategy="mean").fit(X_dev, y_dev),
        "Linear Regression": LinearRegression().fit(X_dev, y_dev),
        "Polynomial (deg=2)": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("reg", LinearRegression()),
        ]).fit(X_dev, y_dev),
    }
    plot_regression_comparison(X_dev, y_dev, X_heldout, y_heldout, plot_models, val_df, REG_PLOT_PATH)

    return {
        "val_df": val_df,
        "best_name": best_name,
        "best_model": best_model,
        "heldout_rmse": heldout_rmse,
        "heldout_r2": heldout_r2,
    }


def plot_regression_comparison(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_heldout: np.ndarray,
    y_heldout: np.ndarray,
    fitted_models: dict,
    val_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot fitted regression curves and validation RMSE comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: data & fitted curves
    ax0 = axes[0]
    ax0.scatter(X_dev, y_dev, color="#2b6cb0", label="Dev Data (n=15)", zorder=4)
    ax0.scatter(X_heldout, y_heldout, color="#dd6b20", marker="s", s=55, label="Held-out (n=5)", zorder=5)
    grid_x = np.linspace(0.5, 10.0, 120).reshape(-1, 1)
    styles = {
        "Dummy (Mean)": ("#718096", ":"),
        "Linear Regression": ("#c53030", "--"),
        "Polynomial (deg=2)": ("#2f855a", "-"),
    }
    for name, mdl in fitted_models.items():
        color, ls = styles[name]
        ax0.plot(grid_x, mdl.predict(grid_x), color=color, linestyle=ls, linewidth=2.2, label=name)
    ax0.set_title("Synthetic Numeric Regression Fits", fontsize=11.5, fontweight="bold")
    ax0.set_xlabel("Hours Practiced")
    ax0.set_ylabel("Exam Score (Numeric)")
    ax0.grid(True, linestyle="--", alpha=0.45)
    ax0.legend(fontsize=8.5)

    # Right: validation RMSE bar chart
    ax1 = axes[1]
    bars = ax1.barh(val_df["Model"], val_df["Val_RMSE"], color="#2b6cb0", edgecolor="#1a365d")
    ax1.invert_yaxis()
    ax1.set_title("Development 5-Fold CV RMSE (Lower is Better)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("CV RMSE")
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    max_rmse = float(val_df["Val_RMSE"].max())
    ax1.set_xlim(0, max_rmse * 1.22)
    for bar in bars:
        w = bar.get_width()
        ax1.text(w + max_rmse * 0.02, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved regression plot to: {output_path.name}")


def evaluate_classification_models() -> dict:
    """Compare scaled LogisticRegression, KNN, and SVM pipelines on the built-in wine dataset."""
    wine = load_wine()
    X, y = wine.data, wine.target
    X_dev, X_heldout, y_dev, y_heldout = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipelines = {
        "Logistic Regression (Scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "KNN (k=5, Scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "SVM (RBF, Scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, random_state=42)),
        ]),
    }

    print("\n=== PART 2: BUILT-IN WINE CLASSIFICATION COMPARISON ===")
    print(f"Dataset: sklearn load_wine (178 samples, 13 numeric features, 3 cultivar classes: {list(wine.target_names)})")
    print(f"Splits : development={len(X_dev)}, held-out={len(X_heldout)}")
    print("Note   : Classification output is a discrete category (class_0/class_1/class_2), not a continuous scale.\n")

    cv_rows = []
    for name, pipe in pipelines.items():
        scores = cross_val_score(pipe, X_dev, y_dev, cv=cv, scoring="accuracy")
        cv_rows.append({
            "Classifier": name,
            "Mean_CV_Accuracy": float(np.mean(scores)),
            "Std_CV_Accuracy": float(np.std(scores, ddof=1)),
        })

    # Diagnostic check: unscaled Logistic Regression & KNN to illustrate feature-scale sensitivity
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        unscaled_lr = LogisticRegression(max_iter=200, random_state=42)
        unscaled_lr_acc = float(np.mean(cross_val_score(unscaled_lr, X_dev, y_dev, cv=cv, scoring="accuracy")))
        lr_warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    unscaled_knn_acc = float(np.mean(cross_val_score(KNeighborsClassifier(n_neighbors=5), X_dev, y_dev, cv=cv, scoring="accuracy")))

    cv_df = pd.DataFrame(cv_rows).sort_values("Mean_CV_Accuracy", ascending=False).reset_index(drop=True)
    print("5-Fold Stratified CV Results (Development Split):")
    print(cv_df.to_string(index=False))
    print(
        f"\nScaling Observation: Unscaled KNN CV accuracy drops to {unscaled_knn_acc:.4f} "
        f"(vs {cv_df.loc[cv_df['Classifier']=='KNN (k=5, Scaled)', 'Mean_CV_Accuracy'].iloc[0]:.4f} scaled) "
        f"because 'proline' spans ~278-1680 while 'nonflavanoid_phenols' spans ~0.13-0.66; "
        f"unscaled LogisticRegression(max_iter=200) CV={unscaled_lr_acc:.4f} (ConvergenceWarning={lr_warned})."
    )

    # Select best classifier pipeline, fit on full development set, and report on held-out examples
    best_clf_name = cv_df.iloc[0]["Classifier"]
    best_pipe = pipelines[best_clf_name]
    best_pipe.fit(X_dev, y_dev)
    heldout_preds = best_pipe.predict(X_heldout)
    heldout_acc = float(accuracy_score(y_heldout, heldout_preds))
    cm = confusion_matrix(y_heldout, heldout_preds)

    print(f"\nSelected Classifier: {best_clf_name}")
    print(f"Held-out Test Accuracy (n={len(X_heldout)}): {heldout_acc:.4f}")
    print("\nHeld-out Classification Report:")
    print(classification_report(y_heldout, heldout_preds, target_names=wine.target_names, digits=4))
    print("Sample Held-out Predictions (first 5 rows):")
    for idx in range(5):
        true_lbl = wine.target_names[y_heldout[idx]]
        pred_lbl = wine.target_names[heldout_preds[idx]]
        print(f"  Sample {idx + 1}: true={true_lbl}, predicted={pred_lbl}")

    plot_classification_comparison(cv_df, cm, wine.target_names, best_clf_name, CLF_PLOT_PATH)

    return {
        "cv_df": cv_df,
        "best_clf_name": best_clf_name,
        "best_pipe": best_pipe,
        "heldout_acc": heldout_acc,
        "unscaled_knn_acc": unscaled_knn_acc,
    }


def plot_classification_comparison(
    cv_df: pd.DataFrame,
    cm: np.ndarray,
    target_names: np.ndarray,
    best_name: str,
    output_path: Path,
) -> None:
    """Plot 5-fold CV accuracy comparison and held-out confusion matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: CV Accuracy bars
    ax0 = axes[0]
    bars = ax0.bar(cv_df["Classifier"], cv_df["Mean_CV_Accuracy"], yerr=cv_df["Std_CV_Accuracy"], capsize=5, color="#2b6cb0", edgecolor="#1a365d")
    ax0.set_ylim(0.85, 1.04)
    ax0.set_title("Wine Dataset 5-Fold CV Accuracy (Scaled Pipelines)", fontsize=11.5, fontweight="bold")
    ax0.set_ylabel("Mean CV Accuracy")
    ax0.tick_params(axis="x", rotation=15)
    ax0.grid(axis="y", linestyle="--", alpha=0.45)
    for bar, err in zip(bars, cv_df["Std_CV_Accuracy"]):
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width() / 2, h + err + 0.005, f"{h:.4f}", ha="center", va="bottom", fontsize=9)

    # Right: Held-out confusion matrix
    ax1 = axes[1]
    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_title(f"Held-out Confusion Matrix\n({best_name})", fontsize=11, fontweight="bold")
    ax1.set_xticks(range(len(target_names)))
    ax1.set_yticks(range(len(target_names)))
    ax1.set_xticklabels(target_names)
    ax1.set_yticklabels(target_names)
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved classification plot to: {output_path.name}")


def run_tests(reg_out: dict, clf_out: dict) -> None:
    """Run normal, boundary, and software-regression assertions."""
    print("\n=== RUNNING AUTOMATED TESTS ===")
    best_reg = reg_out["best_model"]
    val_df = reg_out["val_df"]

    # Normal case 1: Polynomial deg=2 outperforms DummyRegressor on synthetic curve
    dummy_rmse = float(val_df.loc[val_df["Model"] == "Dummy (Mean)", "Val_RMSE"].iloc[0])
    poly_rmse = float(val_df.loc[val_df["Model"] == "Polynomial (deg=2)", "Val_RMSE"].iloc[0])
    assert poly_rmse < dummy_rmse, "Polynomial model must outperform DummyRegressor."
    assert reg_out["heldout_r2"] > 0.90, "Selected regressor should generalize well on held-out synthetic points."
    print("PASS [Normal]: Selected polynomial regressor outperforms Dummy baseline and generalizes on held-out points.")

    # Normal case 2: Wine scaled classifiers exceed 95% CV and held-out accuracy
    assert (clf_out["cv_df"]["Mean_CV_Accuracy"] >= 0.95).all()
    assert clf_out["heldout_acc"] >= 0.94
    assert clf_out["unscaled_knn_acc"] < clf_out["cv_df"]["Mean_CV_Accuracy"].min()
    print("PASS [Normal]: Scaled wine classifiers achieve >=95% CV accuracy and outperform unscaled KNN.")

    # Boundary case 1: Empty input rejected cleanly
    try:
        safe_predict_score(best_reg, [])
        raise AssertionError("Empty input should raise ValueError.")
    except ValueError:
        print("PASS [Boundary]: Empty prediction input rejected cleanly with ValueError.")

    # Boundary case 2: Single item and zero input supported
    single_pred = safe_predict_score(best_reg, [5.0])
    zero_pred = safe_predict_score(best_reg, [0.0])
    assert single_pred.shape == (1,) and zero_pred.shape == (1,)
    print(f"PASS [Boundary]: Single-item (5.0 -> {single_pred[0]:.2f}) and zero (0.0 -> {zero_pred[0]:.2f}) predictions succeeded.")

    # Boundary case 3: Negative hours rejected cleanly
    try:
        safe_predict_score(best_reg, [-2.5])
        raise AssertionError("Negative study hours should raise ValueError.")
    except ValueError:
        print("PASS [Boundary]: Negative numeric input (-2.5) rejected cleanly with ValueError.")

    # Boundary & Regression case 4: Duplicate rows in training data do not crash pipeline
    X_syn, y_syn = make_synthetic_regression_data()
    X_dup = np.vstack([X_syn, X_syn[:2]])
    y_dup = np.concatenate([y_syn, y_syn[:2]])
    dup_pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("reg", LinearRegression()),
    ]).fit(X_dup, y_dup)
    assert safe_predict_score(dup_pipe, [4.0]).shape == (1,)
    print("PASS [Regression/Boundary]: Duplicate rows handled cleanly and pipeline predictions remain deterministic.")


def main() -> None:
    """Run Week 3 regression and classification comparisons plus test suite."""
    reg_out = evaluate_regression_models()
    clf_out = evaluate_classification_models()
    run_tests(reg_out, clf_out)


if __name__ == "__main__":
    main()
