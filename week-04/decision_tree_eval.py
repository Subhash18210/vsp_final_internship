"""Week 4 Mini-Lab: Model Evaluation & Decision Tree Tuning on Wine Dataset."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


BASE_DIR = Path(__file__).resolve().parent
DEPTH_GRID_PLOT = BASE_DIR / "tree_depth_grid.png"
CM_PLOT = BASE_DIR / "heldout_confusion_matrix.png"


def compute_regression_metrics_safe(y_true: np.ndarray | list, y_pred: np.ndarray | list) -> dict:
    """Compute MAE, MSE, RMSE, and R2 manually & safely (handling boundary inputs)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0 or yp.size == 0:
        raise ValueError("y_true and y_pred cannot be empty.")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Inputs must contain only finite numeric values.")

    errors = yt - yp
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))

    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if yt.size < 2 or ss_tot == 0.0:
        r2 = None
        r2_note = "R2 undefined when N < 2 or y_true has zero variance (division by zero avoided)."
    else:
        ss_res = float(np.sum(errors ** 2))
        r2 = 1.0 - (ss_res / ss_tot)
        r2_note = "OK"

    return {
        "n": int(yt.size),
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "r2_note": r2_note,
    }


def evaluate_wine_decision_trees() -> dict:
    """Run stratified split, shallow vs unrestricted check, depth/leaf grid search, and held-out eval."""
    wine = load_wine()
    X, y = wine.data, wine.target
    feature_names = list(wine.feature_names)
    target_names = list(wine.target_names)
    indices = np.arange(len(X))

    X_dev, X_test, y_dev, y_test, idx_dev, idx_test = train_test_split(
        X, y, indices, test_size=0.20, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("=== PART 1: STRATIFIED SPLIT & SHALLOW VS UNRESTRICTED TREES ===")
    print(f"Dataset : sklearn load_wine ({len(X)} samples, {len(feature_names)} features, classes={target_names})")
    print(f"Split   : Development={len(X_dev)} (80% stratified), Held-out Test={len(X_test)} (20% stratified)")
    print("Note    : Held-out test set is strictly locked during tuning to prevent data leakage and optimistic bias.\n")

    # Compare depths 1, 3, 5, and None (unrestricted) on development folds
    depth_rows = []
    for depth in [1, 3, 5, None]:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
        cv_res = cross_validate(
            clf,
            X_dev,
            y_dev,
            cv=cv,
            scoring={"acc": "accuracy", "f1_macro": "f1_macro"},
            return_train_score=True,
        )
        depth_rows.append({
            "max_depth": "None" if depth is None else str(depth),
            "Train_Acc": round(float(np.mean(cv_res["train_acc"])), 4),
            "Dev_CV_Acc": round(float(np.mean(cv_res["test_acc"])), 4),
            "Train_MacroF1": round(float(np.mean(cv_res["train_f1_macro"])), 4),
            "Dev_CV_MacroF1": round(float(np.mean(cv_res["test_f1_macro"])), 4),
        })

    depth_df = pd.DataFrame(depth_rows)
    print("Shallow vs. Unrestricted Tree Comparison (5-Fold Stratified CV on Development Split):")
    print(depth_df.to_string(index=False))

    # Small depth/leaf-size grid using development folds
    print("\n=== PART 2: SMALL DEPTH & LEAF-SIZE GRID SEARCH (DEVELOPMENT FOLDS) ===")
    param_grid = {
        "max_depth": [1, 3, 5],
        "min_samples_leaf": [1, 3, 5],
    }
    grid = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        cv=cv,
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
        refit="f1_macro",
        return_train_score=True,
    )
    grid.fit(X_dev, y_dev)

    grid_rows = []
    for i, params in enumerate(grid.cv_results_["params"]):
        grid_rows.append({
            "max_depth": params["max_depth"],
            "min_samples_leaf": params["min_samples_leaf"],
            "Mean_Train_F1": round(float(grid.cv_results_["mean_train_f1_macro"][i]), 4),
            "Mean_Dev_F1": round(float(grid.cv_results_["mean_test_f1_macro"][i]), 4),
            "Mean_Dev_Acc": round(float(grid.cv_results_["mean_test_accuracy"][i]), 4),
        })
    grid_df = pd.DataFrame(grid_rows).sort_values(
        ["Mean_Dev_F1", "Mean_Dev_Acc"], ascending=[False, False]
    ).reset_index(drop=True)
    print("Candidate Grid Results (Sorted by Development Macro-F1):")
    print(grid_df.to_string(index=False))

    best_params = grid.best_params_
    best_tree = grid.best_estimator_
    print(f"\nSelected Configuration: {best_params} (Dev CV Macro-F1={grid.best_score_:.4f})")

    # Evaluate selected configuration ONCE on held-out test set
    test_preds = best_tree.predict(X_test)
    test_acc = float(accuracy_score(y_test, test_preds))
    test_macro_f1 = float(f1_score(y_test, test_preds, average="macro"))
    cm = confusion_matrix(y_test, test_preds)
    cm_labeled = pd.DataFrame(
        cm,
        index=[f"True_{c}" for c in target_names],
        columns=[f"Pred_{c}" for c in target_names],
    )

    print("\n=== PART 3: HELD-OUT TEST EVALUATION & ERROR ANALYSIS ===")
    print(f"Held-out Accuracy (n={len(X_test)}): {test_acc:.4f}")
    print(f"Held-out Macro F1 (n={len(X_test)}): {test_macro_f1:.4f}\n")
    print("Labeled Confusion Matrix:")
    print(cm_labeled)
    print("\nPer-Class Precision / Recall / F1:")
    print(classification_report(y_test, test_preds, target_names=target_names, digits=4))

    # Inspect misclassified held-out samples
    mis_idx = np.where(test_preds != y_test)[0]
    print(f"Misclassified Held-out Samples: {len(mis_idx)}")
    for pos in mis_idx:
        true_cls = target_names[y_test[pos]]
        pred_cls = target_names[test_preds[pos]]
        sample = X_test[pos]
        proline_idx = feature_names.index("proline")
        flav_idx = feature_names.index("flavanoids")
        color_idx = feature_names.index("color_intensity")
        print(
            f"  - Held-out row #{pos} (dataset idx={idx_test[pos]}): True={true_cls}, Predicted={pred_cls} | "
            f"proline={sample[proline_idx]:.1f}, flavanoids={sample[flav_idx]:.2f}, color_intensity={sample[color_idx]:.2f}"
        )

    print("\nSelected Decision Tree Rules (truncated top levels):")
    print(export_text(best_tree, feature_names=feature_names, max_depth=3))

    plot_depth_and_grid(depth_df, grid_df, DEPTH_GRID_PLOT)
    plot_confusion_matrix(cm, target_names, best_params, test_acc, test_macro_f1, CM_PLOT)

    return {
        "depth_df": depth_df,
        "grid_df": grid_df,
        "best_params": best_params,
        "best_tree": best_tree,
        "test_acc": test_acc,
        "test_macro_f1": test_macro_f1,
        "misclassified_count": int(len(mis_idx)),
        "idx_dev": idx_dev,
        "idx_test": idx_test,
        "y_dev": y_dev,
        "y_test": y_test,
    }


def evaluate_numeric_regression_example() -> dict:
    """Separately compute regression metrics on a small synthetic numeric example."""
    print("=== PART 4: SEPARATE SMALL NUMERIC REGRESSION METRICS EXAMPLE ===")
    y_true = np.array([12.0, 18.5, 25.0, 31.0, 38.5, 44.0, 50.5, 57.0], dtype=float)
    y_pred = np.array([13.2, 17.8, 26.5, 29.5, 39.0, 42.2, 52.0, 55.5], dtype=float)

    metrics = compute_regression_metrics_safe(y_true, y_pred)
    sk_mae = float(mean_absolute_error(y_true, y_pred))
    sk_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    sk_r2 = float(r2_score(y_true, y_pred))

    print(f"y_true (n={metrics['n']}): {y_true.tolist()}")
    print(f"y_pred (n={metrics['n']}): {y_pred.tolist()}")
    print(f"Manual -> MAE={metrics['mae']:.4f}, MSE={metrics['mse']:.4f}, RMSE={metrics['rmse']:.4f}, R2={metrics['r2']:.4f}")
    print(f"Sklearn-> MAE={sk_mae:.4f}, RMSE={sk_rmse:.4f}, R2={sk_r2:.4f}")
    return {"manual": metrics, "sk_mae": sk_mae, "sk_rmse": sk_rmse, "sk_r2": sk_r2}


def plot_depth_and_grid(depth_df: pd.DataFrame, grid_df: pd.DataFrame, output_path: Path) -> None:
    """Plot Train vs Dev Macro-F1 across depths and the depth x min_samples_leaf grid heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: Train vs Dev Macro-F1 across depths 1, 3, 5, None
    ax0 = axes[0]
    x_pos = np.arange(len(depth_df))
    ax0.plot(x_pos, depth_df["Train_MacroF1"], marker="o", linewidth=2, color="#2b6cb0", label="Mean Train Macro-F1")
    ax0.plot(x_pos, depth_df["Dev_CV_MacroF1"], marker="s", linewidth=2, color="#dd6b20", label="Mean Dev CV Macro-F1")
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(depth_df["max_depth"])
    ax0.set_ylim(0.45, 1.05)
    ax0.set_title("Shallow vs. Unrestricted Tree (Wine Dev CV)", fontsize=11.5, fontweight="bold")
    ax0.set_xlabel("max_depth")
    ax0.set_ylabel("Macro-F1 Score")
    ax0.grid(True, linestyle="--", alpha=0.45)
    ax0.legend()

    # Right: Grid heatmap (max_depth x min_samples_leaf)
    ax1 = axes[1]
    pivot = grid_df.pivot(index="max_depth", columns="min_samples_leaf", values="Mean_Dev_F1")
    im = ax1.imshow(pivot.values, cmap="YlGnBu", vmin=0.55, vmax=1.0)
    ax1.set_title("Grid Search: Dev CV Macro-F1", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(range(len(pivot.columns)))
    ax1.set_xticklabels([f"leaf={c}" for c in pivot.columns])
    ax1.set_yticks(range(len(pivot.index)))
    ax1.set_yticklabels([f"depth={r}" for r in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            color = "white" if val > 0.85 else "black"
            ax1.text(j, i, f"{val:.4f}", ha="center", va="center", color=color, fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved depth & grid plot to: {output_path.name}")


def plot_confusion_matrix(
    cm: np.ndarray,
    target_names: list[str],
    best_params: dict,
    acc: float,
    macro_f1: float,
    output_path: Path,
) -> None:
    """Plot annotated held-out confusion matrix for the selected decision tree."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(
        f"Held-out Wine Confusion Matrix\n"
        f"depth={best_params['max_depth']}, min_samples_leaf={best_params['min_samples_leaf']} "
        f"| Acc={acc:.4f}, Macro-F1={macro_f1:.4f}",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(range(len(target_names)))
    ax.set_yticks(range(len(target_names)))
    ax.set_xticklabels(target_names)
    ax.set_yticklabels(target_names)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix plot to: {output_path.name}")


def run_tests(tree_out: dict, reg_out: dict) -> None:
    """Run normal, boundary, and regression verification checks."""
    print("\n=== RUNNING AUTOMATED TESTS ===")
    depth_df = tree_out["depth_df"]

    # Normal case 1: Depth 1 underfits 3-class wine vs depth 3 and 5; unrestricted hits Train=1.0
    d1_f1 = float(depth_df.loc[depth_df["max_depth"] == "1", "Dev_CV_MacroF1"].iloc[0])
    d3_f1 = float(depth_df.loc[depth_df["max_depth"] == "3", "Dev_CV_MacroF1"].iloc[0])
    unres_train = float(depth_df.loc[depth_df["max_depth"] == "None", "Train_MacroF1"].iloc[0])
    assert d1_f1 < 0.70 and d3_f1 > 0.85, "Depth 3 must substantially outperform depth 1 on 3-class wine."
    assert unres_train == 1.0, "Unrestricted decision tree should reach 1.0 train Macro-F1."
    assert tree_out["test_macro_f1"] >= 0.85, "Selected tree should achieve strong held-out Macro-F1."
    print("PASS [Normal]: Depth 1 underfitting, unrestricted overfitting, and held-out Macro-F1 verified.")

    # Normal case 2: Manual regression metrics match scikit-learn
    m = reg_out["manual"]
    assert np.isclose(m["mae"], reg_out["sk_mae"])
    assert np.isclose(m["rmse"], reg_out["sk_rmse"])
    assert np.isclose(m["r2"], reg_out["sk_r2"])
    print("PASS [Normal]: Manual MAE, RMSE, and R2 match scikit-learn exactly.")

    # Regression/Leakage invariant: Dev and Held-out indices are disjoint and stratified
    assert len(set(tree_out["idx_dev"]) & set(tree_out["idx_test"])) == 0
    assert np.array_equal(np.unique(tree_out["y_dev"]), np.unique(tree_out["y_test"]))
    print("PASS [Regression]: Development and held-out splits are disjoint and preserve all 3 classes.")

    # Boundary case 1: Empty input rejected cleanly
    try:
        compute_regression_metrics_safe([], [])
        raise AssertionError("Empty arrays must raise ValueError.")
    except ValueError:
        print("PASS [Boundary]: Empty input rejected cleanly with ValueError.")

    # Boundary case 2: Single item and constant y_true handle R2 without zero-division error
    single_res = compute_regression_metrics_safe([10.0], [12.0])
    assert single_res["mae"] == 2.0 and single_res["rmse"] == 2.0 and single_res["r2"] is None
    const_res = compute_regression_metrics_safe([5.0, 5.0, 5.0], [4.0, 5.0, 6.0])
    assert const_res["r2"] is None
    print("PASS [Boundary]: Single-item and constant-target inputs safely avoid R2 division by zero.")

    # Boundary case 3: Zero, negative, and duplicate numeric entries handled accurately
    neg_dup = compute_regression_metrics_safe([0.0, -5.0, -5.0, 5.0], [0.0, -4.0, -4.0, 3.0])
    assert np.isclose(neg_dup["mae"], 1.0) and np.isclose(neg_dup["mse"], 1.5)
    print("PASS [Boundary]: Zero, negative, and duplicate numeric entries computed accurately.")


def main() -> None:
    """Run Week 4 decision tree evaluation pipeline, numeric regression check, and tests."""
    tree_out = evaluate_wine_decision_trees()
    reg_out = evaluate_numeric_regression_example()
    run_tests(tree_out, reg_out)


if __name__ == "__main__":
    main()
