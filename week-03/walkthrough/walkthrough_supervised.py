"""Week 3 Walkthrough Reproduction: Baseline Supervised Classification & Regression."""

import numpy as np
from sklearn.datasets import load_iris, load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def run_walkthrough() -> None:
    """Reproduce baseline supervised learning workflow on built-in datasets."""
    print("=== WALKTHROUGH PART A: CLASSIFICATION (IRIS) ===")
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.25, stratify=iris.target, random_state=42
    )
    clf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    clf_pipe.fit(X_train, y_train)
    preds = clf_pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Iris train={len(X_train)}, test={len(X_test)}, LogisticRegression Accuracy={acc:.4f}")

    print("\n=== WALKTHROUGH PART B: REGRESSION (DIABETES SINGLE FEATURE) ===")
    diabetes = load_diabetes()
    # Use BMI feature (column 2) for simple 1D baseline comparison
    X_d = diabetes.data[:, [2]]
    y_d = diabetes.target
    Xd_train, Xd_test, yd_train, yd_test = train_test_split(
        X_d, y_d, test_size=0.25, random_state=42
    )
    dummy = DummyRegressor(strategy="mean").fit(Xd_train, yd_train)
    lin = LinearRegression().fit(Xd_train, yd_train)

    for name, model in [("DummyRegressor", dummy), ("LinearRegression", lin)]:
        pred = model.predict(Xd_test)
        rmse = float(np.sqrt(mean_squared_error(yd_test, pred)))
        r2 = float(r2_score(yd_test, pred))
        print(f"{name:18s} -> RMSE={rmse:.4f}, R2={r2:.4f}")


if __name__ == "__main__":
    run_walkthrough()
