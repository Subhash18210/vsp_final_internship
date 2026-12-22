"""Week 4 Walkthrough Reproduction: Baseline Decision Tree & Evaluation Metrics."""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def run_walkthrough() -> None:
    """Reproduce baseline Decision Tree training, depth comparison, and metric checks."""
    print("=== WALKTHROUGH PART A: DECISION TREE ON IRIS ===")
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.25, stratify=iris.target, random_state=42
    )

    for depth in [1, 3, None]:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
        train_acc = accuracy_score(y_train, clf.predict(X_train))
        test_acc = accuracy_score(y_test, clf.predict(X_test))
        test_f1 = f1_score(y_test, clf.predict(X_test), average="macro")
        print(f"max_depth={str(depth):4s} -> train_acc={train_acc:.4f}, test_acc={test_acc:.4f}, macro_f1={test_f1:.4f}")

    best_clf = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
    preds = best_clf.predict(X_test)
    print("\nConfusion Matrix (Iris, max_depth=3):")
    print(confusion_matrix(y_test, preds))
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=iris.target_names, digits=4))

    print("=== WALKTHROUGH PART B: SMALL NUMERIC REGRESSION METRICS ===")
    y_true = np.array([10.0, 15.0, 20.0, 25.0, 30.0])
    y_pred = np.array([11.0, 14.0, 19.5, 27.0, 28.5])
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    print(f"y_true={y_true.tolist()}, y_pred={y_pred.tolist()}")
    print(f"MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")


if __name__ == "__main__":
    run_walkthrough()
