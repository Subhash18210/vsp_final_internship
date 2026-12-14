"""Baseline Walkthrough Reproduction: Statistics, Vectors, and Gradient Descent."""

import numpy as np


def run_walkthrough() -> None:
    """Reproduce the baseline statistics and gradient descent walkthrough."""
    # Supplied baseline sample vectors
    study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
    quiz_marks = np.array([42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0], dtype=float)

    mean_h = float(np.mean(study_hours))
    median_h = float(np.median(study_hours))
    pop_var_h = float(np.var(study_hours, ddof=0))
    sample_var_h = float(np.var(study_hours, ddof=1))
    pop_std_h = float(np.std(study_hours, ddof=0))
    sample_std_h = float(np.std(study_hours, ddof=1))

    dot_val = float(np.dot(study_hours, quiz_marks))
    sample_cov = float(np.cov(study_hours, quiz_marks, ddof=1)[0, 1])
    corr_val = float(np.corrcoef(study_hours, quiz_marks)[0, 1])

    print("=== WALKTHROUGH BASELINE REPRODUCTION ===")
    print(f"study_hours = {study_hours.tolist()}")
    print(f"quiz_marks  = {quiz_marks.tolist()}")
    print(
        f"Mean={mean_h:.4f}, Median={median_h:.4f}, "
        f"Pop Var (ddof=0)={pop_var_h:.4f}, Sample Var (ddof=1)={sample_var_h:.4f}"
    )
    print(f"Pop Std={pop_std_h:.4f}, Sample Std={sample_std_h:.4f}")
    print(f"Dot Product = {dot_val:.4f} | Sample Covariance = {sample_cov:.4f} | Pearson r = {corr_val:.4f}")

    # Baseline gradient descent: y_hat = w * x + b, MSE loss
    w, b = 0.0, 0.0
    lr = 0.01
    n = len(study_hours)
    losses = []
    for _ in range(100):
        y_pred = w * study_hours + b
        err = y_pred - quiz_marks
        loss = float(np.mean(err ** 2))
        losses.append(loss)
        dw = float((2.0 / n) * np.dot(err, study_hours))
        db = float((2.0 / n) * np.sum(err))
        w -= lr * dw
        b -= lr * db

    print(
        f"Gradient Descent (lr={lr}, 100 iters): "
        f"initial_loss={losses[0]:.4f} -> final_loss={losses[-1]:.4f}, w={w:.4f}, b={b:.4f}"
    )


if __name__ == "__main__":
    run_walkthrough()
