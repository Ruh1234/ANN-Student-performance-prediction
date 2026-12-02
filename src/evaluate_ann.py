import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
from tensorflow import keras


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, R2, and tolerance-based accuracy."""
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_errors))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    within_5 = float(np.mean(abs_errors <= 5.0))
    within_10 = float(np.mean(abs_errors <= 10.0))
    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "within_5_pts": within_5,
        "within_10_pts": within_10,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Convert continuous scores to binary classes at threshold and compute metrics."""
    actual_pos = y_true >= threshold
    pred_pos = y_pred >= threshold

    tp = int(np.sum(actual_pos & pred_pos))
    fp = int(np.sum((~actual_pos) & pred_pos))
    tn = int(np.sum((~actual_pos) & (~pred_pos)))
    fn = int(np.sum(actual_pos & (~pred_pos)))

    total = len(y_true)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )

    return {
        "threshold": threshold,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def unscale_features(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Restore original feature scale from standardized test data using scaler metadata."""
    restored = df.copy()
    for col, stats in metadata["scaler"].items():
        restored[col] = np.round(restored[col] * stats["std"] + stats["mean"], 2)
    return restored


def main() -> None:
    """Evaluate saved Keras ANN model and save actual vs. predicted score comparison."""
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"

    metadata = json.loads((processed_dir / "scaler_params.json").read_text(encoding="utf-8"))
    feature_cols = metadata["feature_columns"]
    target_col = metadata["target_column"]

    test_df = pd.read_csv(processed_dir / "test.csv")
    x_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_true = test_df[target_col].to_numpy(dtype=np.float64)

    model = keras.models.load_model(models_dir / "student_ann.keras")
    raw_pred = model.predict(x_test, verbose=0).reshape(-1).astype(np.float64)
    y_pred = np.clip(raw_pred, 0.0, 100.0)

    reg = compute_regression_metrics(y_true, y_pred)
    print("=== Regression Metrics (Test Set, n=100) ===")
    print(f"  MSE:             {reg['mse']:.4f}")
    print(f"  RMSE:            {reg['rmse']:.4f}")
    print(f"  MAE:             {reg['mae']:.4f}")
    print(f"  R2 Score:        {reg['r2']:.4f}")
    print(f"  Within +-5 pts:  {reg['within_5_pts'] * 100:.1f}%")
    print(f"  Within +-10 pts: {reg['within_10_pts'] * 100:.1f}%")

    print("\n=== Classification Metrics via Score Thresholding ===")
    for label, threshold in [("Pass/Fail (>= 60)", 60.0), ("High Score (>= 70)", 70.0)]:
        cls = compute_classification_metrics(y_true, y_pred, threshold)
        print(f"\n  [{label}]")
        print(f"    Accuracy:  {cls['accuracy'] * 100:.2f}%")
        print(f"    Precision: {cls['precision'] * 100:.2f}%")
        print(f"    Recall:    {cls['recall'] * 100:.2f}%")
        print(f"    F1-Score:  {cls['f1_score'] * 100:.2f}%")
        print(
            f"    Confusion Matrix -> TP: {cls['tp']}, FP: {cls['fp']}, "
            f"TN: {cls['tn']}, FN: {cls['fn']}"
        )

    comparison_df = unscale_features(test_df[feature_cols], metadata)
    comparison_df["actual_score"] = np.round(y_true, 2)
    comparison_df["predicted_score"] = np.round(y_pred, 2)
    comparison_df["error_pred_minus_actual"] = np.round(y_pred - y_true, 2)
    comparison_df["abs_error"] = np.round(np.abs(y_pred - y_true), 2)
    comparison_df["actual_pass_60"] = (y_true >= 60.0).astype(int)
    comparison_df["predicted_pass_60"] = (y_pred >= 60.0).astype(int)

    output_csv = models_dir / "test_predictions.csv"
    comparison_df.to_csv(output_csv, index=False)

    print(f"\nFull comparison saved to: {output_csv}")
    print("\n=== Actual vs. Predicted Exam Scores (First 20 Test Students) ===")
    preview_cols = [
        "actual_score",
        "predicted_score",
        "error_pred_minus_actual",
        "abs_error",
        "actual_pass_60",
        "predicted_pass_60",
    ]
    print(comparison_df[preview_cols].head(20).to_string(index=True))


if __name__ == "__main__":
    main()
