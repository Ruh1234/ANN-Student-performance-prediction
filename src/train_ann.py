import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, and R2 regression metrics."""
    errors = y_true - y_pred
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def load_processed_splits(
    processed_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load preprocessed train/test CSVs and scaler metadata."""
    metadata = json.loads((processed_dir / "scaler_params.json").read_text(encoding="utf-8"))
    feature_cols = metadata["feature_columns"]
    target_col = metadata["target_column"]

    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    x_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_df[[target_col]].to_numpy(dtype=np.float32)
    x_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df[[target_col]].to_numpy(dtype=np.float32)
    return x_train, y_train, x_test, y_test, metadata


def build_ann_model(
    input_dim: int,
    hidden_units: tuple[int, ...] = (32, 16),
    l2_reg: float = 1e-3,
    learning_rate: float = 0.01,
    total_decay_steps: int = 2600,
) -> keras.Model:
    """Build and compile a Keras Sequential ANN for regression."""
    model = keras.Sequential(name="student_performance_ann")
    model.add(keras.Input(shape=(input_dim,), name="input_layer"))

    for idx, units in enumerate(hidden_units, start=1):
        model.add(
            layers.Dense(
                units=units,
                activation="relu",
                kernel_initializer="he_normal",
                kernel_regularizer=regularizers.l2(l2_reg),
                name=f"hidden_layer_{idx}",
            )
        )

    model.add(layers.Dense(units=1, activation="linear", name="output_layer"))

    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=learning_rate,
        decay_steps=total_decay_steps,
        alpha=0.05,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        loss="mse",
        metrics=[
            keras.metrics.RootMeanSquaredError(name="rmse"),
            keras.metrics.MeanAbsoluteError(name="mae"),
        ],
    )
    return model


def main() -> None:
    """Train and evaluate the Keras/TensorFlow ANN on preprocessed splits."""
    keras.utils.set_random_seed(42)

    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_test, y_test, metadata = load_processed_splits(processed_dir)
    input_dim = x_train.shape[1]

    epochs = 250
    batch_size = 32
    steps_per_epoch = int(np.ceil(len(x_train) / batch_size))
    hidden_units = (32, 16)

    model = build_ann_model(
        input_dim=input_dim,
        hidden_units=hidden_units,
        l2_reg=1e-3,
        learning_rate=0.01,
        total_decay_steps=epochs * steps_per_epoch,
    )

    print(f"TensorFlow version: {tf.__version__}")
    print(f"Training samples: {x_train.shape[0]} | Test samples: {x_test.shape[0]}\n")
    model.summary()

    print("\nTraining model...")
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    train_pred = model.predict(x_train, verbose=0)
    test_pred = model.predict(x_test, verbose=0)
    train_metrics = compute_metrics(y_train, train_pred)
    test_metrics = compute_metrics(y_test, test_pred)

    model_path = models_dir / "student_ann.keras"
    model.save(model_path)

    metrics_path = models_dir / "metrics.json"
    metrics_payload = {
        "framework": "tensorflow/keras",
        "tensorflow_version": tf.__version__,
        "architecture": [input_dim, *hidden_units, 1],
        "features": metadata["feature_columns"],
        "target": metadata["target_column"],
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\nFinal Evaluation:")
    print(
        f"  Train -> RMSE: {train_metrics['rmse']:.4f}, "
        f"MAE: {train_metrics['mae']:.4f}, R2: {train_metrics['r2']:.4f}"
    )
    print(
        f"  Test  -> RMSE: {test_metrics['rmse']:.4f}, "
        f"MAE: {test_metrics['mae']:.4f}, R2: {test_metrics['r2']:.4f}"
    )

    print(f"\nModel saved to:   {model_path}")
    print(f"Metrics saved to: {metrics_path}")

    print("\nSample Test Predictions (first 10 students):")
    clipped_pred = np.clip(test_pred[:10, 0], 0.0, 100.0)
    comparison = pd.DataFrame({
        "Actual_Score": np.round(y_test[:10, 0], 2),
        "Predicted_Score": np.round(clipped_pred, 2),
        "Abs_Error": np.round(np.abs(y_test[:10, 0] - clipped_pred), 2),
    })
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
