import json
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "study_hours_per_week",
    "attendance_percentage",
    "previous_exam_score",
    "sleep_hours_per_night",
]
BINARY_FEATURES = ["attends_tutoring"]
FEATURE_COLUMNS = NUMERIC_FEATURES + BINARY_FEATURES
TARGET_COLUMN = "final_exam_score"


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """Load raw student performance CSV and handle missing or duplicate rows."""
    df = pd.read_csv(csv_path)

    expected_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected_columns - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns: {sorted(missing_cols)}")

    missing_count = int(df.isna().sum().sum())
    if missing_count > 0:
        for col in NUMERIC_FEATURES + [TARGET_COLUMN]:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        for col in BINARY_FEATURES:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].mode()[0])

    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    print(f"Loaded {len(df)} rows from {csv_path}")
    print(f"Missing values handled: {missing_count}")
    print(f"Duplicate rows removed: {duplicate_count}")
    return df


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shuffle and split DataFrame into train and test sets."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(df))

    n_train = int(len(df) * train_ratio)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    return train_df, test_df


def fit_standard_scaler(train_df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    """Compute per-column mean and standard deviation from training data only."""
    means = train_df[columns].mean()
    stds = train_df[columns].std(ddof=0).replace(0.0, 1.0)
    return {
        col: {"mean": float(means[col]), "std": float(stds[col])}
        for col in columns
    }


def apply_standard_scaler(
    df: pd.DataFrame,
    scaler_params: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Standardize specified numeric columns using precomputed training statistics."""
    scaled = df.copy()
    for col, stats in scaler_params.items():
        scaled[col] = (scaled[col] - stats["mean"]) / stats["std"]
    return scaled


def preprocess() -> None:
    """Run the full preprocessing pipeline and save processed datasets and scaler metadata."""
    project_root = Path(__file__).resolve().parents[1]
    raw_path = project_root / "data" / "student_performance.csv"
    output_dir = project_root / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_clean_data(raw_path)

    train_df, test_df = split_dataset(df, train_ratio=0.80, seed=42)

    scaler_params = fit_standard_scaler(train_df, NUMERIC_FEATURES)
    train_scaled = apply_standard_scaler(train_df, scaler_params)
    test_scaled = apply_standard_scaler(test_df, scaler_params)

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    scaler_path = output_dir / "scaler_params.json"

    train_scaled.to_csv(train_path, index=False)
    test_scaled.to_csv(test_path, index=False)

    metadata = {
        "numeric_features": NUMERIC_FEATURES,
        "binary_features": BINARY_FEATURES,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "scaler": scaler_params,
        "split_sizes": {
            "train": len(train_scaled),
            "test": len(test_scaled),
        },
    }
    scaler_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nPreprocessing complete!")
    print(f"Train shape: {train_scaled.shape} -> {train_path}")
    print(f"Test shape:  {test_scaled.shape} -> {test_path}")
    print(f"Scaler info: {scaler_path}")

    print("\nTraining scaler parameters (mean / std):")
    for col, stats in scaler_params.items():
        print(f"  {col}: mean={stats['mean']:.4f}, std={stats['std']:.4f}")

    print("\nScaled training set preview:")
    print(train_scaled.head())


if __name__ == "__main__":
    preprocess()
