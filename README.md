# ANN Student Performance Prediction

An end-to-end machine learning project that generates synthetic student academic data, preprocesses it without data leakage, and trains an Artificial Neural Network (ANN) with **TensorFlow / Keras** to predict `final_exam_score` (`0–100`).

---

## Project Structure

```text
ANN Student performance prediction/
├── data/
│   ├── student_performance.csv        # Raw synthetic dataset (500 rows)
│   └── processed/
│       ├── train.csv                  # Standardized 80% training split (400 rows)
│       ├── test.csv                   # Standardized 20% test split (100 rows)
│       └── scaler_params.json         # Training mean/std, feature lists, split sizes
├── models/
│   ├── student_ann.keras              # Trained TensorFlow/Keras ANN model
│   ├── metrics.json                   # Train and test regression metrics
│   └── test_predictions.csv           # Side-by-side actual vs. predicted test scores
├── src/
│   ├── generate_data.py               # Synthetic data generation script
│   ├── preprocess_data.py             # Cleaning, 80/20 splitting, and scaling
│   ├── train_ann.py                   # Keras ANN definition, training, and saving
│   └── evaluate_ann.py                # Regression, tolerance, and thresholded metrics
└── README.md
```

---

## Dataset Overview

`src/generate_data.py` creates **500** student records (`seed=42`, rounded to 2 decimal places) with 5 input features and 1 continuous target:

| Column | Type | Range / Distribution | Role in Underlying Formula |
| --- | --- | --- | --- |
| `study_hours_per_week` | Continuous | `Uniform(2, 30)` | Diminishing returns (`100 * (1 - exp(-study_hours / 12))`, weight `0.30`) |
| `attendance_percentage` | Continuous | `Uniform(40, 100)` | Linear effect (weight `0.08`) |
| `previous_exam_score` | Continuous | `Normal(65, 15)` clipped to `[20, 100]` | Primary predictor (weight `0.42`) |
| `sleep_hours_per_night` | Continuous | `Normal(7.5, 1.2)` clipped to `[4, 10]` | Optimal at 8 hrs (`clip(100 - 12 * \|sleep - 8\|, 0, 100)`, weight `0.08`) |
| `attends_tutoring` | Binary (`0`/`1`) | `Binomial(1, 0.4)` | Additive bonus (`+2.5` when `1`) |
| `final_exam_score` | Continuous Target | Clipped to `[0, 100]` | Weighted combination + intercept `8` + `Normal(0, 8)` noise |

> **Note:** Because the dataset includes Gaussian noise with standard deviation `8.0`, the theoretical irreducible RMSE floor is approximately `8.0`.

---

## Preprocessing Pipeline

`src/preprocess_data.py` prepares the data for neural network training:

1. **Validation & Cleaning:** Verifies all expected columns exist, imputes any missing values (median for numeric columns, mode for binary), and drops duplicate rows.
2. **Train/Test Split (80/20):** Shuffles (`seed=42`) and splits the dataset into **400 training** rows and **100 test** rows **before** fitting any scaler to avoid data leakage.
3. **Standardization:** Applies z-score scaling `(x - mean) / std` to the 4 continuous numeric features using statistics computed exclusively on the training set:
   - `study_hours_per_week`: `mean = 16.1812`, `std = 8.3478`
   - `attendance_percentage`: `mean = 69.0536`, `std = 16.9475`
   - `previous_exam_score`: `mean = 66.9866`, `std = 14.7342`
   - `sleep_hours_per_night`: `mean = 7.5828`, `std = 1.1847`
4. **Binary & Target Handling:** Keeps `attends_tutoring` as `0`/`1` and `final_exam_score` in its original `0–100` scale.
5. **Artifacts:** Saves `data/processed/train.csv`, `data/processed/test.csv`, and `data/processed/scaler_params.json`.

---

## ANN Architecture & Training

`src/train_ann.py` builds a compact fully-connected feed-forward neural network (`student_performance_ann`) using **TensorFlow 2.22.0** and **Keras 3.15.1**:

```text
Input Layer (5 features)
   └─▶ Hidden Layer 1: Dense(32, activation="relu", he_normal, L2=1e-3)   [192 params]
          └─▶ Hidden Layer 2: Dense(16, activation="relu", he_normal, L2=1e-3)   [528 params]
                 └─▶ Output Layer: Dense(1, activation="linear")                  [17 params]
```

- **Total Trainable Parameters:** `737` (sized appropriately for 400 training rows to learn non-linear patterns without overfitting).
- **Loss Function:** Mean Squared Error (`mse`)
- **Optimizer & Schedule:** `Adam` with `CosineDecay` (`initial_learning_rate=0.01`, `alpha=0.05`)
- **Training Configuration:** `250` epochs, `batch_size=32`, fixed random seed (`42`)

---

## Evaluation & Results

### Regression Performance (`src/train_ann.py` & `src/evaluate_ann.py`)

| Split | Samples | MSE | RMSE | MAE | R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Train** | 400 | 49.9480 | 7.0674 | 5.6961 | 0.6586 |
| **Test** | 100 | 58.3424 | 7.6382 | 6.0912 | 0.5970 |

### Tolerance Accuracy (Test Set)
- **Within ±5 points:** `52.0%`
- **Within ±10 points:** `85.0%`

### Classification Metrics via Score Thresholding (Test Set)
Since `final_exam_score` is continuous, classification metrics are computed by converting actual and predicted scores into binary labels at chosen thresholds:

| Threshold | Accuracy | Precision | Recall | F1-Score | Confusion Matrix (`TP / FP / TN / FN`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Pass/Fail (`>= 60`)** | 86.00% | 88.16% | 93.06% | 90.54% | `67 / 9 / 19 / 5` |
| **High Score (`>= 70`)** | 77.00% | 81.82% | 70.59% | 75.79% | `36 / 8 / 41 / 15` |

A complete student-by-student comparison (including unscaled input features, `actual_score`, `predicted_score`, `error_pred_minus_actual`, `abs_error`, and `>= 60` pass flags) is exported to `models/test_predictions.csv`.

---

## Setup & Usage

### Prerequisites
- Python 3.x (tested on Python 3.14)
- Required packages:
  ```powershell
  py -m pip install numpy pandas tensorflow
  ```

### Run the Pipeline
Execute all scripts from the project root directory:

```powershell
# 1. Generate raw synthetic data
py src/generate_data.py

# 2. Clean, split (80/20), and standardize features
py src/preprocess_data.py

# 3. Train and save the Keras ANN model
py src/train_ann.py

# 4. Evaluate metrics and export actual vs. predicted comparison
py src/evaluate_ann.py
```
