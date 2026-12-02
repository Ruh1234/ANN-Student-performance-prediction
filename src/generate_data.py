
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibility
np.random.seed(42)

# Number of students
n = 500

# Generate input features
study_hours = np.random.uniform(2, 30, n)

attendance = np.random.uniform(40, 100, n)

previous_score = np.random.normal(65, 15, n)
previous_score = np.clip(previous_score, 20, 100)

sleep_hours = np.random.normal(7.5, 1.2, n)
sleep_hours = np.clip(sleep_hours, 4, 10)

tutoring = np.random.binomial(1, 0.4, n)

# Transform features into performance-related scores

# Diminishing returns from additional study hours
study_effect = 100 * (1 - np.exp(-study_hours / 12))

# Attendance has a relatively small influence
attendance_effect = attendance

# Previous performance is an important predictor
previous_effect = previous_score

# Sleep has an optimal range around 8 hours
sleep_effect = np.clip(
    100 - 12 * np.abs(sleep_hours - 8), 0, 100
)

# Generate final exam score with natural variation
noise = np.random.normal(0, 8, n)

final_score = (
    0.42 * previous_effect
    + 0.30 * study_effect
    + 0.08 * attendance_effect
    + 0.08 * sleep_effect
    + 2.5 * tutoring
    + 8
    + noise
)

final_score = np.clip(final_score, 0, 100)

# Create DataFrame
df = pd.DataFrame({
    "study_hours_per_week": study_hours,
    "attendance_percentage": attendance,
    "previous_exam_score": previous_score,
    "sleep_hours_per_night": sleep_hours,
    "attends_tutoring": tutoring,
    "final_exam_score": final_score
})

# Round numerical values
df = df.round(2)

# Save dataset
project_root = Path(__file__).resolve().parents[1]
output_path = project_root / "data" / "student_performance.csv"

output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print("Dataset generated successfully!")
print("Shape:", df.shape)
print("Saved to:", output_path)

print("\nDataset preview:")
print(df.head())

print("\nDataset statistics:")
print(df.describe())
