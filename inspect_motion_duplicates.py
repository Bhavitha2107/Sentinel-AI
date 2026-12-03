
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "motion_dataset_preparation_report.csv"
FEATURES_PATH = BASE_DIR / "models" / "motion_feature_names.json"

import json

data = pd.read_csv(DATA_PATH)
features = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))

# Find feature rows that occur more than once.
duplicate_mask = data[features].duplicated(keep=False)
duplicates = data.loc[duplicate_mask].copy()

metadata = [
    col for col in [
        "label",
        "volunteer",
        "activity_code",
        "activity_folder",
        "test_folder",
    ]
    if col in duplicates.columns
]

print("=" * 60)
print("DUPLICATE MOTION SAMPLE INSPECTION")
print("=" * 60)

print("\nRows involved in duplicates:", len(duplicates))

if duplicates.empty:
    print("No duplicate feature rows found.")
else:
    print("\nDuplicate rows by label:")
    print(duplicates["label"].value_counts().to_string())

    if "volunteer" in duplicates.columns:
        print("\nDuplicate rows by volunteer:")
        print(
            duplicates.groupby("volunteer")
            .size()
            .sort_values(ascending=False)
            .to_string()
        )

    if "activity_code" in duplicates.columns:
        print("\nDuplicate rows by activity code:")
        print(
            duplicates.groupby(["activity_code", "label"])
            .size()
            .sort_values(ascending=False)
            .head(20)
            .to_string()
        )

    print("\nFirst 20 duplicate rows and their metadata:")
    print(
        duplicates[metadata]
        .head(20)
        .to_string(index=False)
    )

    # Save a separate diagnostic CSV for closer inspection.
    output = BASE_DIR / "motion_duplicate_inspection.csv"
    duplicates[metadata].to_csv(output, index=False)
    print("\nSaved metadata inspection:", output)

print("\nInspection complete. No model or dataset was modified.")
