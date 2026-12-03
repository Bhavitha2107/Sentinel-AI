
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "motion_fall_model.joblib"
FEATURES_PATH = BASE_DIR / "models" / "motion_feature_names.json"
DATA_PATH = BASE_DIR / "motion_dataset_preparation_report.csv"
EVALUATION_PATH = BASE_DIR / "models" / "motion_evaluation_predictions.csv"
OUTPUT_PATH = BASE_DIR / "models" / "motion_robustness_audit.json"


def main():
    required = [
        MODEL_PATH,
        FEATURES_PATH,
        DATA_PATH,
        EVALUATION_PATH,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    model = joblib.load(MODEL_PATH)
    feature_names = json.loads(
        FEATURES_PATH.read_text(encoding="utf-8")
    )
    data = pd.read_csv(DATA_PATH)
    predictions = pd.read_csv(EVALUATION_PATH)

    print("=" * 60)
    print("MOTION MODEL ROBUSTNESS AUDIT")
    print("=" * 60)

    print("\nDataset shape:", data.shape)
    print("Feature count:", len(feature_names))
    print("Volunteer count:", data["volunteer"].nunique())
    print("\nLabels:")
    print(data["label"].value_counts().to_string())

    # Check that the evaluation file represents the expected
    # volunteer-held-out test set.
    print("\nEvaluation prediction rows:", len(predictions))

    if "volunteer" in predictions.columns:
        print("Test volunteers:")
        print(
            sorted(
                predictions["volunteer"]
                .astype(str)
                .unique()
                .tolist()
            )
        )

    if "correct" in predictions.columns:
        print("\nAccuracy by volunteer:")
        print(
            predictions.groupby("volunteer")["correct"]
            .agg(["count", "mean"])
            .rename(columns={"count": "samples", "mean": "accuracy"})
            .to_string()
        )

    # Check for duplicated feature rows and contradictory labels.
    X = data[feature_names].replace([np.inf, -np.inf], np.nan)
    y = data["label"].astype(str)

    duplicate_feature_rows = X.duplicated(keep=False)
    duplicate_groups = 0
    contradictory_duplicate_rows = 0

    if duplicate_feature_rows.any():
        duplicate_data = data.loc[duplicate_feature_rows, ["label"]].copy()
        duplicate_data["feature_key"] = (
            X.loc[duplicate_feature_rows]
            .fillna("<MISSING>")
            .astype(str)
            .agg("|".join, axis=1)
        )
        label_counts = duplicate_data.groupby("feature_key")["label"].nunique()
        duplicate_groups = int(len(label_counts))
        contradictory_duplicate_rows = int(
            label_counts.gt(1).sum()
        )

    print("\nExact duplicate feature rows:", int(duplicate_feature_rows.sum()))
    print("Duplicate feature groups:", duplicate_groups)
    print("Groups with conflicting labels:", contradictory_duplicate_rows)

    # Feature importance for a RandomForestClassifier pipeline.
    classifier = model
    if hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier", model)

    importance_rows = []
    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        if len(importances) == len(feature_names):
            importance_rows = sorted(
                [
                    {
                        "feature": name,
                        "importance": float(value),
                    }
                    for name, value in zip(feature_names, importances)
                ],
                key=lambda item: item["importance"],
                reverse=True,
            )

            print("\nTop 20 features:")
            for item in importance_rows[:20]:
                print(
                    f"{item['importance']:.6f}  "
                    f"{item['feature']}"
                )
        else:
            print("\nWARNING: importance count does not match feature names.")
    else:
        print("\nFeature importance is unavailable for this model.")

    # Report potentially suspicious metadata columns if present.
    suspicious_names = [
        name for name in data.columns
        if any(token in name.lower() for token in (
            "label", "volunteer", "activity_code",
            "activity_folder", "test_folder"
        ))
    ]

    result = {
        "model_path": str(MODEL_PATH),
        "dataset_rows": int(len(data)),
        "feature_count": int(len(feature_names)),
        "volunteer_count": int(data["volunteer"].nunique()),
        "label_counts": {
            str(key): int(value)
            for key, value in y.value_counts().items()
        },
        "evaluation_rows": int(len(predictions)),
        "duplicate_feature_rows": int(duplicate_feature_rows.sum()),
        "duplicate_feature_groups": duplicate_groups,
        "duplicate_groups_with_conflicting_labels":
            contradictory_duplicate_rows,
        "metadata_columns_present": suspicious_names,
        "top_20_feature_importances": importance_rows[:20],
        "warning": (
            "This is a screening audit, not proof that data leakage "
            "is present or absent. Correlated recordings, activity-specific "
            "patterns, and subject-independent generalization need further tests."
        ),
    }

    OUTPUT_PATH.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nSaved audit report:", OUTPUT_PATH)
    print("\nAudit complete. No model or dataset was modified.")


if __name__ == "__main__":
    main()
