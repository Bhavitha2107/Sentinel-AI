from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit

# --------------------------------------------------
# Configuration
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "motion_fall_model.joblib"
FEATURES_PATH = BASE_DIR / "models" / "motion_feature_names.json"
DATA_REPORT_PATH = BASE_DIR / "motion_dataset_preparation_report.csv"
TRAIN_METRICS_PATH = BASE_DIR / "models" / "motion_model_metrics.json"

OUTPUT_JSON_PATH = BASE_DIR / "models" / "motion_evaluation_report.json"
OUTPUT_CSV_PATH = BASE_DIR / "models" / "motion_evaluation_predictions.csv"

LABEL_ORDER = ["daily_activity", "fall"]
RANDOM_STATE = 42
TEST_SIZE = 0.25

def main():
    report_path = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DATA_REPORT_PATH

    print("=" * 64)
    print("REAL-DATA MOTION MODEL EVALUATION")
    print("=" * 64)
    print("Model:", MODEL_PATH)
    print("Dataset report:", report_path)

    for path in (MODEL_PATH, FEATURES_PATH, report_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}\n"
                "Make sure training has completed and the dataset preparation "
                "CSV and model files are in the CAPSTONE project."
            )

    model = joblib.load(MODEL_PATH)
    feature_names = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
    data = pd.read_csv(report_path)

    required_metadata = {"label", "volunteer"}
    missing_metadata = required_metadata - set(data.columns)
    if missing_metadata:
        raise ValueError(f"Dataset report is missing columns: {sorted(missing_metadata)}")

    missing_features = [name for name in feature_names if name not in data.columns]
    if missing_features:
        raise ValueError(
            "Dataset report is missing model features. First missing features: "
            + ", ".join(missing_features[:10])
        )

    data = data.dropna(subset=["label", "volunteer"]).reset_index(drop=True)
    X = data[feature_names].replace([np.inf, -np.inf], np.nan)
    y = data["label"].astype(str)
    groups = data["volunteer"].astype(str)

    if y.nunique() != 2 or not set(LABEL_ORDER).issubset(set(y.unique())):
        raise ValueError("Expected both labels: daily_activity and fall.")
    if groups.nunique() < 4:
        raise ValueError("Not enough volunteers for a volunteer-held-out evaluation.")

    # Match the exact split strategy and seed used in train_motion_model.py.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]
    test_groups = groups.iloc[test_idx]
     # Ensure the saved model's held-out volunteers were not used for training.
    train_volunteers = sorted(groups.iloc[train_idx].unique().tolist())
    test_volunteers = sorted(test_groups.unique().tolist())
    overlap = sorted(set(train_volunteers).intersection(test_volunteers))
    if overlap:
        raise RuntimeError(f"Volunteer leakage detected in split: {overlap}")

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    classes = [str(value) for value in getattr(model, "classes_", [])]

    accuracy = accuracy_score(y_test, predictions)
    balanced_accuracy = balanced_accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=LABEL_ORDER)
    report = classification_report(
        y_test,
        predictions,
        labels=LABEL_ORDER,
        output_dict=True,
        zero_division=0,
    )

    # Treat fall as the positive class:
    # FP = daily activity incorrectly predicted as fall.
    # FN = fall incorrectly predicted as daily activity.
    tn, fp, fn, tp = [int(value) for value in matrix.ravel()]

    prediction_rows = data.iloc[test_idx][
        ["volunteer", "activity_code", "activity_folder", "test_folder", "label"]
    ].copy()
    prediction_rows["predicted_label"] = predictions
    prediction_rows["correct"] = prediction_rows["label"].astype(str) == predictions

    if probabilities is not None:
        for index, class_name in enumerate(classes):
            safe_name = class_name.replace(" ", "_")
            prediction_rows[f"probability_{safe_name}"] = probabilities[:, index]

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    prediction_rows.to_csv(OUTPUT_CSV_PATH, index=False)
    metrics = {
        "model_name": "motion_fall_model",
        "evaluation_method": (
            "Recreated GroupShuffleSplit volunteer-held-out test split "
            "using test_size=0.25 and random_state=42; saved model was not retrained."
        ),
        "dataset_report": str(report_path),
        "total_samples_in_report": int(len(data)),
        "test_samples": int(len(test_idx)),
        "training_volunteers_for_split": train_volunteers,
        "testing_volunteers": test_volunteers,
        "volunteer_overlap": overlap,
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "fall_precision": float(precision_score(y_test, predictions, pos_label="fall", zero_division=0)),
        "fall_recall": float(recall_score(y_test, predictions, pos_label="fall", zero_division=0)),
        "fall_f1": float(f1_score(y_test, predictions, pos_label="fall", zero_division=0)),
        "confusion_matrix_labels": LABEL_ORDER,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_interpretation": {
            "true_daily_activity_predicted_daily_activity": tn,
            "true_daily_activity_predicted_fall_false_positive": fp,
            "true_fall_predicted_daily_activity_false_negative": fn,
            "true_fall_predicted_fall": tp,
        },
        "classification_report": report,
        "prediction_csv": str(OUTPUT_CSV_PATH),
        "warning": (
            "Research prototype evaluation on a public recorded dataset. "
            "Not validated for live wearable/phone use or real emergencies."
        ),
    }

    OUTPUT_JSON_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nHeld-out volunteers:", ", ".join(test_volunteers))
    print("Test samples:", len(test_idx))
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")
    print(f"Fall precision:    {metrics['fall_precision']:.4f}")
    print(f"Fall recall:       {metrics['fall_recall']:.4f}")
    print(f"Fall F1-score:     {metrics['fall_f1']:.4f}")
    print("\nConfusion matrix (rows=true, columns=predicted):")
    print("Labels:", LABEL_ORDER)
    print(matrix)
    print("\nCounts treating fall as positive:")
    print("True negatives (daily activity correctly identified):", tn)
    print("False positives (daily activity predicted as fall):", fp)
    print("False negatives (fall predicted as daily activity):", fn)
    print("True positives (fall correctly identified):", tp)
    print("\nClassification report:")
    print(classification_report(y_test, predictions, labels=LABEL_ORDER, zero_division=0))
    print("\nSaved JSON report:", OUTPUT_JSON_PATH)
    print("Saved per-sample CSV:", OUTPUT_CSV_PATH)
    print("\nNote: This script evaluates the saved model; it does not retrain it.")


if __name__ == "__main__":
    main()

