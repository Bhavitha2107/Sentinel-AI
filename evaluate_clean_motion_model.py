
from pathlib import Path
import json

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

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "motion_fall_model.joblib"
FEATURES_PATH = BASE / "models" / "motion_feature_names.json"
DATA_PATH = BASE / "motion_dataset_preparation_report.csv"

DUPLICATE_AUDIT_PATH = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set\raw_dataset_duplicate_audit.json"
)

REPORT_PATH = BASE / "models" / "motion_clean_evaluation_report.json"
PREDICTIONS_PATH = BASE / "models" / "motion_clean_evaluation_predictions.csv"


def norm(value):
    """Normalize IDs so 204 and 204.0 can be matched safely."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def record_key(record):
    return (
        norm(record.get("volunteer")),
        norm(record.get("activity_code")),
        norm(record.get("test")),
    )


def main():
    for path in [
        MODEL_PATH,
        FEATURES_PATH,
        DATA_PATH,
        DUPLICATE_AUDIT_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    model = joblib.load(MODEL_PATH)
    features = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
    data = pd.read_csv(DATA_PATH)
    audit = json.loads(
        DUPLICATE_AUDIT_PATH.read_text(encoding="utf-8")
    )

    required_columns = {
        "label", "volunteer", "activity_code", "test_folder"
    }
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"Dataset report is missing columns: {sorted(missing)}")

    # Recreate the same subject-independent split used during training.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42,
    )
    train_idx, test_idx = next(
        splitter.split(
            data[features],
            data["label"],
            groups=data["volunteer"],
        )
    )

    train = data.iloc[train_idx].copy()
    test = data.iloc[test_idx].copy()

    train_volunteers = set(train["volunteer"].map(norm))
    test_volunteers = set(test["volunteer"].map(norm))

    # Identify duplicate groups that cross the training/test boundary.
    # Exclude the affected test repetitions; do not retrain the model.
    excluded_keys = set()
    crossing_groups = 0

    for group in audit.get("duplicate_groups_detail", []):
        volunteers = {norm(r.get("volunteer")) for r in group}

        has_train = bool(volunteers & train_volunteers)
        has_test = bool(volunteers & test_volunteers)

        if not (has_train and has_test):
            continue

        crossing_groups += 1

        for record in group:
            volunteer = norm(record.get("volunteer"))
            if volunteer not in test_volunteers:
                continue

            excluded_keys.add(record_key(record))

    test_keys = [
        (
            norm(row["volunteer"]),
            norm(row["activity_code"]),
            norm(row["test_folder"]),
        )
        for _, row in test.iterrows()
    ]

    exclusion_mask = np.array(
        [key in excluded_keys for key in test_keys],
        dtype=bool,
    )

    clean_test = test.loc[~exclusion_mask].copy()
    removed_test = test.loc[exclusion_mask].copy()

    if clean_test.empty:
        raise ValueError("No test samples remain after duplicate filtering.")

    # Predict using the saved model. No training or model modification.
    y_true = clean_test["label"].astype(str)
    y_pred = model.predict(clean_test[features]).astype(str)

    labels = ["daily_activity", "fall"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    report = {
        "evaluation_type": (
            "Saved model evaluated after excluding test repetitions "
            "whose raw recordings were identified in duplicate groups "
            "crossing the training/test volunteer split."
        ),
        "model_retrained": False,
        "original_test_samples": int(len(test)),
        "excluded_test_samples": int(len(removed_test)),
        "remaining_test_samples": int(len(clean_test)),
        "cross_boundary_duplicate_groups_found": int(crossing_groups),
        "training_volunteers": sorted(train_volunteers),
        "testing_volunteers": sorted(test_volunteers),
        "remaining_test_label_counts": {
            str(k): int(v)
            for k, v in y_true.value_counts().items()
        },
        "excluded_test_records": removed_test[
            ["volunteer", "activity_code", "activity_folder", "test_folder", "label"]
        ].to_dict(orient="records"),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "fall_precision": float(
            precision_score(y_true, y_pred, pos_label="fall", zero_division=0)
        ),
        "fall_recall": float(
            recall_score(y_true, y_pred, pos_label="fall", zero_division=0)
        ),
        "fall_f1": float(
            f1_score(y_true, y_pred, pos_label="fall", zero_division=0)
        ),
        "confusion_matrix_labels": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
        "caveat": (
            "This is a sensitivity analysis, not a new independent "
            "validation dataset. Excluding affected test records changes "
            "the evaluation sample. Duplicate groups within the same split "
            "and other dataset limitations may remain."
        ),
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    predictions = clean_test[
        ["volunteer", "activity_code", "activity_folder", "test_folder", "label"]
    ].copy()
    predictions["predicted_label"] = y_pred
    predictions["correct"] = y_true.to_numpy() == y_pred
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    print("=" * 60)
    print("CLEAN MOTION MODEL EVALUATION")
    print("=" * 60)
    print("Model retrained: No")
    print("Original test samples:", len(test))
    print("Excluded test samples:", len(removed_test))
    print("Remaining test samples:", len(clean_test))
    print("Cross-boundary duplicate groups found:", crossing_groups)
    print("\nRemaining test labels:")
    print(y_true.value_counts().to_string())
    print("\nAccuracy:          {:.4f}".format(report["accuracy"]))
    print("Balanced accuracy: {:.4f}".format(report["balanced_accuracy"]))
    print("Fall precision:    {:.4f}".format(report["fall_precision"]))
    print("Fall recall:       {:.4f}".format(report["fall_recall"]))
    print("Fall F1-score:     {:.4f}".format(report["fall_f1"]))
    print("\nConfusion matrix (rows=true, columns=predicted):")
    print("Labels:", labels)
    print(cm)
    print("\nSaved report:", REPORT_PATH)
    print("Saved predictions:", PREDICTIONS_PATH)
    print("\nExisting model and dashboard were not modified.")


if __name__ == "__main__":
    main()
