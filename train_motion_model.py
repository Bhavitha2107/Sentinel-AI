
from pathlib import Path
from io import StringIO
import json
import re
import sys

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_ROOT = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set\Tests"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "motion_fall_model.joblib"
METRICS_PATH = MODEL_DIR / "motion_model_metrics.json"
FEATURES_PATH = MODEL_DIR / "motion_feature_names.json"
REPORT_PATH = BASE_DIR / "motion_dataset_preparation_report.csv"

SENSOR_IDS = {
    "340506", "340527", "340535",
    "340537", "340539", "340540"
}

ACTIVITY_RE = re.compile(
    r"^(80[1-9]|81[0-6]|90[1-9]|91[0-9]|920)(?:-|$)"
)

CHANNELS = [
    "Acc_X", "Acc_Y", "Acc_Z",
    "Gyr_X", "Gyr_Y", "Gyr_Z",
    "Roll", "Pitch", "Yaw",
    "Mag_X", "Mag_Y", "Mag_Z",
]

STAT_NAMES = ["mean", "std", "min", "max", "rms", "range"]


# --------------------------------------------------
# READ ONE SENSOR FILE
# --------------------------------------------------

def read_sensor(path):
    try:
        lines = path.read_text(
            encoding="utf-8",
            errors="ignore"
        ).splitlines()

        header_index = next(
            (
                i for i, line in enumerate(lines)
                if "Counter" in line
                and "Acc_X" in line
                and "Gyr_X" in line
            ),
            None
        )

        if header_index is None:
            return None, "Sensor header not found"

        frame = pd.read_csv(
            StringIO("\n".join(lines[header_index:])),
            sep=r"\s+",
            engine="python"
        )

        frame.columns = [
            str(column).strip()
            for column in frame.columns
        ]

        for column in frame.columns:
            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce"
            )

        frame = frame.dropna(how="all")

        if len(frame) < 2:
            return None, "Not enough numeric measurements"

        return frame, None

    except Exception as error:
        return None, str(error)


def get_sensor_id(path):
    if path.stem in SENSOR_IDS:
        return path.stem

    if path.name in SENSOR_IDS:
        return path.name

    return None


# --------------------------------------------------
# EXTRACT STATISTICAL FEATURES
# --------------------------------------------------

def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {name: np.nan for name in STAT_NAMES}

    minimum = float(np.min(values))
    maximum = float(np.max(values))

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1))
        if len(values) > 1 else 0.0,
        "min": minimum,
        "max": maximum,
        "rms": float(np.sqrt(np.mean(values ** 2))),
        "range": maximum - minimum,
    }


def extract_test(test_dir):
    # Each test repetition must contain six sensor files.
    sensor_files = {}

    for path in test_dir.iterdir():
        if path.is_file():
            sensor_id = get_sensor_id(path)

            if sensor_id:
                sensor_files[sensor_id] = path

    missing = sorted(SENSOR_IDS - set(sensor_files))

    if missing:
        return None, "Missing sensors: " + ", ".join(missing)

    features = {}
    total_rows = 0

    for sensor_id in sorted(SENSOR_IDS):
        frame, error = read_sensor(sensor_files[sensor_id])

        if error:
            return None, f"Sensor {sensor_id}: {error}"

        total_rows += len(frame)

        required = CHANNELS[:9]
        missing_channels = [
            channel for channel in required
            if channel not in frame.columns
        ]

        if missing_channels:
            return None, (
                f"Sensor {sensor_id} missing channels: "
                f"{missing_channels}"
            )

        selected_channels = [
            channel for channel in CHANNELS
            if channel in frame.columns
        ]

        frame["Acc_Magnitude"] = np.sqrt(
            frame["Acc_X"] ** 2
            + frame["Acc_Y"] ** 2
            + frame["Acc_Z"] ** 2
        )

        frame["Gyr_Magnitude"] = np.sqrt(
            frame["Gyr_X"] ** 2
            + frame["Gyr_Y"] ** 2
            + frame["Gyr_Z"] ** 2
        )

        selected_channels.extend([
            "Acc_Magnitude",
            "Gyr_Magnitude"
        ])

        for channel in selected_channels:
            statistics = summarize(
                frame[channel].to_numpy()
            )

            for stat_name, value in statistics.items():
                feature_name = (
                    f"{sensor_id}_{channel}_{stat_name}"
                )
                features[feature_name] = value

    features["total_sensor_rows"] = total_rows
    return features, None


# --------------------------------------------------
# LOAD AND LABEL REAL DATASET
# --------------------------------------------------

def main():
    root = (
        Path(sys.argv[1]).expanduser()
        if len(sys.argv) > 1
        else DATASET_ROOT
    )

    print("=" * 60)
    print("REAL SENSOR DATA MOTION MODEL TRAINING")
    print("Dataset:", root)
    print("=" * 60)

    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}"
        )

    volunteers = sorted(
        path for path in root.iterdir()
        if path.is_dir()
    )

    print("Volunteer folders found:", len(volunteers))

    if len(volunteers) < 4:
        raise RuntimeError(
            "Too few volunteer folders. Check the dataset path."
        )

    rows = []
    failures = []
    examined = 0

    for volunteer in volunteers:
        export_dirs = [
            path for path in volunteer.iterdir()
            if path.is_dir()
            and path.name.lower() == "testler export"
        ]

        if not export_dirs:
            export_dirs = [
                path for path in volunteer.rglob("*")
                if path.is_dir()
                and path.name.lower() == "testler export"
            ]

        for export_dir in export_dirs:
            activities = sorted(
                path for path in export_dir.iterdir()
                if path.is_dir()
            )

            for activity in activities:
                match = ACTIVITY_RE.match(activity.name)

                if not match:
                    continue

                code = match.group(1)
                label = (
                    "fall"
                    if code.startswith("9")
                    else "daily_activity"
                )

                tests = sorted(
                    path for path in activity.iterdir()
                    if path.is_dir()
                    and path.name.lower().startswith("test")
                )

                for test_dir in tests:
                    examined += 1
                    features, error = extract_test(test_dir)

                    if error:
                        failures.append(
                            (
                                volunteer.name,
                                activity.name,
                                test_dir.name,
                                error
                            )
                        )
                        continue

                    rows.append({
                        **features,
                        "label": label,
                        "activity_code": code,
                        "activity_folder": activity.name,
                        "test_folder": test_dir.name,
                        "volunteer": volunteer.name,
                    })

    print("Test repetitions examined:", examined)
    print("Usable real-data samples:", len(rows))
    print("Skipped samples:", len(failures))

    if failures:
        print("\nFirst 10 skipped samples:")
        for failure in failures[:10]:
            print(" -", " | ".join(failure))

    if not rows:
        raise RuntimeError(
            "No usable samples found. Check sensor filenames "
            "and the dataset structure."
        )

    data = pd.DataFrame(rows)
    data.to_csv(REPORT_PATH, index=False)

    print("\nLabel counts:")
    print(data["label"].value_counts().to_string())
    print("Unique volunteers:", data["volunteer"].nunique())
    print("Preparation report:", REPORT_PATH)

    metadata = {
        "label", "activity_code", "activity_folder",
        "test_folder", "volunteer"
    }

    feature_names = [
        column for column in data.columns
        if column not in metadata
    ]

    X = data[feature_names].replace(
        [np.inf, -np.inf], np.nan
    )

    y = data["label"].astype(str)
    groups = data["volunteer"].astype(str)

    if y.nunique() != 2:
        raise RuntimeError(
            "Both fall and daily_activity labels are required."
        )

    if groups.nunique() < 4:
        raise RuntimeError(
            "Not enough unique volunteers for evaluation."
        )

    # Keep entire volunteers separate between training and testing.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_volunteers = sorted(
        groups.iloc[train_idx].unique().tolist()
    )
    test_volunteers = sorted(
        groups.iloc[test_idx].unique().tolist()
    )

    print("\nVolunteer-held-out evaluation")
    print("Training volunteers:", train_volunteers)
    print("Testing volunteers:", test_volunteers)
    print("Training samples:", len(train_idx))
    print("Testing samples:", len(test_idx))

    # --------------------------------------------------
    # TRAIN THE MODEL
    # --------------------------------------------------

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2
        ))
    ])

    print("\nTraining Random Forest on real sensor data...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    label_order = ["daily_activity", "fall"]

    accuracy = accuracy_score(y_test, predictions)
    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    report = classification_report(
        y_test,
        predictions,
        labels=label_order,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=label_order
    )

    metrics = {
        "model_name": "Real-data fall detection Random Forest",
        "dataset_root": str(root),
        "data_type": "real recorded sensor dataset",
        "evaluation_method": (
            "Volunteer-held-out split; test volunteers "
            "excluded from training"
        ),
        "total_usable_samples": int(len(data)),
        "training_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "volunteer_count": int(groups.nunique()),
        "training_volunteers": train_volunteers,
        "testing_volunteers": test_volunteers,
        "label_counts": {
            str(key): int(value)
            for key, value in y.value_counts().items()
        },
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "fall_precision": float(precision_score(
            y_test, predictions,
            pos_label="fall", zero_division=0
        )),
        "fall_recall": float(recall_score(
            y_test, predictions,
            pos_label="fall", zero_division=0
        )),
        "fall_f1": float(f1_score(
            y_test, predictions,
            pos_label="fall", zero_division=0
        )),
        "classification_report": report,
        "confusion_matrix_labels": label_order,
        "confusion_matrix": matrix.tolist(),
        "features": feature_names,
        "skipped_sample_count": len(failures),
        "warning": (
            "Research prototype only; not a validated "
            "real-world emergency detector."
        ),
    }

    # --------------------------------------------------
    # SAVE MODEL AND METRICS
    # --------------------------------------------------

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    FEATURES_PATH.write_text(
        json.dumps(feature_names, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("REAL-DATA MODEL EVALUATION")
    print("=" * 60)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")
    print(f"Fall precision:    {metrics['fall_precision']:.4f}")
    print(f"Fall recall:       {metrics['fall_recall']:.4f}")
    print(f"Fall F1-score:     {metrics['fall_f1']:.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=label_order,
        zero_division=0
    ))

    print("\nConfusion matrix:")
    print(matrix)

    print("\nSaved model:", MODEL_PATH)
    print("Saved metrics:", METRICS_PATH)
    print("Saved feature names:", FEATURES_PATH)
    print("Saved preparation report:", REPORT_PATH)

    print(
        "\nNote: This is a research prototype, "
        "not a certified personal-safety device."
    )


if __name__ == "__main__":
    main()
