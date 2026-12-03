
from pathlib import Path
import json
import urllib.request
import urllib.error

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit

from audio_features import extract_audio_features


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_DIR / "data" / "ESC-50" / "ESC-50"

# Support the alternative dataset location.
if not (DATASET_DIR / "meta" / "esc50.csv").exists():
    DATASET_DIR = PROJECT_DIR / "data" / "ESC-50"

METADATA_PATH = DATASET_DIR / "meta" / "esc50.csv"
AUDIO_DIR = DATASET_DIR / "audio"

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "distress_audio_rf.joblib"
LABELS_PATH = MODEL_DIR / "distress_labels.json"

HISTORY_API_URL = "http://127.0.0.1:8004/history"


# ============================================================
# 2. MAP ESC-50 CATEGORIES TO PROJECT LABELS
# ============================================================

def get_label(category):
    if category == "crying_baby":
        return "crying_baby"

    if category == "laughing":
        return "laughing"

    return "other_sound"


# ============================================================
# 3. VALIDATE DATASET
# ============================================================

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Metadata file not found: {METADATA_PATH}"
    )

if not AUDIO_DIR.exists():
    raise FileNotFoundError(
        f"Audio directory not found: {AUDIO_DIR}"
    )

print(f"Using metadata: {METADATA_PATH}")
print(f"Using audio directory: {AUDIO_DIR}")

metadata = pd.read_csv(METADATA_PATH)

required_columns = {"filename", "fold", "category"}
missing_columns = required_columns - set(metadata.columns)

if missing_columns:
    raise ValueError(
        f"Missing metadata columns: {missing_columns}"
    )

metadata["label"] = metadata["category"].apply(get_label)

print("\nClass counts:")
print(metadata["label"].value_counts())


# ============================================================
# 4. EXTRACT AUDIO FEATURES
# ============================================================

features = []
labels = []
groups = []

for index, row in metadata.iterrows():
    audio_path = AUDIO_DIR / row["filename"]

    if not audio_path.exists():
        print(f"Skipping missing file: {audio_path}")
        continue

    try:
        feature_vector = extract_audio_features(str(audio_path))

        if feature_vector.shape != (154,):
            print(
                f"Skipping {audio_path.name}: "
                "unexpected feature shape."
            )
            continue

        if not np.isfinite(feature_vector).all():
            print(
                f"Skipping {audio_path.name}: "
                "non-finite feature values."
            )
            continue

        features.append(feature_vector)
        labels.append(row["label"])
        groups.append(row["fold"])

    except Exception as error:
        print(f"Skipping {audio_path.name}: {error}")

    if (index + 1) % 100 == 0:
        print(
            f"Processed {index + 1}/{len(metadata)} files"
        )

if not features:
    raise RuntimeError("No audio files were processed.")

X = np.asarray(features, dtype=np.float32)
y = np.asarray(labels)
groups = np.asarray(groups)

print(f"\nFeature matrix shape: {X.shape}")
print(f"Labels shape: {y.shape}")
print(f"Usable recordings: {len(X)}")
print(f"Unique dataset folds: {len(np.unique(groups))}")


# ============================================================
# 5. SPLIT DATA BY ESC-50 FOLD
# ============================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42,
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X[train_indices]
X_test = X[test_indices]
y_train = y[train_indices]
y_test = y[test_indices]

train_groups = set(groups[train_indices])
test_groups = set(groups[test_indices])

assert train_groups.isdisjoint(test_groups), (
    "Data leakage detected: a fold appears in both sets."
)

print(f"\nTraining recordings: {len(X_train)}")
print(f"Testing recordings: {len(X_test)}")


# ============================================================
# 6. TRAIN RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)

print("\nTraining Random Forest model...")
model.fit(X_train, y_train)


# ============================================================
# 7. EVALUATE MODEL
# ============================================================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

report_dict = classification_report(
    y_test,
    predictions,
    output_dict=True,
    zero_division=0,
)

report_text = classification_report(
    y_test,
    predictions,
    zero_division=0,
)

print(f"\nAccuracy: {accuracy:.4f}")
print("\nClassification report:")
print(report_text)


# ============================================================
# 8. SAVE MODEL AND LABELS
# ============================================================

dump(model, MODEL_PATH)

labels_mapping = {
    "0": "crying_baby",
    "1": "laughing",
    "2": "other_sound",
}

with open(LABELS_PATH, "w", encoding="utf-8") as labels_file:
    json.dump(labels_mapping, labels_file, indent=2)

print(f"\nSaved model to: {MODEL_PATH}")
print(f"Saved labels to: {LABELS_PATH}")


# ============================================================
# 9. SAVE TRAINING METRICS TO JSON
# ============================================================

METRICS_PATH = MODEL_DIR / "distress_audio_metrics.json"

metrics = {
    "dataset": "ESC-50",
    "model": "Random Forest",
    "recordings_used": int(len(X)),
    "training_recordings": int(len(X_train)),
    "testing_recordings": int(len(X_test)),
    "feature_count": int(X.shape[1]),
    "accuracy": float(accuracy),
    "split": "GroupShuffleSplit by ESC-50 fold",
    "random_state": 42,
    "classification_report": report_dict,
    "labels": labels_mapping,
    "limitation": (
        "Experimental audio classification. "
        "Not a validated distress or emergency detector."
    ),
}

with open(METRICS_PATH, "w", encoding="utf-8") as metrics_file:
    json.dump(metrics, metrics_file, indent=2)

print(f"Saved metrics to: {METRICS_PATH}")


# ============================================================
# 10. SAVE TRAINING HISTORY TO SQLITE
# ============================================================

history_record = {
    "kind": "training",
    "record_type": "ESC-50 audio model training",
    "model_name": "distress_audio_rf",
    "summary": (
        f"Dataset: ESC-50 | "
        f"Recordings: {len(X)} | "
        f"Accuracy: {accuracy:.4f} | "
        f"Training: {len(X_train)} | "
        f"Testing: {len(X_test)}"
    ),
    "details": {
        "dataset": "ESC-50",
        "model": "Random Forest",
        "recordings_used": int(len(X)),
        "training_recordings": int(len(X_train)),
        "testing_recordings": int(len(X_test)),
        "feature_count": int(X.shape[1]),
        "accuracy": float(accuracy),
        "split": "GroupShuffleSplit by ESC-50 fold",
        "random_state": 42,
        "classification_report": report_dict,
        "model_path": str(MODEL_PATH),
        "labels_path": str(LABELS_PATH),
        "metrics_path": str(METRICS_PATH),
        "limitation": (
            "Experimental audio classification. "
            "Not a validated distress or emergency detector."
        ),
    },
}

try:
    request = urllib.request.Request(
        HISTORY_API_URL,
        data=json.dumps(history_record).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=5) as response:
        saved_record = json.loads(
            response.read().decode("utf-8")
        )

    if saved_record.get("saved"):
        print("\nTraining history saved successfully to SQLite.")
        print(f"History record ID: {saved_record.get('id')}")
    else:
        print(
            "\nWARNING: The History API did not confirm "
            "that the record was saved."
        )

except (urllib.error.URLError, TimeoutError, ValueError) as error:
    print(
        "\nWARNING: Model training completed, but the "
        "training history could not be saved."
    )
    print(f"Reason: {error}")
    print(
        "Ensure the History API is running on port 8004, "
        "then submit the saved metrics separately if needed."
    )


# ============================================================
# 11. FINAL STATUS
# ============================================================

print("\nAudio model training workflow completed.")
print("The ESC-50 model is an experimental classifier.")
