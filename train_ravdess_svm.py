
from pathlib import Path
import json
import urllib.request
import urllib.error

import numpy as np
from joblib import dump
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from audio_features import extract_audio_features


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATASET = (
    ROOT
    / "data"
    / "RAVDESS"
    / "Audio_Speech_Actors_01-24_16k"
    / "Audio_Speech_Actors_01-24_16k"
)

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "ravdess_svm_experimental.joblib"
METRICS_PATH = MODEL_DIR / "ravdess_svm_metrics.json"

HISTORY_API_URL = "http://127.0.0.1:8004/history"

EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


# ============================================================
# 2. LOAD RAVDESS AND EXTRACT FEATURES
# ============================================================

if not DATASET.exists():
    raise FileNotFoundError(
        f"RAVDESS dataset folder was not found: {DATASET}"
    )

files = sorted(DATASET.rglob("*.wav"))

if not files:
    raise RuntimeError(
        f"No WAV recordings were found in: {DATASET}"
    )

X, y, groups = [], [], []

print(f"Found {len(files)} RAVDESS recordings.")
print("Extracting audio features...")

for i, path in enumerate(files, start=1):
    parts = path.stem.split("-")

    # RAVDESS filenames contain seven hyphen-separated fields.
    if len(parts) != 7 or parts[2] not in EMOTIONS:
        continue

    try:
        features = extract_audio_features(str(path))

        if features.shape != (154,):
            print(f"Skipping {path.name}: unexpected feature shape.")
            continue

        if not np.isfinite(features).all():
            print(f"Skipping {path.name}: non-finite features.")
            continue

        X.append(features)
        y.append(EMOTIONS[parts[2]])

        # Actor ID from the RAVDESS filename.
        groups.append(parts[6])

    except Exception as exc:
        print(f"Skipping {path.name}: {exc}")

    if i % 200 == 0:
        print(f"Processed {i}/{len(files)} recordings.")

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)
groups = np.asarray(groups)

if len(X) == 0:
    raise RuntimeError("No usable RAVDESS recordings were found.")

if len(np.unique(groups)) < 2:
    raise RuntimeError(
        "At least two different actors are required for "
        "an actor-held-out train/test split."
    )

print(f"\nUsable recordings: {len(X)}")
print(f"Feature count: {X.shape[1]}")
print(f"Unique actors: {len(np.unique(groups))}")
print("Emotion distribution:")

for emotion in sorted(np.unique(y)):
    print(f"  {emotion}: {int(np.sum(y == emotion))}")


# ============================================================
# 3. SPLIT DATA BY ACTOR
# ============================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=42,
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

train_actors = set(groups[train_idx])
test_actors = set(groups[test_idx])

assert train_actors.isdisjoint(test_actors), (
    "Data leakage detected: an actor appears in both sets."
)

print(f"\nTraining recordings: {len(X_train)}")
print(f"Testing recordings: {len(X_test)}")
print(f"Training actors: {len(train_actors)}")
print(f"Testing actors: {len(test_actors)}")


# ============================================================
# 4. BUILD AND TRAIN THE SVM MODEL
# ============================================================

model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    SVC(
        C=3,
        kernel="rbf",
        class_weight="balanced",
        probability=True,
        random_state=42,
    ),
)

print("\nTraining RBF SVM...")
model.fit(X_train, y_train)


# ============================================================
# 5. EVALUATE THE MODEL
# ============================================================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0,
)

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

print(f"\nActor-held-out accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print("\nClassification report:")
print(report_text)


# ============================================================
# 6. SAVE THE TRAINED MODEL
# ============================================================

dump(model, MODEL_PATH)

print(f"\nExperimental SVM saved to: {MODEL_PATH}")


# ============================================================
# 7. SAVE METRICS TO JSON
# ============================================================

metrics = {
    "dataset": "RAVDESS",
    "model": "RBF SVM",
    "recordings_used": int(len(X)),
    "training_recordings": int(len(X_train)),
    "testing_recordings": int(len(X_test)),
    "feature_count": int(X.shape[1]),
    "unique_actors": int(len(np.unique(groups))),
    "training_actors": int(len(train_actors)),
    "testing_actors": int(len(test_actors)),
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "split": "GroupShuffleSplit by actor",
    "random_state": 42,
    "classification_report": report_dict,
    "limitation": (
        "Acted emotion recognition, not a validated "
        "distress or emergency detector."
    ),
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=2)

print(f"Metrics saved to: {METRICS_PATH}")


# ============================================================
# 8. SAVE TRAINING HISTORY TO SQLITE THROUGH THE HISTORY API
# ============================================================

history_record = {
    "kind": "training",
    "record_type": "RAVDESS emotion model training",
    "model_name": "ravdess_svm_experimental",
    "summary": (
        f"Dataset: RAVDESS | "
        f"Recordings: {len(X)} | "
        f"Accuracy: {accuracy:.4f} | "
        f"Macro F1: {macro_f1:.4f}"
    ),
    "details": {
        "dataset": "RAVDESS",
        "model": "RBF SVM",
        "recordings_used": int(len(X)),
        "training_recordings": int(len(X_train)),
        "testing_recordings": int(len(X_test)),
        "feature_count": int(X.shape[1]),
        "unique_actors": int(len(np.unique(groups))),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "split": "GroupShuffleSplit by actor",
        "random_state": 42,
        "classification_report": report_dict,
        "model_path": str(MODEL_PATH),
        "metrics_path": str(METRICS_PATH),
        "limitation": (
            "Acted emotion recognition, not a validated "
            "distress or emergency detector."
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
        print(
            "\nTraining history saved successfully to SQLite."
        )
        print(f"History record ID: {saved_record.get('id')}")
    else:
        print(
            "\nWARNING: The History API did not confirm "
            "that the record was saved."
        )

except (urllib.error.URLError, TimeoutError, ValueError) as exc:
    print(
        "\nWARNING: Training and model saving completed, "
        "but the History API record could not be saved."
    )
    print(f"Reason: {exc}")
    print(
        "Start history_api.py on port 8004 and submit the "
        "training metrics separately if needed."
    )


# ============================================================
# 9. FINAL STATUS
# ============================================================

print("\nTraining workflow completed.")
print(f"Model file: {MODEL_PATH}")
print(f"Metrics file: {METRICS_PATH}")
print("Emotion recognition remains an experimental model.")
