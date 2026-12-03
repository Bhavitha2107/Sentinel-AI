
from pathlib import Path
import json

import numpy as np
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit

from audio_features import extract_audio_features


PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    PROJECT_DIR
    / "data"
    / "RAVDESS"
    / "Audio_Speech_Actors_01-24_16k"
    / "Audio_Speech_Actors_01-24_16k"
)

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Separate experimental outputs: do not overwrite the existing model.
MODEL_PATH = MODEL_DIR / "ravdess_emotion_experimental.joblib"
LABELS_PATH = MODEL_DIR / "ravdess_emotion_labels.json"
METRICS_PATH = MODEL_DIR / "ravdess_emotion_metrics.json"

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

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"RAVDESS folder not found: {DATASET_DIR}"
    )

audio_files = sorted(DATASET_DIR.rglob("*.wav"))

if not audio_files:
    raise RuntimeError("No RAVDESS WAV files were found.")

features = []
labels = []
groups = []

print(f"Dataset: {DATASET_DIR}")
print(f"Found {len(audio_files)} WAV files.")
print("Extracting audio features...")

for index, audio_path in enumerate(audio_files, start=1):
    parts = audio_path.stem.split("-")

    # RAVDESS filenames contain seven fields.
    if len(parts) != 7 or parts[2] not in EMOTIONS:
        print(f"Skipping unexpected filename: {audio_path.name}")
        continue

    try:
        feature_vector = extract_audio_features(str(audio_path))

        if feature_vector.shape != (154,):
            print(f"Skipping unexpected feature shape: {audio_path.name}")
            continue

        features.append(feature_vector)
        labels.append(EMOTIONS[parts[2]])
        groups.append(parts[6])  # Actor ID from filename

    except Exception as error:
        print(f"Skipping {audio_path.name}: {error}")

    if index % 100 == 0:
        print(f"Processed {index}/{len(audio_files)} files")

if len(features) < 10:
    raise RuntimeError(
        f"Not enough usable audio files: {len(features)}"
    )

X = np.asarray(features, dtype=np.float32)
y = np.asarray(labels)
groups = np.asarray(groups)

print(f"\nFeature matrix: {X.shape}")
print("\nClass counts:")
for emotion in sorted(set(y)):
    print(f"{emotion}: {int(np.sum(y == emotion))}")

# Keep actors separate between training and testing.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=42,
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"\nTraining recordings: {len(train_idx)}")
print(f"Testing recordings: {len(test_idx)}")
print(f"Training actors: {sorted(set(groups[train_idx]))}")
print(f"Testing actors: {sorted(set(groups[test_idx]))}")

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)

print("\nTraining experimental emotion model...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

report = classification_report(
    y_test,
    predictions,
    labels=list(EMOTIONS.values()),
    output_dict=True,
    zero_division=0,
)

print(f"\nActor-held-out accuracy: {accuracy:.4f}")
print("\nClassification report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=list(EMOTIONS.values()),
        zero_division=0,
    )
)

dump(model, MODEL_PATH)

with open(LABELS_PATH, "w", encoding="utf-8") as file:
    json.dump(EMOTIONS, file, indent=2)

metrics = {
    "dataset": "RAVDESS",
    "recordings_used": len(features),
    "feature_count": int(X.shape[1]),
    "accuracy": float(accuracy),
    "split": "GroupShuffleSplit by actor",
    "random_state": 42,
    "classification_report": report,
    "limitation": (
        "Acted emotional speech recognition; "
        "not a validated emergency or distress detector."
    ),
}

with open(METRICS_PATH, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=2)

print("\nExperimental model saved:")
print(MODEL_PATH)
print(LABELS_PATH)
print(METRICS_PATH)
print("\nExisting audio model and dashboard were not modified.")
