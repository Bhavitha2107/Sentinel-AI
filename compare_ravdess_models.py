
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from audio_features import extract_audio_features


ROOT = Path(__file__).resolve().parent
DATASET = (
    ROOT / "data" / "RAVDESS"
    / "Audio_Speech_Actors_01-24_16k"
    / "Audio_Speech_Actors_01-24_16k"
)

EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy",
    "04": "sad", "05": "angry", "06": "fearful",
    "07": "disgust", "08": "surprised",
}

X, y, groups = [], [], []
files = sorted(DATASET.rglob("*.wav"))

print(f"Found {len(files)} recordings. Extracting features...")

for i, path in enumerate(files, start=1):
    parts = path.stem.split("-")
    if len(parts) != 7 or parts[2] not in EMOTIONS:
        continue

    try:
        features = extract_audio_features(str(path))
        if features.shape != (154,) or not np.isfinite(features).all():
            continue
        X.append(features)
        y.append(EMOTIONS[parts[2]])
        groups.append(parts[6])
    except Exception as exc:
        print(f"Skipping {path.name}: {exc}")

    if i % 200 == 0:
        print(f"Processed {i}/{len(files)}")

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)
groups = np.asarray(groups)

if len(X) == 0:
    raise RuntimeError("No usable audio recordings were found.")

# Use the same actor-based split seed as the original experiment.
train_idx, test_idx = next(
    GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=42
    ).split(X, y, groups)
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced",
        random_state=42, n_jobs=-1
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300, class_weight="balanced",
        random_state=42, n_jobs=-1
    ),
    "RBF SVM": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SVC(C=3, kernel="rbf", class_weight="balanced")
    ),
    "Logistic Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=2000, class_weight="balanced"
        )
    ),
    "Histogram Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.08, random_state=42
    ),
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro")

    results.append((name, accuracy, macro_f1))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

print("\n=== MODEL COMPARISON ===")
print(f"{'Model':30} {'Accuracy':>10} {'Macro F1':>10}")
for name, accuracy, macro_f1 in sorted(
    results, key=lambda item: item[2], reverse=True
):
    print(f"{name:30} {accuracy:10.4f} {macro_f1:10.4f}")

print("\nComparison complete. No model files were overwritten.")
