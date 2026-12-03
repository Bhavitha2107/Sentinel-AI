
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "motion_dataset_preparation_report.csv"
FEATURES_PATH = BASE / "models" / "motion_feature_names.json"
AUDIT_PATH = Path(
    r"C:\Users\bhavi\Downloads\simulated+falls+and+daily+living+activities+data+set\raw_dataset_duplicate_audit.json"
)
OUTPUT_PATH = BASE / "models" / "motion_sensor_ablation_report.json"

SENSORS = ["340506", "340527", "340535", "340537", "340539", "340540"]


def norm(value):
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return value[:-2] if value.endswith(".0") else value


def make_groups(volunteers, audit):
    parent = {v: v for v in volunteers}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for records in audit.get("duplicate_groups_detail", []):
        ids = [
            norm(r.get("volunteer"))
            for r in records
            if norm(r.get("volunteer")) in parent
        ]
        for other in ids[1:]:
            union(ids[0], other)

    return {v: find(v) for v in volunteers}


def new_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2,
        )),
    ])


def feature_groups(features):
    groups = {
        "all_sensors_all_features": features,
        "acceleration_all_sensors": [],
        "gyroscope_all_sensors": [],
        "waist_and_chest": [],
        "wrist_and_ankle": [],
    }

    for f in features:
        low = f.lower()

        if "_acc_" in low or "_acc_magnitude_" in low:
            groups["acceleration_all_sensors"].append(f)

        if "_gyr_" in low or "_gyr_magnitude_" in low:
            groups["gyroscope_all_sensors"].append(f)

        if low.startswith(("340527_", "340535_")):
            groups["waist_and_chest"].append(f)

        if low.startswith(("340537_", "340540_")):
            groups["wrist_and_ankle"].append(f)

    return groups


def main():
    for path in [DATA_PATH, FEATURES_PATH, AUDIT_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

    data = pd.read_csv(DATA_PATH)
    features = json.loads(
        FEATURES_PATH.read_text(encoding="utf-8")
    )
    audit = json.loads(
        AUDIT_PATH.read_text(encoding="utf-8")
    )

    data = data.loc[
        data["label"].isin(["fall", "daily_activity"])
        & data["volunteer"].notna()
    ].reset_index(drop=True)

    all_volunteers = sorted(
        set(data["volunteer"].map(norm))
    )
    root_map = make_groups(all_volunteers, audit)
    group_ids = data["volunteer"].map(norm).map(root_map).to_numpy()

    X_full = data[features].replace([np.inf, -np.inf], np.nan)
    y = data["label"].astype(str)

    groups = feature_groups(features)
    groups = {
        name: cols for name, cols in groups.items() if cols
    }

    cv = GroupKFold(n_splits=5)
    splits = list(cv.split(X_full, y, groups=group_ids))

    results = {}

    for name, cols in groups.items():
        print("\n" + "=" * 60)
        print(f"Experiment: {name}")
        print("Features:", len(cols))
        print("=" * 60)

        fold_metrics = []

        for fold, (train_idx, test_idx) in enumerate(splits, start=1):
            model = new_model()
            model.fit(X_full.iloc[train_idx][cols], y.iloc[train_idx])
            pred = model.predict(X_full.iloc[test_idx][cols])
            actual = y.iloc[test_idx]

            scores = {
                "fold": fold,
                "accuracy": float(accuracy_score(actual, pred)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(actual, pred)
                ),
                "fall_precision": float(
                    precision_score(
                        actual, pred, pos_label="fall", zero_division=0
                    )
                ),
                "fall_recall": float(
                    recall_score(
                        actual, pred, pos_label="fall", zero_division=0
                    )
                ),
                "fall_f1": float(
                    f1_score(
                        actual, pred, pos_label="fall", zero_division=0
                    )
                ),
            }
            fold_metrics.append(scores)

            print(
                f"Fold {fold}: accuracy={scores['accuracy']:.4f}, "
                f"balanced_accuracy={scores['balanced_accuracy']:.4f}, "
                f"fall_recall={scores['fall_recall']:.4f}"
            )

        summary = {}
        for metric in [
            "accuracy", "balanced_accuracy",
            "fall_precision", "fall_recall", "fall_f1"
        ]:
            values = [r[metric] for r in fold_metrics]
            summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
            }

        results[name] = {
            "feature_count": len(cols),
            "features": cols,
            "folds": fold_metrics,
            "summary": summary,
        }

    report = {
        "method": (
            "Five-fold volunteer-grouped cross-validation with known "
            "duplicate-connected volunteers assigned to the same fold."
        ),
        "experiments": results,
        "production_model_modified": False,
        "caveat": (
            "Sensor-group results are exploratory. The selected sensor "
            "groups may have fewer features and are not directly comparable "
            "to a real wearable system without external validation."
        ),
    }

    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("MEAN RESULTS")
    print("=" * 60)

    for name, result in results.items():
        print("\n" + name)
        for metric, score in result["summary"].items():
            print(
                f"{metric:20s}: {score['mean']:.4f} "
                f"+/- {score['std']:.4f}"
            )

    print("\nSaved report:", OUTPUT_PATH)
    print("Production model was not modified.")


if __name__ == "__main__":
    main()
