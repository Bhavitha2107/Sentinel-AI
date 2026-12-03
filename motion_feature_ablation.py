
from pathlib import Path
from collections import defaultdict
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

REPORT_PATH = BASE / "models" / "motion_feature_ablation_report.json"
N_SPLITS = 5


def norm(value):
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return value[:-2] if value.endswith(".0") else value


def build_groups(volunteers, audit):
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

    return np.array([find(v) for v in volunteers])


def make_model():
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

    all_features = list(features)
    without_rows = [
        f for f in all_features
        if f.lower() != "total_sensor_rows"
    ]

    removed_features = sorted(set(all_features) - set(without_rows))
    if not removed_features:
        print(
            "NOTE: total_sensor_rows was not found as an exact feature "
            "name. The second experiment will use the same feature set."
        )

    X_all = data[all_features].replace([np.inf, -np.inf], np.nan)
    X_no_rows = data[without_rows].replace([np.inf, -np.inf], np.nan)
    y = data["label"].astype(str)
    volunteers = data["volunteer"].map(norm).tolist()

    group_ids = build_groups(
        sorted(set(volunteers)), audit
    )
    root_by_volunteer = dict(
        zip(sorted(set(volunteers)), group_ids)
    )
    groups = np.array([root_by_volunteer[v] for v in volunteers])

    if len(set(groups)) < N_SPLITS:
        raise ValueError("Not enough independent groups for five folds.")

    splitter = GroupKFold(n_splits=N_SPLITS)
    splits = list(splitter.split(X_all, y, groups=groups))

    experiments = {
        "all_features": X_all,
        "without_total_sensor_rows": X_no_rows,
    }

    results = {}

    for experiment_name, X in experiments.items():
        fold_results = []

        print("\n" + "=" * 60)
        print("Experiment:", experiment_name)
        print("Feature count:", X.shape[1])
        print("=" * 60)

        for fold_number, (train_idx, test_idx) in enumerate(
            splits, start=1
        ):
            model = make_model()
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            predictions = model.predict(X.iloc[test_idx])
            actual = y.iloc[test_idx]

            metrics = {
                "fold": fold_number,
                "validation_samples": int(len(test_idx)),
                "accuracy": float(
                    accuracy_score(actual, predictions)
                ),
                "balanced_accuracy": float(
                    balanced_accuracy_score(actual, predictions)
                ),
                "fall_precision": float(
                    precision_score(
                        actual, predictions,
                        pos_label="fall", zero_division=0
                    )
                ),
                "fall_recall": float(
                    recall_score(
                        actual, predictions,
                        pos_label="fall", zero_division=0
                    )
                ),
                "fall_f1": float(
                    f1_score(
                        actual, predictions,
                        pos_label="fall", zero_division=0
                    )
                ),
            }
            fold_results.append(metrics)

            print(
                f"Fold {fold_number}: "
                f"accuracy={metrics['accuracy']:.4f}, "
                f"balanced_accuracy={metrics['balanced_accuracy']:.4f}, "
                f"fall_recall={metrics['fall_recall']:.4f}"
            )

        metric_names = [
            "accuracy", "balanced_accuracy",
            "fall_precision", "fall_recall", "fall_f1"
        ]
        summary = {}

        for metric in metric_names:
            values = [r[metric] for r in fold_results]
            summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "per_fold": values,
            }

        results[experiment_name] = {
            "feature_count": int(X.shape[1]),
            "removed_features": removed_features
            if experiment_name == "without_total_sensor_rows"
            else [],
            "folds": fold_results,
            "summary": summary,
        }

    report = {
        "method": (
            "Five-fold GroupKFold using the same duplicate-connected "
            "volunteer groups and fold assignments for both experiments."
        ),
        "experiments": results,
        "model_retrained_for_each_fold": True,
        "saved_production_model_modified": False,
        "caveat": (
            "This is a feature-ablation sensitivity analysis on a "
            "simulated dataset, not real-world safety validation."
        ),
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("MEAN CROSS-VALIDATION RESULTS")
    print("=" * 60)

    for name, experiment in results.items():
        print("\n", name)
        for metric, values in experiment["summary"].items():
            print(
                f"{metric:20s}: "
                f"{values['mean']:.4f} ± {values['std']:.4f}"
            )

    print("\nSaved report:", REPORT_PATH)
    print("Existing saved model was not modified.")


if __name__ == "__main__":
    main()
